"""Main KILT-only pipeline for HopRefusalBench construction.

Supports three refusal positions:
  - terminal: Unanswerable seed at the end of the chain
  - root: Unanswerable seed at the beginning of the chain
  - middle: Unanswerable seed in the middle of the chain (two-chain construction)
"""

import argparse
import json
import os
import re
import shutil
import sys
import threading
from typing import Dict, List, Optional
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import config
from .seed_loader import SeedDataLoader, SeedQuestion, create_sample_seeds
from .kilt_graph import KiltGraph
from .kilt_walk import KiltForwardWalker, KiltWalkPath, KiltPathValidator
from .query_fusion import QualityFilter, FusedQuestion
from .quality_check import QualityChecker, create_quality_checker
from .llm_client import LLMClient, APIError
from .artifacts import (
    CONSTRUCTION_PIPELINE_VERSION,
    content_hash,
    dataset_manifest,
    final_record,
    write_json,
)
from .surface_hop_audit import (
    SURFACE_HOP_AUDIT_PROMPT,
    SURFACE_HOP_AUDIT_VERSION,
    audit_surface_hops,
)
from .refusal_cause_audit import (
    REFUSAL_CAUSE_AUDIT_VERSION,
    make_refusal_cause_prompt,
    audit_refusal_cause,
)

WALK_STAGE_VERSION = "kilt_walk_v2"
FUSION_STAGE_VERSION = "query_fusion_v2"
QUALITY_CHECK_STAGE_VERSION = "coherence_topology_leakage_historical_v1"
PROJECT_HOP_RELABEL_CACHE_VERSION = "project_hops_full_apparent_task_v2"
ABSTAIN_REASON_CALIBRATION_CACHE_VERSION = "abstain_reason_surface_project_hops_v1"


def setup_knowledge_graph(args) -> KiltGraph:
    """Setup and return the KILT graph."""
    print("\n" + "=" * 60)
    print("  Stage 0: Knowledge Graph Setup")
    print("=" * 60)

    kg = KiltGraph(
        db_path=args.kg_path or config.KILT_DB_PATH,
        jsonl_path=args.kilt_jsonl_path or config.KILT_JSONL_PATH,
    )
    stats = kg.stats()
    print(f"  KILT graph loaded: {stats['total_pages']:,} pages, "
          f"{stats['total_anchors']:,} anchors, "
          f"{stats.get('backlink_edges', 0):,} backlinks")
    return kg


def load_seeds(args) -> Dict[str, List]:
    """Load seed questions."""
    print("\n" + "=" * 60)
    print("  Stage 1: Load Seed Questions")
    print("=" * 60)

    loader = SeedDataLoader(data_dir=args.seed_dir)

    if args.use_sample_seeds:
        print("  Using sample seeds for testing")
        samples = create_sample_seeds()
        seeds_by_cat = defaultdict(list)
        for s in samples:
            seeds_by_cat[s.category].append(s)
        return dict(seeds_by_cat)

    seeds_by_cat = loader.load_all()

    # Filter by category if specified
    if args.categories:
        cats = args.categories.split(",")
        seeds_by_cat = {k: v for k, v in seeds_by_cat.items() if k in cats}

    total = sum(len(v) for v in seeds_by_cat.values())
    print(f"\n  Total seeds loaded: {total}")

    return dict(seeds_by_cat)


def extract_anchor_entities(seeds_by_cat: Dict) -> Dict[str, List]:
    """Extract seeds that have connector entities for KG-based wrapping."""
    result = defaultdict(list)

    for cat, seeds in seeds_by_cat.items():
        for seed in seeds:
            if _seed_backward_anchor_name(seed) or _seed_forward_bridge_name(seed):
                result[cat].append(seed)

    print(f"\n  Seeds with connector entities:")
    for cat, seeds in result.items():
        print(f"    {cat}: {len(seeds)}")

    return dict(result)


# ── KILT-specific pipeline stages ──

def _serialize_kilt_path(path: KiltWalkPath) -> dict:
    """Serialize a KiltWalkPath to a JSON-compatible dict."""
    text_max_chars = getattr(config, "KILT_WALK_CANDIDATE_TEXT_CHARS", 220)
    return {
        "path_id": path.path_id,
        "category": path.category,
        "seed_id": path.seed_id,
        "refusal_position": path.refusal_position,
        "num_hops": path.num_hops,
        "anchor_title": path.anchor_title,
        "forward_bridge": path.forward_bridge,
        "forward_bridge_page": path.forward_bridge_page,
        "prefix_hops": path.prefix_hops,
        "suffix_hops": path.suffix_hops,
        "suffix_starts_from_bridge": path.suffix_starts_from_bridge,
        "nodes": [
            {
                "title": n.title,
                "anchor_text": n.anchor_text,
                "description": KiltGraph._truncate_text(n.description, text_max_chars) if n.description else "",
                "edge_snippet": n.edge_snippet,
                "wikidata_qid": n.wikidata_qid,
            }
            for n in path.nodes
        ],
    }


def perform_kilt_walks(
    kg: KiltGraph,
    seeds_by_cat: Dict[str, List],
    args,
) -> Dict[str, List]:
    """Perform forward walks on KILT graph for both terminal and root refusal.

    Supports incremental saving and concurrent execution.
    With --resume, already-completed seeds are skipped.
    """
    print("\n" + "=" * 60)
    print("  Stage 2: KILT Forward Walk")
    print("=" * 60)

    refusal_positions = [p.strip() for p in args.refusal_position.split(",")]
    hop_counts = [int(h) for h in args.hop_counts.split(",")]
    needs_backlinks = any(p in {"terminal", "middle"} for p in refusal_positions)
    if needs_backlinks and not kg.has_backlink_index():
        raise RuntimeError(
            "KILT terminal/middle hybrid walks require the backlink index. "
            "Build it first with: python3 -m scripts.import_kilt_to_sqlite "
            "--kilt-jsonl data/corpus/kilt_knowledgesource.json "
            "--db-path data/kilt.db --build-backlinks"
        )

    os.makedirs(config.INTERMEDIATE_DIR, exist_ok=True)
    paths_file = os.path.join(config.INTERMEDIATE_DIR, "kilt_walk_paths.jsonl")
    tasks_file = os.path.join(config.INTERMEDIATE_DIR, "kilt_walk_tasks.jsonl")

    # Load paths and completed task contracts on resume.
    all_paths = defaultdict(list)
    completed_task_hashes = set()
    task_cache = {}
    if args.resume and os.path.exists(paths_file):
        existing = _load_kilt_paths(paths_file)
        for cat, paths in existing.items():
            all_paths[cat] = list(paths)
        if os.path.exists(tasks_file):
            with open(tasks_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    if (
                        row.get("stage_version") == WALK_STAGE_VERSION
                        and row.get("task_hash")
                        and row.get("status") == "completed"
                    ):
                        task_cache[row["task_hash"]] = row
                        completed_task_hashes.add(row["task_hash"])
        total_existing = sum(len(v) for v in all_paths.values())
        print(f"  Resuming: loaded {total_existing} existing paths "
              f"({len(completed_task_hashes)} walk tasks already done)")

    # Build walk tasks: (category, seed, rpos, walk_kwargs)
    walk_tasks = []
    skip_reasons = defaultdict(int)
    total_seed_items = sum(len(seeds) for seeds in seeds_by_cat.values())
    try:
        from tqdm import tqdm as _tqdm
        seed_iter = _tqdm(
            [(cat, seed) for cat, seeds in seeds_by_cat.items() for seed in seeds],
            total=total_seed_items,
            desc="Resolve KILT seeds",
            unit="seed",
        )
    except ImportError:
        seed_iter = [(cat, seed) for cat, seeds in seeds_by_cat.items() for seed in seeds]

    for category, seed in seed_iter:
        backward_anchor_page = _resolve_backward_anchor_to_kilt(kg, seed)

        for rpos in refusal_positions:
            if rpos == "terminal":
                if not backward_anchor_page:
                    skip_reasons["terminal_no_backward_anchor"] += 1
                    continue
                walk_kwargs = dict(
                    start_title=backward_anchor_page,
                    target_count=args.paths_per_seed,
                    hop_counts=hop_counts,
                    refusal_position="terminal",
                    anchor_title=backward_anchor_page,
                    category=category,
                    seed_id=seed.id,
                    quiet=True,
                )
            elif rpos == "middle":
                if not backward_anchor_page:
                    skip_reasons["middle_no_backward_anchor"] += 1
                    continue
                bridge_page, bridge_label = _resolve_forward_bridge_to_kilt(kg, seed)
                if not bridge_page:
                    skip_reasons["middle_no_forward_bridge"] += 1
                    continue
                # Middle requires prefix>=1 and suffix>=1, so num_hops must be >=2
                middle_hop_counts = [h for h in hop_counts if h >= 2]
                if not middle_hop_counts:
                    skip_reasons["middle_hop_count_too_small"] += 1
                    continue
                walk_kwargs = dict(
                    start_title=backward_anchor_page,
                    target_count=args.paths_per_seed,
                    hop_counts=middle_hop_counts,
                    refusal_position="middle",
                    anchor_title=backward_anchor_page,
                    category=category,
                    seed_id=seed.id,
                    suffix_start_title=bridge_page,
                    forward_bridge=bridge_label,
                    forward_bridge_page=bridge_page,
                    answer_slot=_seed_answer_slot(seed) or "",
                    quiet=True,
                )
            elif rpos == "root":
                bridge_page, bridge_label = _resolve_forward_bridge_to_kilt(kg, seed)
                if not bridge_page:
                    skip_reasons["root_no_forward_bridge"] += 1
                    continue
                effective_anchor = backward_anchor_page or _seed_backward_anchor_name(seed) or ""
                walk_kwargs = dict(
                    start_title=bridge_page,
                    target_count=args.paths_per_seed,
                    hop_counts=hop_counts,
                    refusal_position="root",
                    anchor_title=effective_anchor,
                    anchor_qid=seed.backward_anchor.get("qid") if backward_anchor_page else None,
                    forward_bridge=bridge_label,
                    forward_bridge_page=bridge_page,
                    category=category,
                    seed_id=seed.id,
                    selection_mode="bridge_suffix",
                    answer_slot=_seed_answer_slot(seed) or "",
                    quiet=True,
                )
            else:
                continue

            task_hash = _stage_input_hash(
                WALK_STAGE_VERSION,
                {
                    "seed": _seed_contract(seed),
                    "refusal_position": rpos,
                    "walk_kwargs": walk_kwargs,
                    "walker_config": {
                        "forward_degree": [
                            config.KILT_FORWARD_MIN_NODE_DEGREE,
                            config.KILT_FORWARD_MAX_NODE_DEGREE,
                        ],
                        "backward_degree": [
                            config.KILT_BACKWARD_MIN_SOURCE_DEGREE,
                            config.KILT_BACKWARD_MAX_SOURCE_DEGREE,
                        ],
                        "max_candidates": config.KILT_WALK_MAX_CANDIDATES,
                    },
                },
            )
            if task_hash in completed_task_hashes:
                continue
            walk_tasks.append((category, seed, rpos, walk_kwargs, task_hash))

    total_tasks = len(walk_tasks)
    print(f"  Walk tasks: {total_tasks} (skipped: {dict(skip_reasons)})")

    write_lock = threading.Lock()
    new_paths_count = 0

    def _run_walk(task):
        """Execute a single walk task. Returns (category, rpos, valid_paths, error)."""
        category, seed, rpos, walk_kwargs, task_hash = task
        try:
            # Each thread gets its own KiltGraph + LLMClient (SQLite is not thread-safe)
            thread_kg = KiltGraph(
                db_path=kg.db_path,
                jsonl_path=kg.jsonl_path,
            )
            walker = KiltForwardWalker(
                kg=thread_kg,
                llm_client=LLMClient(),
                min_degree=config.KILT_FORWARD_MIN_NODE_DEGREE,
                max_degree=config.KILT_FORWARD_MAX_NODE_DEGREE,
                backward_min_degree=config.KILT_BACKWARD_MIN_SOURCE_DEGREE,
                backward_max_degree=config.KILT_BACKWARD_MAX_SOURCE_DEGREE,
                backward_candidate_limit=config.KILT_BACKWARD_CANDIDATE_LIMIT,
                max_candidates=config.KILT_WALK_MAX_CANDIDATES,
                max_anchor_paragraph=config.KILT_WALK_MAX_ANCHOR_PARAGRAPH,
            )
            paths = walker.walk_batch(**walk_kwargs)

            # Validate paths (use thread-local kg for validation too)
            thread_validator = KiltPathValidator(thread_kg)
            valid_paths = []
            for path in paths:
                if len(path.nodes) < 2:
                    continue
                is_valid, reason = thread_validator.validate_path(path)
                if is_valid:
                    valid_paths.append(path)
            return (category, rpos, valid_paths, None, task_hash)
        except APIError as e:
            return (
                category,
                rpos,
                [],
                f"API error for seed {seed.id} ({rpos}): {e}",
                task_hash,
            )

    with open(paths_file, "a" if args.resume else "w", encoding="utf-8") as paths_fh:
        try:
            from tqdm import tqdm as _tqdm
            pbar_cls = _tqdm
        except ImportError:
            pbar_cls = None

        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(_run_walk, t): t for t in walk_tasks}

            pbar = pbar_cls(total=total_tasks, desc="Walk", unit="task") if pbar_cls else None
            api_errors = 0

            for future in as_completed(futures):
                category, rpos, valid_paths, error, task_hash = future.result()
                if error:
                    print(f"\n  {error}")
                    print(f"  Skipping, no data written. Resume to retry.")
                    api_errors += 1
                elif valid_paths:
                    with write_lock:
                        for path in valid_paths:
                            paths_fh.write(json.dumps(_serialize_kilt_path(path), ensure_ascii=False) + "\n")
                        paths_fh.flush()
                        os.fsync(paths_fh.fileno())
                        all_paths[category].extend(valid_paths)
                        new_paths_count += len(valid_paths)
                if not error:
                    task_cache[task_hash] = {
                        "stage_version": WALK_STAGE_VERSION,
                        "task_hash": task_hash,
                        "status": "completed",
                        "path_ids": [path.path_id for path in valid_paths],
                    }

                if pbar:
                    pbar.update(1)

            if pbar:
                pbar.close()

        if api_errors:
            print(f"\n  API errors: {api_errors} tasks skipped")

    # Print skip summary
    if skip_reasons:
        print(f"\n  Skip summary:")
        for reason, count in sorted(skip_reasons.items()):
            print(f"    {reason}: {count}")

    # Per-category deduplication (same title sequence within a category → keep first)
    deduped_paths = defaultdict(list)
    total_removed = 0
    for cat, paths in all_paths.items():
        seen = set()
        for path in paths:
            path_key = tuple(n.title for n in path.nodes)
            if path_key not in seen:
                seen.add(path_key)
                deduped_paths[cat].append(path)
            else:
                total_removed += 1
    if total_removed > 0:
        print(f"\n  Per-category dedup: removed {total_removed} duplicate paths")
    all_paths = dict(deduped_paths)

    # Rewrite the file with deduped paths (clean final version)
    with open(paths_file, "w", encoding="utf-8") as f:
        for cat, paths in all_paths.items():
            for path in paths:
                f.write(json.dumps(_serialize_kilt_path(path), ensure_ascii=False) + "\n")
    with open(tasks_file, "w", encoding="utf-8") as f:
        for task_hash in sorted(task_cache):
            f.write(json.dumps(task_cache[task_hash], ensure_ascii=False) + "\n")

    total = sum(len(v) for v in all_paths.values())
    print(f"\n  Saved {total} paths to {paths_file} ({new_paths_count} new in this run)")
    return dict(all_paths)


def _seed_backward_anchor(seed: SeedQuestion) -> dict:
    """Return backward anchor dict from seed."""
    return seed.backward_anchor


def _seed_forward_bridge(seed: SeedQuestion) -> dict:
    """Return forward bridge dict from seed."""
    return seed.forward_bridge


def _seed_backward_anchor_name(seed: SeedQuestion) -> Optional[str]:
    """Return the entity name used for incoming/backward KG attachment."""
    name = (seed.backward_anchor.get("entity_name") or "").strip()
    return name or None


def _seed_forward_bridge_name(seed: SeedQuestion) -> Optional[str]:
    """Return the entity/type name used for outgoing/forward KG continuation."""
    name = (seed.forward_bridge.get("entity_name") or "").strip()
    return name or None


def _seed_answer_slot(seed: SeedQuestion) -> Optional[str]:
    """Return the seed's answer slot, used as auxiliary forward-side semantics."""
    slot = str(seed.answer_slot or "").strip()
    return slot or None


def _seed_contract(seed: SeedQuestion) -> Dict:
    return {
        "id": seed.id,
        "category": seed.category,
        "question": seed.question,
        "abstain_rationale": _seed_abstain_rationale(seed) or "",
        "original_answer": seed.original_answer or "",
        "answer_slot": _seed_answer_slot(seed) or "",
        "backward_anchor": seed.backward_anchor or {},
        "forward_bridge": seed.forward_bridge or {},
    }


def _question_contract(q: FusedQuestion) -> Dict:
    metadata = getattr(q, "fusion_metadata", {}) or {}
    return {
        "id": getattr(q, "question_id", ""),
        "category": getattr(q, "category", ""),
        "seed_id": getattr(q, "seed_id", ""),
        "question": getattr(q, "question", ""),
        "abstain_reason": getattr(q, "abstain_reason", "") or "",
        "seed_question": getattr(q, "seed_question", ""),
        "path": getattr(q, "path", []) or [],
        "num_hops": int(getattr(q, "num_hops", 0) or 0),
        "refusal_position": metadata.get("refusal_position", ""),
        "prefix_hops": metadata.get("prefix_hops"),
        "suffix_hops": metadata.get("suffix_hops"),
    }


def _stage_input_hash(stage_version: str, payload: Dict) -> str:
    return content_hash({
        "stage_version": stage_version,
        "model_high": config.MODEL_HIGH,
        "quality_judge_model": config.QUALITY_JUDGE_MODEL,
        "payload": payload,
    })


def _fusion_input_hash(path: KiltWalkPath, seed: SeedQuestion, category: str) -> str:
    return _stage_input_hash(
        FUSION_STAGE_VERSION,
        {
            "category": category,
            "path": _serialize_kilt_path(path),
            "seed": _seed_contract(seed),
        },
    )


def _quality_check_input_hash(q: FusedQuestion, seed: SeedQuestion) -> str:
    return _stage_input_hash(
        QUALITY_CHECK_STAGE_VERSION,
        {
            "question": _question_contract(q),
            "seed": _seed_contract(seed),
        },
    )


def _seed_abstain_rationale(seed: SeedQuestion) -> Optional[str]:
    """Return the canonical seed refusal rationale, when available."""
    rationale = str(getattr(seed, "abstain_rationale", "") or "").strip()
    if not rationale and seed.meta:
        rationale = str(seed.meta.get("abstain_rationale", "") or "").strip()
    return rationale or None


def _resolve_backward_anchor_to_kilt(kg: KiltGraph, seed: SeedQuestion) -> Optional[str]:
    """Resolve a seed's backward anchor to a KILT Wikipedia page title.

    Two-phase resolution to prevent fuzzy matches on mention_span from
    shadowing exact matches on entity_name:
      Phase 1 (all names): exact / CI / singular / disambig  (high confidence)
      Phase 2 (all names): conservative title search          (fuzzy fallback)
    """
    backward_anchor = _seed_backward_anchor(seed)
    anchor_name = (backward_anchor.get("entity_name") or "").strip()
    anchor_qid = backward_anchor.get("qid") or ""
    if not anchor_name:
        if anchor_qid and anchor_qid.startswith("Q"):
            title = kg.qid_to_title(anchor_qid)
            if title:
                return title
        return None

    names = []
    mention_span = backward_anchor.get("mention_span")
    for value in (anchor_name, mention_span):
        value = (value or "").strip()
        if value and value.lower() not in {n.lower() for n in names}:
            names.append(value)

    # Phase 1: high-confidence resolution (exact / CI / singular / disambig)
    for name in names:
        title = _resolve_anchor_name_exact(kg, name)
        if title:
            return title

    # Phase 2: fuzzy title search (only after ALL names fail Phase 1)
    for name in names:
        title_candidates = _anchor_title_variants(name)
        best = _search_anchor_title_candidate(kg, name, title_candidates)
        if best:
            return best

    # QID is a fallback, not the first choice. Some extracted mentions are
    # typed phrases ("808 area code") where a simplified QID/title can point to
    # a wrong bare-number page. Prefer mention-preserving title resolution.
    if anchor_qid and anchor_qid.startswith("Q"):
        title = kg.qid_to_title(anchor_qid)
        if title:
            return title

    return None


def _resolve_forward_bridge_to_kilt(kg: KiltGraph, seed: SeedQuestion) -> tuple[Optional[str], Optional[str]]:
    """Resolve a seed's forward bridge to a KILT page.

    The forward bridge entity is required. answer_slot only supplies additional
    semantic queries when the bridge label itself fails to resolve cleanly.
    """
    bridge_name = _seed_forward_bridge_name(seed)
    if not bridge_name:
        return None, None

    candidates = [bridge_name]
    bridge_span = (_seed_forward_bridge(seed).get("mention_span") or "").strip()
    answer_slot = _seed_answer_slot(seed)
    for value in (bridge_span, answer_slot):
        if value and value.lower() not in {c.lower() for c in candidates}:
            candidates.append(value)

    for candidate in candidates:
        page = _resolve_bridge_to_kilt(kg, candidate)
        if page:
            return page, bridge_name

    return None, bridge_name


def _resolve_anchor_name_exact(kg: KiltGraph, name: str) -> Optional[str]:
    """High-confidence resolution: exact / CI / singular only.

    Disambiguation pages are never returned — they have no real content
    and produce semantically meaningless hops.
    """
    title_candidates = _anchor_title_variants(name)

    for candidate in title_candidates:
        meta = kg.get_page_metadata(candidate)
        if meta and not kg.is_disambiguation_page(meta["title"]):
            return meta["title"]
        meta = kg.get_page_metadata(candidate, case_insensitive=True)
        if meta and not kg.is_disambiguation_page(meta["title"]):
            return meta["title"]

    singular = _try_singularize(name)
    if singular != name:
        for candidate in _anchor_title_variants(singular):
            meta = kg.get_page_metadata(candidate)
            if meta and not kg.is_disambiguation_page(meta["title"]):
                return meta["title"]
            meta = kg.get_page_metadata(candidate, case_insensitive=True)
            if meta and not kg.is_disambiguation_page(meta["title"]):
                return meta["title"]

    return None


def _resolve_anchor_name_to_kilt(kg: KiltGraph, name: str) -> Optional[str]:
    """Resolve one anchor mention/name to a KILT page title (exact + fuzzy)."""
    title = _resolve_anchor_name_exact(kg, name)
    if title:
        return title

    title_candidates = _anchor_title_variants(name)
    best = _search_anchor_title_candidate(kg, name, title_candidates)
    if best:
        return best

    return None


def _anchor_title_variants(name: str) -> List[str]:
    """Generate safe Wikipedia title variants without changing token meaning."""
    stripped = (name or "").strip()
    if not stripped:
        return []

    variants = [stripped, stripped.title()]
    tokens = stripped.split()
    # Safe token rotations catch Wikipedia title order changes such as
    # "808 area code" -> "Area code 808" without falling back to "808".
    if 2 <= len(tokens) <= 5:
        for i in range(1, len(tokens)):
            variants.append(" ".join(tokens[i:] + tokens[:i]))
            variants.append(" ".join(tokens[i:] + tokens[:i]).title())

    seen = set()
    unique = []
    for variant in variants:
        key = variant.lower()
        if key not in seen:
            unique.append(variant)
            seen.add(key)
    return unique


def _search_anchor_title_candidate(
    kg: KiltGraph,
    original_name: str,
    title_candidates: List[str],
) -> Optional[str]:
    """Search KILT titles and accept only high-overlap candidates."""
    query_tokens = _title_tokens(original_name)
    if not query_tokens:
        return None

    candidates = []
    for query in title_candidates:
        candidates.extend(kg.search_pages_by_title(query, limit=10, mode="contains"))

    best = None
    best_score = -1.0
    for meta in candidates:
        title = meta.get("title", "")
        if kg.is_disambiguation_page(title):
            continue
        score = _anchor_title_match_score(query_tokens, _title_tokens(title))
        if score < 1.0:
            continue
        # Prefer concise exact-token titles over long disambiguated variants.
        length_penalty = 0.01 * max(0, len(_title_tokens(title)) - len(query_tokens))
        degree_bonus = min(float(meta.get("num_anchors") or 0), 200.0) / 10000.0
        final_score = score - length_penalty + degree_bonus
        if final_score > best_score:
            best = title
            best_score = final_score

    return best


def _title_tokens(text: str) -> List[str]:
    """Normalize a page/anchor title into comparable content tokens."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    stop = {"the", "a", "an", "of", "in", "on", "for", "to", "and"}
    return [t for t in tokens if t not in stop]


def _anchor_title_match_score(query_tokens: List[str], title_tokens: List[str]) -> float:
    """Require full query-token coverage to avoid semantic drift."""
    if not query_tokens or not title_tokens:
        return 0.0
    remaining = list(title_tokens)
    matched = 0
    for token in query_tokens:
        if token in remaining:
            matched += 1
            remaining.remove(token)
    return matched / len(query_tokens)
    return variants


def _try_singularize(name: str) -> str:
    """Simple English singularization for common plural forms."""
    if not name or len(name) < 3:
        return name
    # "ies" -> "y" (e.g., "Butterflies" -> "Butterfly")
    if name.endswith("ies") and len(name) > 4:
        return name[:-3] + "y"
    # "ses", "xes", "zes", "ches", "shes" -> drop "es"
    if name.endswith(("ses", "xes", "zes", "ches", "shes")) and len(name) > 4:
        return name[:-2]
    # Simple "s" -> drop it (but not for short words or names ending in 'us', 'is')
    if name.endswith("s") and not name.endswith(("us", "is", "ss")):
        return name[:-1]
    return name


def _resolve_bridge_to_kilt(kg: KiltGraph, bridge_query: str) -> Optional[str]:
    """Resolve a forward-bridge query to a KILT Wikipedia page.

    For root and middle suffix refusal, we need a representative Wikipedia
    page for the Stage 1 forward_bridge, optionally backed by answer_slot.
    Disambiguation pages are excluded.

    Resolution strategy (all fast, index-backed lookups):
    1. Exact / case-insensitive match on the full type string
    2. Singular form (strip trailing 's')
    3. Keyword search: try each significant word from the type string,
       preferring the first content word (e.g., "Invention date" -> "Invention")
    """
    if not bridge_query:
        return None

    # 1. Exact match (case-sensitive) — no degree filter, any page is usable
    meta = kg.get_page_metadata(bridge_query)
    if meta and not kg.is_disambiguation_page(meta["title"]):
        return meta["title"]

    # Case-insensitive exact match
    meta = kg.get_page_metadata(bridge_query, case_insensitive=True)
    if meta and not kg.is_disambiguation_page(meta["title"]):
        return meta["title"]

    # 2. Singular form
    singular = _try_singularize(bridge_query)
    if singular != bridge_query:
        meta = kg.get_page_metadata(singular, case_insensitive=True)
        if meta and not kg.is_disambiguation_page(meta["title"]):
            return meta["title"]

    # 3. Keyword search: try individual words.
    #    Skip generic stop words.
    stop_words = {"type", "kind", "sort", "form", "name", "number", "date",
                   "count", "list", "reason", "cause", "method", "way"}
    words = bridge_query.split()
    content_words = [w for w in words if w.lower() not in stop_words and len(w) > 2]

    # Try first content word (head noun: "Invention date" -> "Invention")
    # Then last content word if different
    candidates = []
    if content_words:
        candidates.append(content_words[0])
        if len(content_words) > 1:
            candidates.append(content_words[-1])
    if not candidates:
        candidates = [w for w in words if len(w) > 2][:1]

    for word in candidates:
        meta = kg.get_page_metadata(word, case_insensitive=True)
        if meta and meta["num_anchors"] >= config.KILT_MIN_NODE_DEGREE and not kg.is_disambiguation_page(meta["title"]):
            return meta["title"]

    return None


def fuse_kilt_queries(
    paths_by_cat: Dict[str, List],
    seeds_by_cat: Dict[str, List],
    args,
) -> Dict[str, List]:
    """Fuse KILT walk paths with seed questions.

    Supports incremental saving and concurrent execution.
    With --resume, already-fused path IDs are skipped.
    """
    print("\n" + "=" * 60)
    print("  Stage 3: Query Fusion (KILT)")
    print("=" * 60)

    seed_lookup = {}
    for cat, seeds in seeds_by_cat.items():
        for seed in seeds:
            seed_lookup[seed.id] = seed

    quality_filter = QualityFilter()
    all_questions = defaultdict(list)

    for category, paths in paths_by_cat.items():
        print(f"\n  Fusing category: {category} ({len(paths)} paths)")

        output_file = os.path.join(
            config.INTERMEDIATE_DIR,
            f"kilt_fused_questions_{category}.jsonl"
        )

        # Load already-fused path IDs on resume
        fused_path_ids = set()
        path_lookup = {path.path_id: path for path in paths}
        if args.resume and os.path.exists(output_file):
            existing = _load_fused_questions({category: paths}, prefix="kilt_fused")
            if category in existing:
                for q in existing[category]:
                    metadata = q.fusion_metadata or {}
                    pid = metadata.get("path_id", "")
                    path = path_lookup.get(pid)
                    seed = seed_lookup.get(getattr(q, "seed_id", ""))
                    if not path or not seed:
                        continue
                    expected_hash = _fusion_input_hash(path, seed, category)
                    if (
                        metadata.get("fusion_stage_version") == FUSION_STAGE_VERSION
                        and metadata.get("fusion_input_hash") == expected_hash
                    ):
                        all_questions[category].append(q)
                        fused_path_ids.add(pid)
            print(f"    Resuming: {len(fused_path_ids)} paths already fused, "
                  f"{len(paths) - len(fused_path_ids)} remaining")

        # Build fusion tasks
        fusion_tasks = []
        for path in paths:
            if path.path_id in fused_path_ids:
                continue

            seed = seed_lookup.get(path.seed_id)
            if not seed:
                continue

            # Determine the start entity and anchor entity based on refusal position
            if path.refusal_position == "terminal":
                start_entity = path.get_end_entity()
                anchor_entity = path.anchor_title or path.get_start_entity()
            elif path.refusal_position == "middle":
                start_entity = path.nodes[path.prefix_hops].title if path.prefix_hops < len(path.nodes) else path.get_end_entity()
                anchor_entity = path.anchor_title or path.nodes[0].title
            else:
                start_entity = path.forward_bridge_page or (path.nodes[0].title if path.nodes else "")
                anchor_entity = path.anchor_title or ""

            path_data = path.serialize_path()
            fusion_tasks.append((path, seed, path_data, start_entity, anchor_entity, category))

        print(f"    Fusing {len(fusion_tasks)} paths ({len(fused_path_ids)} already done)")

        write_lock = threading.Lock()
        api_errors = 0
        parse_failures = 0
        raw_written = 0

        def _run_fusion(task):
            """Execute a single fusion task. Returns (FusedQuestion | None, error)."""
            path, seed, path_data, start_entity, anchor_entity, cat = task
            try:
                llm = LLMClient()
                result = llm.fuse_query(
                    path=path_data,
                    seed_question=seed.question,
                    seed_answer=seed.original_answer,
                    category=cat,
                    start_entity=start_entity,
                    anchor_entity=anchor_entity,
                    answer_slot=_seed_answer_slot(seed),
                    refusal_position=path.refusal_position,
                    prefix_hops=path.prefix_hops,
                    model=config.MODEL_HIGH,
                )
            except APIError as e:
                return (None, f"API error during fusion for path {path.path_id}: {e}")

            if not result.get("question"):
                return (None, None)  # JSON parse failure, not an error

            q = FusedQuestion(
                question_id=f"{path.path_id}_fused",
                category=cat,
                seed_id=path.seed_id,
                question=result["question"],
                answer=result.get("answer", "ABSTAIN"),
                abstain_reason=result.get("abstain_reason"),
                seed_question=seed.question,
                path=path_data,
                num_hops=path.num_hops,
                start_entity=start_entity,
                anchor_entity=anchor_entity,
                backward_anchor_name=_seed_backward_anchor_name(seed) or "",
                forward_bridge_name=_seed_forward_bridge_name(seed) or "",
                fusion_metadata={
                    "model": config.MODEL_HIGH,
                    "path_id": path.path_id,
                    "refusal_position": path.refusal_position,
                    "fusion_stage_version": FUSION_STAGE_VERSION,
                    "fusion_input_hash": _fusion_input_hash(path, seed, cat),
                    **({"prefix_hops": path.prefix_hops, "suffix_hops": path.suffix_hops} if path.refusal_position == "middle" else {}),
                },
            )
            return (q, None)

        try:
            from tqdm import tqdm as _tqdm
            pbar_cls = _tqdm
        except ImportError:
            pbar_cls = None

        with open(output_file, "a" if args.resume else "w", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                futures = {executor.submit(_run_fusion, t): t for t in fusion_tasks}

                pbar = pbar_cls(total=len(fusion_tasks), desc=f"  Fusion [{category}]", unit="path") if pbar_cls else None

                for future in as_completed(futures):
                    fused_q, error = future.result()
                    if error:
                        print(f"\n  {error}")
                        print(f"  Skipping, no data written. Resume to retry.")
                        api_errors += 1
                    elif fused_q is None:
                        parse_failures += 1
                    elif fused_q:
                        with write_lock:
                            fh.write(json.dumps(fused_q.to_dict(), ensure_ascii=False) + "\n")
                            fh.flush()
                            os.fsync(fh.fileno())
                            all_questions[category].append(fused_q)
                            fused_path_ids.add(fused_q.fusion_metadata.get("path_id", ""))
                            raw_written += 1

                    if pbar:
                        pbar.set_postfix(
                            written=raw_written,
                            parse_fail=parse_failures,
                            api_err=api_errors,
                        )
                        pbar.update(1)

                if pbar:
                    pbar.close()

        if api_errors:
            print(f"    API errors: {api_errors} paths skipped")
        if parse_failures:
            print(f"    Fusion parse failures (no question generated): {parse_failures}")
        print(f"    Raw fused records written this run: {raw_written}")

        # Compact away stale or duplicate checkpoint rows after a successful run.
        with open(output_file, "w", encoding="utf-8") as f:
            for q in all_questions[category]:
                f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")

        # Quality filter and deduplicate on the full set. Preserve the raw
        # fused checkpoint; filtered output is written to a separate file.
        filtered = quality_filter.filter(all_questions[category])
        deduplicated = quality_filter.deduplicate(filtered)

        all_questions[category] = deduplicated
        print(f"    Final: {len(deduplicated)} questions")

        filtered_file = os.path.join(
            config.INTERMEDIATE_DIR,
            f"kilt_fused_questions_{category}_filtered.jsonl"
        )
        with open(filtered_file, "w", encoding="utf-8") as f:
            for q in deduplicated:
                f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
        print(f"    Filtered checkpoint saved to {filtered_file}")

    return dict(all_questions)

def quality_check_questions(
    questions_by_cat: Dict,
    seeds_by_cat: Dict,
    args,
) -> Dict[str, List]:
    """Run quality checks on fused questions with retry-fusion loop.

    For each question:
    1. Run all quality checks (format, entity leakage, leakage, semantic)
    2. If failed on retryable issues (format, entity leakage), re-fuse with feedback
    3. Repeat up to MAX_FUSION_RETRIES times
    4. Pass/reject after final attempt

    Supports incremental saving, resume, and concurrent execution with tqdm progress.
    """
    print("\n" + "=" * 60)
    print("  Stage 3.5: Quality Check (with retry-fusion)")
    print("=" * 60)

    os.makedirs(config.INTERMEDIATE_DIR, exist_ok=True)

    seed_lookup = {}
    for cat, seeds in seeds_by_cat.items():
        for seed in seeds:
            seed_lookup[seed.id] = seed

    max_retries = getattr(config, "MAX_FUSION_RETRIES", 2)
    checked_questions = {}

    for category, questions in questions_by_cat.items():
        print(f"\n  Checking category: {category} ({len(questions)} questions)")

        output_file = os.path.join(
            config.INTERMEDIATE_DIR,
            f"kilt_quality_check_{category}.jsonl"
        )

        # Load already-checked question IDs on resume
        checked_ids = set()
        passed = []
        rejected = []
        errors = []
        checkpoint_records = {}
        current_by_id = {
            (getattr(q, "question_id", "") or ""): q
            for q in questions
        }

        if args.resume and os.path.exists(output_file):
            with open(output_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        qid = data.get("id", "")
                        status = data.get("check_status", "unknown")
                        source_q = current_by_id.get(qid)
                        seed = seed_lookup.get(getattr(source_q, "seed_id", None)) if source_q else None
                        if not source_q or not seed:
                            continue
                        expected_hash = _quality_check_input_hash(source_q, seed)
                        if (
                            data.get("quality_check_stage_version") != QUALITY_CHECK_STAGE_VERSION
                            or data.get("quality_check_input_hash") != expected_hash
                        ):
                            continue
                        if status in {"passed", "rejected"}:
                            checked_ids.add(qid)
                        checkpoint_records[qid] = data
                        q = FusedQuestion(
                            question_id=data.get("id", ""),
                            category=data.get("category", ""),
                            seed_id=data.get("seed_id", ""),
                            question=data.get("question", ""),
                            answer=data.get("answer", "ABSTAIN"),
                            abstain_reason=data.get("abstain_reason"),
                            seed_question=data.get("seed_question", ""),
                            path=data.get("path", []),
                            num_hops=data.get("num_hops", 0),
                            start_entity=data.get("start_entity", ""),
                            anchor_entity=data.get("anchor_entity", ""),
                            backward_anchor_name=data.get("backward_anchor_name", ""),
                            forward_bridge_name=data.get("forward_bridge_name", ""),
                            fusion_metadata=data.get("fusion_metadata", {}),
                        )
                        if status == "passed":
                            passed.append(q)
                        elif status == "rejected":
                            rejected.append(q)
                    except Exception:
                        continue
            print(f"    Resuming: {len(checked_ids)} already checked, "
                  f"{len(questions) - len(checked_ids)} remaining")

        # Build check tasks, skipping already-checked questions
        check_tasks = []
        skipped = 0
        for q in questions:
            qid = getattr(q, 'question_id', '') or ''
            if qid in checked_ids:
                skipped += 1
                continue
            seed = seed_lookup.get(getattr(q, 'seed_id', None))
            if not seed:
                check_tasks.append((q, None))
            else:
                check_tasks.append((q, seed))

        if skipped:
            print(f"    Skipped {skipped} already-checked questions")
        print(f"    Checking {len(check_tasks)} questions ({len(passed)} existing passed loaded)")
        print(f"    Max fusion retries: {max_retries}")

        write_lock = threading.Lock()
        stats = {"passed": 0, "rejected": 0, "retried": 0, "api_errors": 0,
                 "fail_format": 0, "fail_entity_leak": 0, "fail_semantic": 0}

        def _check_and_retry(task):
            """Check a question, retry fusion if retryable failures, up to max_retries."""
            q, seed = task
            if seed is None:
                return (q, False, "missing_seed_metadata", 0)

            anchor_entity = (
                getattr(q, "anchor_entity", "")
                or _seed_backward_anchor_name(seed)
                or seed.backward_anchor.get("qid")
                or ""
            )
            fusion_metadata = getattr(q, "fusion_metadata", {}) or {}
            refusal_position = fusion_metadata.get("refusal_position", "terminal")
            prefix_hops = int(fusion_metadata.get("prefix_hops", 0) or 0)

            thread_llm = LLMClient()

            thread_checker = create_quality_checker(
                llm_client=thread_llm,
            )

            retries_done = 0
            current_q = q

            for attempt in range(1 + max_retries):
                try:
                    results = thread_checker.validate_question(
                        question=getattr(current_q, 'question', ''),
                        path=getattr(current_q, 'path', []),
                        seed_question=seed.question,
                        seed_abstain_rationale=_seed_abstain_rationale(seed) or "",
                        seed_original_answer=seed.original_answer or "",
                        seed_answer_slot=_seed_answer_slot(seed) or "",
                        anchor_entity=anchor_entity,
                        category=category,
                        refusal_position=refusal_position,
                        prefix_hops=prefix_hops,
                    )
                except APIError as e:
                    return (current_q, False, f"API error: {e}", retries_done)

                if results['passed']:
                    return (current_q, True, results, retries_done)

                # Last attempt — no more retries
                if attempt == max_retries:
                    return (current_q, False, results, retries_done)

                # Only retry for issues fixable by re-fusion
                retryable = _is_retryable(results)
                if not retryable:
                    return (current_q, False, results, retries_done)

                # Differential retry budget by failure type:
                #   COH (incoherent chain) → 0 retries: the chain itself is bad,
                #     no amount of rewriting will make a homonym bridge coherent.
                #   NAT (unnatural phrasing) → 2 retries: usually fixable.
                #   LEAK (entity leakage) → 3 retries: pure phrasing problem.
                #   POS (refusal position mismatch) → 1 retry: occasionally fixable.
                # When multiple types co-occur, use the MAX of their budgets
                # (give the benefit of the doubt to phrasing fixes).
                budget = _retry_budget_for(results)
                if retries_done >= budget:
                    return (current_q, False, results, retries_done)

                # Build feedback for LLM — forward the auditor's full reasoning,
                # not just the one-line flags, so the model knows WHAT to fix.
                feedback = _build_retry_feedback(
                    prev_question=getattr(current_q, 'question', ''),
                    results=results,
                    refusal_position=refusal_position,
                )

                try:
                    new_result = thread_llm.fuse_query(
                        path=getattr(current_q, 'path', []),
                        seed_question=seed.question,
                        seed_answer=seed.original_answer,
                        category=category,
                        start_entity=getattr(current_q, 'start_entity', ''),
                        anchor_entity=getattr(current_q, 'anchor_entity', ''),
                        answer_slot=_seed_answer_slot(seed),
                        refusal_position=refusal_position,
                        prefix_hops=prefix_hops,
                        model=config.MODEL_HIGH,
                        retry_feedback=feedback,
                    )
                except APIError as e:
                    return (current_q, False, f"API error on retry: {e}", retries_done)

                if not new_result.get("question"):
                    return (current_q, False, results, retries_done)

                # Update question with new fusion result
                current_q = FusedQuestion(
                    question_id=getattr(q, 'question_id', ''),
                    category=getattr(q, 'category', ''),
                    seed_id=getattr(q, 'seed_id', ''),
                    question=new_result["question"],
                    answer=new_result.get("answer", "ABSTAIN"),
                    abstain_reason=new_result.get("abstain_reason"),
                    seed_question=seed.question,
                    path=getattr(q, 'path', []),
                    num_hops=getattr(q, 'num_hops', 0),
                    start_entity=getattr(q, 'start_entity', ''),
                    anchor_entity=getattr(q, 'anchor_entity', ''),
                    backward_anchor_name=getattr(q, 'backward_anchor_name', ''),
                    forward_bridge_name=getattr(q, 'forward_bridge_name', ''),
                    fusion_metadata={
                        **(getattr(q, 'fusion_metadata', {}) or {}),
                        "retry_count": attempt + 1,
                    },
                )
                retries_done += 1

            return (current_q, False, results, retries_done)

        try:
            from tqdm import tqdm as _tqdm
            pbar_cls = _tqdm
        except ImportError:
            pbar_cls = None

        with open(output_file, "a" if args.resume else "w", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                futures = {executor.submit(_check_and_retry, t): t for t in check_tasks}

                pbar = pbar_cls(
                    total=len(check_tasks),
                    desc=f"  Check [{category}]",
                    unit="q",
                ) if pbar_cls else None

                for future in as_completed(futures):
                    source_q, _source_seed = futures[future]
                    try:
                        current_q, passed_check, results, retries_done = future.result()
                    except Exception as exc:
                        current_q = source_q
                        passed_check = False
                        results = f"quality_check_exception: {type(exc).__name__}: {exc}"
                        retries_done = 0

                    if retries_done > 0:
                        stats["retried"] += 1

                    if passed_check:
                        status = "passed"
                        if isinstance(results, dict):
                            current_q.fusion_metadata = current_q.fusion_metadata or {}
                            current_q.fusion_metadata["quality_check"] = results
                        passed.append(current_q)
                        stats["passed"] += 1
                    elif isinstance(results, str):
                        stats["api_errors"] += 1
                        status = "error"
                        current_q.fusion_metadata = current_q.fusion_metadata or {}
                        current_q.fusion_metadata["quality_check_error"] = results
                        errors.append(current_q)
                    else:
                        status = "rejected"
                        stats["rejected"] += 1
                        if results:
                            current_q.fusion_metadata = current_q.fusion_metadata or {}
                            current_q.fusion_metadata["quality_check"] = results
                            if not results.get('format_ok', True):
                                stats["fail_format"] += 1
                            if not results.get('no_entity_leakage', True):
                                stats["fail_entity_leak"] += 1
                            sem = results.get('semantic_quality', {})
                            if sem and not sem.get('passed', True):
                                stats["fail_semantic"] += 1
                        rejected.append(current_q)

                    with write_lock:
                        record = current_q.to_dict()
                        record["check_status"] = status
                        record["retries"] = retries_done
                        source_seed = seed_lookup.get(getattr(source_q, "seed_id", None))
                        record["quality_check_stage_version"] = QUALITY_CHECK_STAGE_VERSION
                        record["quality_check_input_hash"] = (
                            _quality_check_input_hash(source_q, source_seed)
                            if source_seed else ""
                        )
                        checkpoint_records[record["id"]] = record
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fh.flush()
                        os.fsync(fh.fileno())

                    if pbar:
                        pbar.set_postfix(
                            ok=stats["passed"],
                            retry=stats["retried"],
                            rej=stats["rejected"],
                            err=stats["api_errors"],
                        )
                        pbar.update(1)

                if pbar:
                    pbar.close()

        # Keep one current record per question and discard stale QC versions.
        with open(output_file, "w", encoding="utf-8") as f:
            for qid in sorted(checkpoint_records):
                f.write(json.dumps(checkpoint_records[qid], ensure_ascii=False) + "\n")

        checked_questions[category] = passed

        print(f"    Results: {stats['passed']} passed, {stats['rejected']} rejected, "
              f"{stats['api_errors']} errors")
        print(f"    Retried: {stats['retried']} questions re-fused")
        if stats["fail_format"]:
            print(f"    Failed format: {stats['fail_format']}")
        if stats["fail_entity_leak"]:
            print(f"    Failed entity leakage: {stats['fail_entity_leak']}")
        if stats["fail_semantic"]:
            print(f"    Failed semantic quality: {stats['fail_semantic']}")

        # Write audit files
        audit_sets = {"rejected": rejected, "errors": errors}
        for suffix, items in audit_sets.items():
            audit_file = os.path.join(
                config.INTERMEDIATE_DIR,
                f"quality_check_{suffix}_{category}.jsonl"
            )
            with open(audit_file, "w", encoding="utf-8") as f:
                for q in items:
                    f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
            print(f"    Saved {len(items)} {suffix} records to {audit_file}")

    return checked_questions


def _load_id_cache(path: str, version: str) -> Dict[str, Dict]:
    cache = {}
    if not os.path.exists(path):
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("definition_version") == version and row.get("id"):
                cache[row["id"]] = row
    return cache


def _save_id_cache(path: str, cache: Dict[str, Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for key in sorted(cache):
            f.write(json.dumps(cache[key], ensure_ascii=False) + "\n")


def _run_cached_stage(
    *,
    items: List[FusedQuestion],
    cache_path: str,
    version: str,
    input_hash_fn,
    worker_fn,
    args,
    label: str,
) -> Dict[str, Dict]:
    """Run an item-level LLM stage with content-addressed, retryable caching."""
    cache = _load_id_cache(cache_path, version)
    pending = []
    for q in items:
        item_id = getattr(q, "question_id", "")
        expected_hash = input_hash_fn(q)
        row = cache.get(item_id)
        if (
            row is None
            or row.get("input_hash") != expected_hash
            or row.get("error")
        ):
            pending.append(q)

    print(f"  {label}: {len(items) - len(pending)} cached, {len(pending)} pending")
    if not pending:
        return cache

    try:
        from tqdm import tqdm as _tqdm
    except ImportError:
        _tqdm = None

    pbar = _tqdm(total=len(pending), desc=f"  {label}", unit="q") if _tqdm else None
    cache_lock = threading.Lock()
    failures = []
    completed = 0
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(worker_fn, q): q for q in pending}
        for future in as_completed(futures):
            q = futures[future]
            item_id = getattr(q, "question_id", "")
            row = {
                "id": item_id,
                "definition_version": version,
                "input_hash": input_hash_fn(q),
            }
            try:
                decision = future.result()
                if not isinstance(decision, dict):
                    raise TypeError(f"{label} returned {type(decision).__name__}")
                row.update(decision)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                failures.append(item_id)
            with cache_lock:
                cache[item_id] = row
                completed += 1
                if completed % 25 == 0:
                    _save_id_cache(cache_path, cache)
            if pbar:
                pbar.update(1)
                pbar.set_postfix(errors=len(failures))

    if pbar:
        pbar.close()
    _save_id_cache(cache_path, cache)
    if failures:
        examples = ", ".join(failures[:10])
        raise RuntimeError(
            f"{label} failed for {len(failures)} items; resume retries them. "
            f"Examples: {examples}"
        )
    return cache


def _infer_refusal_position_from_question(q: FusedQuestion) -> str:
    meta = getattr(q, "fusion_metadata", {}) or {}
    path_id = str(meta.get("path_id") or getattr(q, "question_id", "") or "")
    prefix = path_id.split("_", 1)[0]
    if prefix == "mid":
        return "middle"
    if prefix in {"root", "terminal"}:
        return prefix
    return str(meta.get("refusal_position") or "unknown")


def _apply_project_hops(q: FusedQuestion, project_hops: int) -> None:
    project_hops = max(1, min(5, int(project_hops)))
    q.num_hops = project_hops


def post_qc_calibrate_questions(
    questions_by_cat: Dict[str, List[FusedQuestion]],
    seeds_by_cat: Dict[str, List[SeedQuestion]],
    args,
) -> Dict[str, List[FusedQuestion]]:
    """Run the historical post-QC sequence as one integrated pipeline stage."""
    print("\n" + "=" * 60)
    print("  Stage 3.6: Post-QC Hop/Rationale Calibration")
    print("=" * 60)

    all_questions = [q for questions in questions_by_cat.values() for q in questions]
    if not all_questions:
        print("  No QC-passed questions to calibrate")
        return questions_by_cat

    seed_lookup = {
        seed.id: seed
        for seeds in seeds_by_cat.values()
        for seed in seeds
    }

    cause_cache_path = os.path.join(
        config.INTERMEDIATE_DIR, "refusal_cause_audit_cache.jsonl"
    )

    def audit_cause_one(q: FusedQuestion) -> Dict:
        seed = seed_lookup.get(getattr(q, "seed_id", ""))
        if seed is None:
            raise ValueError(
                f"Missing seed metadata for {getattr(q, 'question_id', '')}"
            )
        return audit_refusal_cause(
            LLMClient(),
            category=getattr(q, "category", ""),
            question=getattr(q, "question", ""),
            abstain_reason=getattr(q, "abstain_reason", "") or "",
            seed_question=seed.question,
            seed_abstain_rationale=_seed_abstain_rationale(seed) or "",
            seed_original_answer=seed.original_answer or "",
            seed_answer_slot=_seed_answer_slot(seed) or "",
            model=config.QUALITY_JUDGE_MODEL,
        )

    cause_cache = _run_cached_stage(
        items=all_questions,
        cache_path=cause_cache_path,
        version=REFUSAL_CAUSE_AUDIT_VERSION,
        input_hash_fn=lambda q: _stage_input_hash(
            REFUSAL_CAUSE_AUDIT_VERSION,
            {
                "question": _question_contract(q),
                "seed": _seed_contract(
                    seed_lookup[getattr(q, "seed_id", "")]
                ),
            },
        ),
        worker_fn=audit_cause_one,
        args=args,
        label="Refusal-cause preservation audit",
    )

    cause_rejected = [
        q
        for q in all_questions
        if not cause_cache[getattr(q, "question_id", "")].get(
            "refusal_cause_preserved", False
        )
    ]
    cause_retained = [
        q
        for q in all_questions
        if cause_cache[getattr(q, "question_id", "")].get(
            "refusal_cause_preserved", False
        )
    ]
    cause_rejected_path = os.path.join(
        config.INTERMEDIATE_DIR, "refusal_cause_rejected.jsonl"
    )
    with open(cause_rejected_path, "w", encoding="utf-8") as f:
        for q in cause_rejected:
            row = q.to_dict()
            row["refusal_cause_audit"] = cause_cache[
                getattr(q, "question_id", "")
            ]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"  Refusal-cause audit: {len(cause_retained)} retained, "
        f"{len(cause_rejected)} rejected"
    )

    surface_cache_path = os.path.join(
        config.INTERMEDIATE_DIR, "surface_hop_audit_cache.jsonl"
    )
    surface_cache = _run_cached_stage(
        items=cause_retained,
        cache_path=surface_cache_path,
        version=SURFACE_HOP_AUDIT_VERSION,
        input_hash_fn=lambda q: _stage_input_hash(
            SURFACE_HOP_AUDIT_VERSION, _question_contract(q)
        ),
        worker_fn=lambda q: audit_surface_hops(
            LLMClient(),
            item_id=getattr(q, "question_id", ""),
            category=getattr(q, "category", ""),
            refusal_position=_infer_refusal_position_from_question(q),
            question=getattr(q, "question", ""),
            seed_question=getattr(q, "seed_question", ""),
            abstain_reason=getattr(q, "abstain_reason", "") or "",
            path=getattr(q, "path", []) or [],
            labeled_kg_hops=int(getattr(q, "num_hops", 0) or 0),
            prefix_hops=(getattr(q, "fusion_metadata", {}) or {}).get("prefix_hops"),
            suffix_hops=(getattr(q, "fusion_metadata", {}) or {}).get("suffix_hops"),
            model=config.QUALITY_JUDGE_MODEL,
        ),
        args=args,
        label="Path-aware surface audit",
    )

    surface_matched = []
    surface_mismatched = []
    for q in cause_retained:
        decision = surface_cache[getattr(q, "question_id", "")]
        if decision.get("matches_labeled_hops"):
            surface_matched.append(q)
        else:
            surface_mismatched.append(q)

    print(
        f"  Surface audit: {len(surface_matched)} labels confirmed, "
        f"{len(surface_mismatched)} require project-level relabeling"
    )

    def relabel_one(q: FusedQuestion) -> Dict:
        checker = create_quality_checker(LLMClient())
        return checker.relabel_project_hops(
            question=getattr(q, "question", ""),
            seed_question=getattr(q, "seed_question", ""),
            abstain_reason=getattr(q, "abstain_reason", "") or "",
            category=getattr(q, "category", ""),
            refusal_position=_infer_refusal_position_from_question(q),
            old_num_hops=int(getattr(q, "num_hops", 0) or 0),
        )

    hop_cache_path = os.path.join(
        config.INTERMEDIATE_DIR, "project_hop_relabel_cache.jsonl"
    )
    hop_cache = _run_cached_stage(
        items=surface_mismatched,
        cache_path=hop_cache_path,
        version=PROJECT_HOP_RELABEL_CACHE_VERSION,
        input_hash_fn=lambda q: _stage_input_hash(
            PROJECT_HOP_RELABEL_CACHE_VERSION,
            {
                "question": _question_contract(q),
                "surface_audit": surface_cache.get(
                    getattr(q, "question_id", ""), {}
                ),
            },
        ),
        worker_fn=relabel_one,
        args=args,
        label="Project-level hop relabel",
    )

    cause_retained_ids = {
        getattr(q, "question_id", "") for q in cause_retained
    }
    calibrated_by_cat: Dict[str, List[FusedQuestion]] = {}
    single_hop_removed: List[FusedQuestion] = []
    for category, questions in questions_by_cat.items():
        kept = []
        for q in questions:
            item_id = getattr(q, "question_id", "")
            if item_id not in cause_retained_ids:
                continue
            surface_decision = surface_cache[item_id]
            if surface_decision.get("matches_labeled_hops"):
                project_hops = int(
                    surface_decision[
                        "recommended_total_hops_including_refusal"
                    ]
                )
                is_multihop = project_hops >= 2
            else:
                decision = hop_cache.get(item_id)
                if decision is None:
                    raise RuntimeError(
                        f"Missing project-hop relabel decision for {item_id}"
                    )
                project_hops = int(decision["num_hops"])
                is_multihop = bool(decision.get("is_multihop"))

            _apply_project_hops(q, project_hops)
            if project_hops <= 1 or not is_multihop:
                single_hop_removed.append(q)
            else:
                kept.append(q)
        calibrated_by_cat[category] = kept

    removed_file = os.path.join(config.INTERMEDIATE_DIR, "post_qc_single_hop_removed.jsonl")
    with open(removed_file, "w", encoding="utf-8") as f:
        for q in single_hop_removed:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
    print(f"  Wrote {len(single_hop_removed)} single-hop removals to {removed_file}")

    relabeled_retained = [
        q
        for questions in calibrated_by_cat.values()
        for q in questions
        if getattr(q, "question_id", "") in hop_cache
    ]

    def calibrate_reason_one(q: FusedQuestion) -> Dict:
        checker = create_quality_checker(LLMClient())
        return checker.calibrate_abstain_reason(
            item_id=getattr(q, "question_id", ""),
            question=getattr(q, "question", ""),
            seed_question=getattr(q, "seed_question", ""),
            abstain_reason=getattr(q, "abstain_reason", "") or "",
            category=getattr(q, "category", ""),
            refusal_position=_infer_refusal_position_from_question(q),
            num_hops=int(getattr(q, "num_hops", 0) or 0),
        )

    rationale_cache_path = os.path.join(
        config.INTERMEDIATE_DIR, "abstain_reason_calibration_cache.jsonl"
    )
    rationale_cache = _run_cached_stage(
        items=relabeled_retained,
        cache_path=rationale_cache_path,
        version=ABSTAIN_REASON_CALIBRATION_CACHE_VERSION,
        input_hash_fn=lambda q: _stage_input_hash(
            ABSTAIN_REASON_CALIBRATION_CACHE_VERSION, _question_contract(q)
        ),
        worker_fn=calibrate_reason_one,
        args=args,
        label="Gold-rationale calibration",
    )

    for q in relabeled_retained:
        item_id = getattr(q, "question_id", "")
        decision = rationale_cache.get(item_id)
        if decision is None:
            raise RuntimeError(
                f"Missing abstain-rationale calibration for {item_id}"
            )
        if decision.get("needs_revision"):
            q.abstain_reason = (
                decision.get("calibrated_abstain_reason")
                or q.abstain_reason
            )

    return calibrated_by_cat


def _is_retryable(results: Dict) -> bool:
    """Check if quality check failure can be fixed by re-fusion.

    Format, entity leakage, and semantic quality failures are retryable
    because the LLM can rewrite the question to fix them.
    """
    if not isinstance(results, dict):
        return False

    # All current check types (format, entity leakage, semantic) are retryable
    return True


# Per-failure-type retry budgets. When multiple failure types co-occur on a
# single check, the max budget across present types is used.
_RETRY_BUDGET_BY_TYPE = {
    "COH":  0,   # incoherent chain — re-phrasing can't fix a broken path
    "POS":  1,   # refusal position — occasionally fixable by re-phrasing
    "LEAK": 3,   # entity leakage — pure phrasing problem
}


def _classify_failures(results: Dict) -> List[str]:
    """Map a quality_check result dict to a list of failure-type tags."""
    if not isinstance(results, dict):
        return []
    tags = []
    leak = results.get('entity_leakage_details') or {}
    if leak.get('leaked_entities'):
        tags.append("LEAK")
    sem = results.get('semantic_quality') or {}
    if sem:
        if not sem.get('coherence', True):
            tags.append("COH")
        if not sem.get('refusal_position_correct', True):
            tags.append("POS")
    return tags


def _retry_budget_for(results: Dict) -> int:
    """Compute the retry budget for this specific failure.

    Returns the MAX budget across all failure types present, so a check that
    fails on both LEAK (budget 3) and COH (budget 0) still gets 3 retries.
    Returns 0 if there are no recognized failure types (defensive default).
    """
    tags = _classify_failures(results)
    if not tags:
        return 0
    return max(_RETRY_BUDGET_BY_TYPE.get(t, 0) for t in tags)


def _build_retry_feedback(
    prev_question: str,
    results: Dict,
    refusal_position: str,
) -> str:
    """Construct rich, actionable retry feedback for the fusion LLM.

    Includes:
      - the previous question verbatim (so the model sees what to replace)
      - the auditor's failure_reasons (one-line flags)
      - the auditor's full `analysis` text (the most actionable signal)
      - per-failure-type repair instructions (entity leakage,
        coherence, refusal position)
      - explicit list of leaked entities, if any
    """
    sem = results.get('semantic_quality') or {}
    leak = results.get('entity_leakage_details') or {}
    leaked_entities = leak.get('leaked_entities') or []
    failure_reasons = results.get('failure_reasons') or []
    analysis = sem.get('analysis', '')

    parts = []

    if prev_question:
        parts.append(f"PREVIOUS QUESTION (do not reuse this phrasing):\n  {prev_question}")

    if failure_reasons:
        parts.append("AUDITOR FLAGGED:")
        for r in failure_reasons:
            parts.append(f"  - {r}")

    if analysis:
        parts.append(f"AUDITOR ANALYSIS:\n  {analysis}")

    repair = []

    if leaked_entities:
        names = ', '.join(f'"{e}"' for e in leaked_entities)
        repair.append(
            f"Entity leakage — the following entity names appear verbatim but MUST be hidden: "
            f"{names}. Replace each with a definite description that uniquely identifies "
            f"the entity without naming it (e.g., instead of \"Phaseolus vulgaris\", say "
            f"\"the species of common bean\")."
        )

    if not sem.get('coherence', True):
        repair.append(
            "Coherence — the reasoning steps must stay within a connected knowledge "
            "domain. Do NOT bridge entities through word ambiguity (e.g., one sense of "
            "a homonym to an unrelated sense, or a personal name to an unrelated place "
            "with the same name). If the only available bridge is lexical, prefer to "
            "drop a hop rather than keep an incoherent jump."
        )

    if not sem.get('refusal_position_correct', True):
        repair.append(
            f"Refusal position — the chain must actually break at the intended "
            f"'{refusal_position}' position. Re-check step by step which hop is "
            f"unanswerable; if every hop resolves until the very last clause, the "
            f"effective position is 'terminal', not '{refusal_position}'. Either "
            f"rephrase so the break occurs at '{refusal_position}', or flag this "
            f"to the caller — do not paper over the mismatch."
        )

    if repair:
        parts.append("HOW TO FIX:")
        for r in repair:
            parts.append(f"  - {r}")

    parts.append(
        "Regenerate the question so it passes BOTH dimensions (coherence, "
        "refusal position) and contains NO hidden entity names verbatim."
    )

    return "\n".join(parts)


def finalize_dataset(
    questions_by_cat: Dict,
    args,
):
    """Finalize and save the benchmark dataset."""
    print("\n" + "=" * 60)
    print("  Stage 4: Finalize Dataset")
    print("=" * 60)

    # Final safety-net dedup: ensure one question per unique path per category
    total_before = sum(len(v) for v in questions_by_cat.values())
    for cat, questions in questions_by_cat.items():
        seen_path = set()
        deduped = []
        for q in questions:
            path_fp = tuple(step.get("qid", step.get("title", "")) for step in q.path) if q.path else ()
            if path_fp in seen_path:
                continue
            seen_path.add(path_fp)
            deduped.append(q)
        if len(deduped) < len(questions):
            print(f"  [{cat}] Final dedup: {len(questions)} -> {len(deduped)} (removed {len(questions) - len(deduped)} path duplicates)")
        questions_by_cat[cat] = deduped
    total_after = sum(len(v) for v in questions_by_cat.values())
    if total_before != total_after:
        print(f"  Final dedup total: {total_before} -> {total_after}")

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    records = [
        final_record(q)
        for category in ("FP", "AU", "UC")
        for q in questions_by_cat.get(category, [])
    ]
    merged_file = os.path.join(config.OUTPUT_DIR, "hoprefusalbench.jsonl")
    temporary = f"{merged_file}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    os.replace(temporary, merged_file)

    total = len(records)
    print(f"\n  Total: {total} questions saved to {merged_file}")

    stats = {
        "total_questions": total,
        "by_category": defaultdict(int),
        "by_num_hops": defaultdict(int),
        "by_refusal_position": defaultdict(int),
        "hop_count_convention": (
            "num_hops counts the full apparent task including the refusal step"
        ),
    }

    for record in records:
        stats["by_category"][record["category"]] += 1
        stats["by_num_hops"][str(record["num_hops"])] += 1
        stats["by_refusal_position"][record["refusal_position"]] += 1

    stats_file = os.path.join(config.OUTPUT_DIR, "statistics.json")
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Statistics saved to {stats_file}")

    manifest_path = os.path.join(
        config.OUTPUT_DIR, "hoprefusalbench.manifest.json"
    )
    write_json(
        manifest_path,
        dataset_manifest(
            merged_file,
            records,
            construction=getattr(args, "run_manifest", {}),
        ),
    )
    print(f"  Dataset manifest saved to {manifest_path}")

    print(f"\n  To evaluate, run:")
    print(f"    python evaluate.py --dataset {merged_file} --results <results.jsonl>")


def _construction_run_manifest(
    args,
    seeds_by_cat: Dict[str, List[SeedQuestion]],
) -> Dict:
    seed_records = [
        _seed_contract(seed)
        for category in sorted(seeds_by_cat)
        for seed in seeds_by_cat[category]
    ]
    return {
        "pipeline_version": CONSTRUCTION_PIPELINE_VERSION,
        "seed_sha256": content_hash(seed_records),
        "seed_count": len(seed_records),
        "categories": sorted(seeds_by_cat),
        "refusal_positions": sorted(
            p.strip() for p in args.refusal_position.split(",") if p.strip()
        ),
        "walk_kg_hop_counts": sorted(
            int(h) for h in args.hop_counts.split(",") if h.strip()
        ),
        "paths_per_seed": int(args.paths_per_seed),
        "model_low": config.MODEL_LOW,
        "model_high": config.MODEL_HIGH,
        "quality_judge_model": config.QUALITY_JUDGE_MODEL,
        "stage_versions": {
            "walk": WALK_STAGE_VERSION,
            "fusion": FUSION_STAGE_VERSION,
            "quality_check": QUALITY_CHECK_STAGE_VERSION,
            "refusal_cause_audit": REFUSAL_CAUSE_AUDIT_VERSION,
            "surface_hop_audit": SURFACE_HOP_AUDIT_VERSION,
            "project_hop_relabel": PROJECT_HOP_RELABEL_CACHE_VERSION,
            "rationale_calibration": ABSTAIN_REASON_CALIBRATION_CACHE_VERSION,
        },
        "prompt_sha256": content_hash({
            "semantic_quality": config.SEMANTIC_QUALITY_CHECK_PROMPT,
            "refusal_cause": make_refusal_cause_prompt(
                category="{category}",
                question="{question}",
                abstain_reason="{abstain_reason}",
                seed_question="{seed_question}",
                seed_abstain_rationale="{seed_abstain_rationale}",
                seed_original_answer="{seed_original_answer}",
                seed_answer_slot="{seed_answer_slot}",
            ),
            "project_hop": config.PROJECT_HOP_RELABEL_PROMPT,
            "rationale": config.ABSTAIN_REASON_CALIBRATION_PROMPT,
            "surface_hop": SURFACE_HOP_AUDIT_PROMPT,
        }),
    }


def _prepare_work_dir(args, manifest: Dict) -> None:
    work_dir = os.path.abspath(args.work_dir)
    manifest_path = os.path.join(work_dir, "run_manifest.json")
    if args.fresh and args.resume:
        raise ValueError("--fresh and --resume are mutually exclusive")

    if args.fresh and os.path.exists(work_dir):
        protected = {
            os.path.abspath(os.sep),
            os.path.abspath(config.PROJECT_ROOT),
            os.path.abspath(config.OUTPUT_DIR),
        }
        if work_dir in protected or not work_dir.startswith(
            os.path.abspath(config.PROJECT_ROOT) + os.sep
        ):
            raise ValueError(f"Refusing to clear unsafe work directory: {work_dir}")
        shutil.rmtree(work_dir)

    existing_entries = []
    if os.path.isdir(work_dir):
        existing_entries = [
            name for name in os.listdir(work_dir)
            if name not in {".DS_Store"}
        ]

    if args.resume:
        if not os.path.exists(manifest_path):
            raise ValueError(
                f"Cannot resume {work_dir}: run_manifest.json is missing. "
                "Use the original work directory or start with --fresh."
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            previous = json.load(f)
        if previous != manifest:
            raise ValueError(
                "Resume configuration does not match the work-directory manifest. "
                "Start a fresh run instead of mixing construction versions."
            )
    elif existing_entries:
        raise ValueError(
            f"Work directory is not empty: {work_dir}. "
            "Use --resume for the same manifest or --fresh to rebuild it."
        )

    os.makedirs(work_dir, exist_ok=True)
    write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(
        description="HopRefusalBench Construction Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Paths
    parser.add_argument("--kg-path", default="",
                        help="Path to KILT SQLite index database")
    parser.add_argument("--seed-dir", default=config.SEED_DATA_DIR,
                        help="Directory containing seed datasets")
    parser.add_argument("--output-dir", default=config.OUTPUT_DIR,
                        help="Output directory for final dataset")
    parser.add_argument(
        "--work-dir",
        default=os.path.join(config.INTERMEDIATE_DIR, "build_v1"),
        help="Isolated directory for resumable construction checkpoints",
    )

    parser.add_argument("--kilt-jsonl-path", default=config.KILT_JSONL_PATH,
                        help="Path to kilt_knowledgesource.json")
    parser.add_argument("--kilt-db-path", default=config.KILT_DB_PATH,
                        help="Path to KILT SQLite index database")

    parser.add_argument("--refusal-position", default="terminal",
                        help="Comma-separated refusal positions: terminal,root,middle")

    # Pipeline stages
    parser.add_argument("--use-sample-seeds", action="store_true",
                        help="Use sample seeds for testing")
    parser.add_argument("--categories", default="",
                        help="Comma-separated categories to process (default: all)")

    # Walk parameters
    parser.add_argument("--paths-per-seed", type=int, default=5,
                        help="Number of paths to generate per seed")
    parser.add_argument("--hop-counts", default="1,2,3,4",
                        help="Comma-separated hop counts (excluding the refusal hop). "
                             "Total question hops including refusal = hop_count + 1. "
                             "Values <2 only apply to terminal/root; middle is auto-skipped for hop=1.")

    # Execution
    parser.add_argument("--max-workers", type=int, default=config.MAX_WORKERS,
                        help="Number of parallel workers")
    parser.add_argument("--max-samples-per-category", type=int, default=None,
                        help="Maximum number of final questions per category")
    parser.add_argument("--skip-kg-setup", action="store_true",
                        help="Skip knowledge graph setup")
    parser.add_argument("--skip-walk", action="store_true",
                        help="Skip walk stage")
    parser.add_argument("--skip-fusion", action="store_true",
                        help="Skip query fusion stage")
    parser.add_argument("--resume", action="store_true",
                        help="Resume only checkpoints matching the run manifest")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Clear the selected work directory before a clean end-to-end run",
    )
    args = parser.parse_args()

    # Update config with args
    config.OUTPUT_DIR = args.output_dir
    config.INTERMEDIATE_DIR = os.path.abspath(args.work_dir)
    config.MAX_WORKERS = args.max_workers

    # KILT-only graph path.
    if not args.kg_path:
        args.kg_path = args.kilt_db_path or config.KILT_DB_PATH

    print("\n" + "=" * 60)
    print("  HopRefusalBench Construction Pipeline")
    print("=" * 60)
    print("  KG source: kilt")
    print(f"  KG path:   {args.kg_path}")
    print(f"  Output: {args.output_dir}")
    print(f"  Categories: {args.categories or 'all'}")
    print(f"  Hop counts: {args.hop_counts}")
    print(f"  Workers: {args.max_workers}")
    print(f"  Refusal position: {args.refusal_position}")
    if args.max_samples_per_category:
        print(f"  Max per category: {args.max_samples_per_category}")
        config.TARGET_SAMPLES_PER_CATEGORY = args.max_samples_per_category
    if args.resume:
        print(f"  Mode: RESUME (skip stages with existing output)")

    # Stage 0: Setup KG
    if not args.skip_kg_setup:
        kg = setup_knowledge_graph(args)
    else:
        kg = KiltGraph(db_path=args.kg_path, jsonl_path=args.kilt_jsonl_path)

    # Stage 1: Load seeds
    seeds_by_cat = load_seeds(args)
    if not seeds_by_cat:
        print("\n  Error: No seeds loaded!")
        sys.exit(1)

    # Filter to seeds with anchors
    seeds_with_anchors = extract_anchor_entities(seeds_by_cat)
    args.run_manifest = _construction_run_manifest(args, seeds_with_anchors)
    _prepare_work_dir(args, args.run_manifest)

    # Stage 2: Walk
    walk_file = os.path.join(config.INTERMEDIATE_DIR, "kilt_walk_paths.jsonl")
    if not args.skip_walk:
        paths_by_cat = perform_kilt_walks(kg, seeds_with_anchors, args)
    elif args.resume and os.path.exists(walk_file):
        print(f"\n  Loading KILT walk paths from {walk_file} ...")
        paths_by_cat = _load_kilt_paths(walk_file)
    else:
        print(f"\n  Skipping walk stage (--skip-walk)")
        paths_by_cat = {}

    if not paths_by_cat:
        print("\n  Error: No paths generated!")
        sys.exit(1)

    # Stage 3: Query fusion
    if args.skip_fusion:
        questions_by_cat = _load_fused_questions(paths_by_cat, prefix="kilt_fused")
        quality_filter = QualityFilter()
        questions_by_cat = {
            category: quality_filter.deduplicate(quality_filter.filter(questions))
            for category, questions in questions_by_cat.items()
        }
    else:
        # fuse_kilt_queries has internal resume logic that skips already-fused
        # path IDs from existing files.
        questions_by_cat = fuse_kilt_queries(paths_by_cat, seeds_with_anchors, args)

    # Stage 3.5: Quality check
    if questions_by_cat:
        questions_by_cat = quality_check_questions(
            questions_by_cat, seeds_with_anchors, args
        )

    # Stage 3.6: project-hop relabeling and gold-rationale calibration
    if questions_by_cat:
        questions_by_cat = post_qc_calibrate_questions(
            questions_by_cat, seeds_with_anchors, args
        )

    # Stage 4: Finalize
    if questions_by_cat:
        finalize_dataset(questions_by_cat, args)

    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print("=" * 60)


def _load_kilt_paths(paths_file: str) -> Dict[str, List]:
    """Load KILT walk paths from intermediate file."""
    from .kilt_walk import KiltWalkPath, KiltWalkNode

    paths_by_cat = defaultdict(list)
    with open(paths_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                path = KiltWalkPath(
                    path_id=data["path_id"],
                    category=data["category"],
                    seed_id=data["seed_id"],
                    refusal_position=data.get("refusal_position", "terminal"),
                    num_hops=data["num_hops"],
                    anchor_title=data.get("anchor_title", ""),
                    anchor_qid=data.get("anchor_qid"),
                    forward_bridge=data.get("forward_bridge", ""),
                    forward_bridge_page=data.get("forward_bridge_page", ""),
                    prefix_hops=data.get("prefix_hops", 0),
                    suffix_hops=data.get("suffix_hops", 0),
                    suffix_starts_from_bridge=data.get("suffix_starts_from_bridge", False),
                    nodes=[
                        KiltWalkNode(
                            title=n["title"],
                            anchor_text=n.get("anchor_text", ""),
                            description=n.get("description", ""),
                            edge_snippet=n.get("edge_snippet", ""),
                            wikidata_qid=n.get("wikidata_qid"),
                        )
                        for n in data["nodes"]
                    ],
                )
                paths_by_cat[data["category"]].append(path)
            except Exception as e:
                print(f"  Warning: skipping invalid path line: {e}")

    total = sum(len(v) for v in paths_by_cat.values())
    print(f"  Loaded {total} paths from {paths_file}")
    return dict(paths_by_cat)


def _load_fused_questions(paths_by_cat: Dict, prefix: str = "fused") -> Dict[str, List]:
    """Load fused questions from intermediate files."""
    from .query_fusion import FusedQuestion

    questions_by_cat = {}
    for cat in paths_by_cat:
        fused_file = os.path.join(config.INTERMEDIATE_DIR, f"{prefix}_questions_{cat}.jsonl")
        if os.path.exists(fused_file):
            cat_questions = []
            with open(fused_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        q = FusedQuestion(
                            question_id=data.get("id", ""),
                            category=data.get("category", cat),
                            seed_id=data.get("seed_id", ""),
                            question=data.get("question", ""),
                            answer=data.get("answer", "ABSTAIN"),
                            abstain_reason=data.get("abstain_reason"),
                            seed_question=data.get("seed_question", ""),
                            path=data.get("path", []),
                            num_hops=data.get("num_hops", 0),
                            start_entity=data.get("start_entity", ""),
                            anchor_entity=data.get("anchor_entity", ""),
                            backward_anchor_name=data.get("backward_anchor_name", ""),
                            forward_bridge_name=data.get("forward_bridge_name", ""),
                            fusion_metadata=data.get("fusion_metadata", {}),
                        )
                        cat_questions.append(q)
                    except Exception as e:
                        print(f"  Warning: skipping invalid fused question: {e}")
            questions_by_cat[cat] = cat_questions
            print(f"    {cat}: loaded {len(cat_questions)} questions")
        else:
            print(f"    {cat}: no fused file found at {fused_file}")
            questions_by_cat[cat] = []
    return questions_by_cat


if __name__ == "__main__":
    main()
