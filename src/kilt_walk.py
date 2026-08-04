"""Forward walk on KILT Wikipedia graph with LLM-guided anchor selection.

Supports three refusal-position modes:
  - terminal: Walk from anchor for (k-1) steps, reverse to form prefix,
              then attach the unanswerable seed at the end.
  - root:     Walk from the expected-answer-type representative page for k steps,
              prepend the unanswerable seed at the beginning.
  - middle:   Two independent forward walks from anchor (prefix + suffix chains),
              with the unanswerable seed at the junction in the middle.

The walk is similar to DeepDive's random_walk_kilt but adapted for
HopRefusalBench: degree-filtered, LLM-guided candidate selection, and
path serialization for query fusion.
"""

import random
import json as _json
import os as _os
import threading as _threading
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from . import config
from .kilt_graph import KiltGraph
from .llm_client import LLMClient, APIError

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

_DEBUG_LOG_PATH = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    "intermediate", "debug_llm_calls.jsonl",
)
_debug_lock = _threading.Lock()


def _log_debug_call(stage: str, prompt: str, response: str):
    """Append one LLM call record to the debug JSONL file."""
    record = {"stage": stage, "prompt": prompt, "response": response}
    with _debug_lock:
        _os.makedirs(_os.path.dirname(_DEBUG_LOG_PATH), exist_ok=True)
        with open(_DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(_json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class KiltWalkNode:
    """A node in a KILT forward walk path."""
    title: str
    anchor_text: str = ""       # The link text that led to this page
    description: str = ""       # First paragraph or summary
    edge_snippet: str = ""      # Paragraph evidence for the edge that led here
    text_snippet: str = ""      # Longer text for LLM context
    wikidata_qid: Optional[str] = None
    degree: int = 0


@dataclass
class KiltWalkPath:
    """A complete walk path on the KILT Wikipedia graph.

    For terminal refusal: path is stored as anchor ← N1 ← ... ← N_k,
    and the question is constructed as N_k → ... → N1 → [anchor: unanswerable].

    For root refusal: path goes from type_rep → M1 → ... → M_k,
    and the question starts with [anchor: unanswerable], then type_rep → M1 → ... → M_k.

    For middle refusal: nodes = [anchor, A1,...,Ak1, B1,...,Bk2] where
    A-chain is a backlink prefix (reversed in question) and B-chain is a
    forward suffix (kept in order).
    The question is: Ak1 → ... → A1 → [anchor: unanswerable] → B1 → ... → Bk2.
    """
    path_id: str
    category: str
    seed_id: str
    refusal_position: str = "terminal"  # "terminal", "root", or "middle"
    num_hops: int = 0
    nodes: List[KiltWalkNode] = field(default_factory=list)

    # For root refusal: the seed anchor entity info
    anchor_title: str = ""
    anchor_qid: Optional[str] = None

    # For root/middle forward continuation.
    forward_bridge: str = ""
    forward_bridge_page: str = ""  # Wikipedia page for the forward bridge

    # For middle refusal: hop counts for prefix and suffix chains
    prefix_hops: int = 0
    suffix_hops: int = 0

    # Middle suffix may start from forward_bridge page instead of backward_anchor.
    suffix_starts_from_bridge: bool = False

    def get_start_entity(self) -> str:
        """Get the starting entity (first node of the forward walk)."""
        return self.nodes[0].title if self.nodes else ""

    def get_end_entity(self) -> str:
        """Get the ending entity (last node of the forward walk)."""
        return self.nodes[-1].title if self.nodes else ""

    def to_terminal_order(self) -> List[KiltWalkNode]:
        """Return nodes in question-order for terminal refusal (reversed).

        Terminal question goes: far_end → ... → anchor(unanswerable).
        The walk goes: anchor → ... → far_end.
        So question order = reversed walk order.
        """
        return list(reversed(self.nodes))

    def to_forward_order(self) -> List[KiltWalkNode]:
        """Return nodes in walk-order (as-is)."""
        return list(self.nodes)

    def serialize_path(self) -> List[Dict]:
        """Serialize path nodes for fusion prompt."""
        if self.refusal_position == "terminal":
            # Question order: far_end → ... → anchor
            ordered = self.to_terminal_order()
        elif self.refusal_position == "middle":
            # Standard: nodes = [anchor, A1,...,Ak1, B1,...,Bk2]
            # Bridge middle: nodes = [anchor, A1,...,Ak1, bridge_page, B1,...,Bk2]
            # Question order: Ak1 → ... → A1 → anchor → [bridge_page →] B1 → ... → Bk2
            prefix_part = list(reversed(self.nodes[:self.prefix_hops + 1]))
            suffix_part = self.nodes[self.prefix_hops + 1:]
            ordered = prefix_part + suffix_part
        else:
            # Question order: anchor(unanswerable) → type_rep → M1 → ...
            ordered = self.to_forward_order()

        result = []
        text_max_chars = getattr(config, "KILT_WALK_CANDIDATE_TEXT_CHARS", 220)
        for i, node in enumerate(ordered):
            item = {
                "step": i + 1,
                "entity": node.title,
                "qid": node.wikidata_qid or "",
                "anchor_text": node.anchor_text,
                "description": KiltGraph._truncate_text(node.description, text_max_chars) if node.description else "",
                "edge_snippet": node.edge_snippet,
            }
            if (
                self.refusal_position == "middle"
                and self.suffix_starts_from_bridge
                and i == self.prefix_hops + 1
            ):
                item["role"] = "forward_bridge"
                item["counts_as_hop"] = False
                item["note"] = (
                    "Forward bridge for a middle suffix; not a resolved concrete "
                    "answer and not a real hop from the refusal point."
                )
            result.append(item)
        return result


class KiltForwardWalker:
    """Performs guided walks on the KILT Wikipedia graph.

    At each step, the walker:
    1. Gets outgoing body anchors or incoming backlink candidates
    2. Filters candidates by degree, visited set, and minimum effective anchors
    3. Selects up to K candidates and presents them to the LLM
    4. LLM picks the most logically connected next step
    """

    def __init__(
        self,
        kg: KiltGraph,
        llm_client: Optional[LLMClient] = None,
        min_degree: int = 2,
        max_degree: int = 500,
        backward_min_degree: Optional[int] = None,
        backward_max_degree: Optional[int] = None,
        backward_candidate_limit: int = 1000,
        max_candidates: int = 5,
        text_max_paragraphs: int = 4,
        text_max_chars: int = 3000,
        max_anchor_paragraph: Optional[int] = None,
    ):
        self.kg = kg
        self.llm = llm_client or LLMClient()
        self.forward_min_degree = min_degree
        self.forward_max_degree = max_degree
        self.backward_min_degree = (
            config.KILT_BACKWARD_MIN_SOURCE_DEGREE
            if backward_min_degree is None else backward_min_degree
        )
        self.backward_max_degree = (
            config.KILT_BACKWARD_MAX_SOURCE_DEGREE
            if backward_max_degree is None else backward_max_degree
        )
        self.backward_candidate_limit = backward_candidate_limit
        self.max_candidates = max_candidates
        self.text_max_paragraphs = text_max_paragraphs
        self.text_max_chars = text_max_chars
        self.max_anchor_paragraph = (
            getattr(config, "KILT_WALK_MAX_ANCHOR_PARAGRAPH", 5)
            if max_anchor_paragraph is None else max_anchor_paragraph
        )

    def walk(
        self,
        start_title: str,
        num_hops: int,
        category: str = "",
        seed_id: str = "",
        path_id_prefix: str = "",
        first_hop_no_max_degree: bool = True,
        extra_visited: Optional[set] = None,
        direction: str = "forward",
        selection_mode: str = "normal",
        answer_slot: str = "",
    ) -> Optional[KiltWalkPath]:
        """Perform a guided walk from start_title for num_hops steps.

        Args:
            start_title: Wikipedia page title to start from
            num_hops: Number of hops to walk
            category: Question category (FP/AU/UC)
            seed_id: Seed question ID
            path_id_prefix: Prefix for path ID
            first_hop_no_max_degree: If True, first hop has no upper degree bound
                (the start node's neighbors may be high-degree)
            extra_visited: Additional visited nodes to avoid (for middle refusal
                where two walks share a visited set)
            direction: "forward" follows outgoing anchors; "backward" follows
                pages that link to the current page.

        Returns:
            KiltWalkPath if successful, None if the walk gets stuck
        """
        path = KiltWalkPath(
            path_id=f"{path_id_prefix or category}_{seed_id}_h{num_hops}_{random.randint(1000, 9999)}",
            category=category,
            seed_id=seed_id,
            num_hops=num_hops,
        )

        # Get start page info
        start_meta = self.kg.get_page_metadata(start_title)
        if not start_meta:
            print(f"  Start page not found: {start_title}")
            return None

        start_text = self.kg.get_description(start_title)
        current_node = KiltWalkNode(
            title=start_title,
            anchor_text="",
            description=start_text,
            text_snippet=self.kg.get_text(start_title, max_paragraphs=self.text_max_paragraphs, max_chars=self.text_max_chars),
            wikidata_qid=start_meta.get("wikidata_qid"),
            degree=start_meta["num_anchors"],
        )
        path.nodes.append(current_node)

        current_title = start_title
        visited = {start_title.lower()}
        if extra_visited:
            visited.update(extra_visited)

        for step in range(num_hops):
            # Degree bounds: first hop from start may allow high-degree neighbors
            if step == 0 and first_hop_no_max_degree:
                max_deg = None
            else:
                max_deg = self.backward_max_degree if direction == "backward" else self.forward_max_degree

            min_deg = self.backward_min_degree if direction == "backward" else self.forward_min_degree

            if direction == "backward":
                candidates = self.kg.get_in_neighbors(
                    current_title,
                    min_degree=min_deg,
                    max_degree=max_deg,
                    filter_body=True,
                    limit=self.backward_candidate_limit,
                    max_paragraph_id=self.max_anchor_paragraph,
                )
            else:
                candidates = self.kg.get_out_neighbors(
                    current_title,
                    min_degree=min_deg,
                    max_degree=max_deg,
                    filter_body=True,
                    max_paragraph_id=self.max_anchor_paragraph,
                )

            # Filter out visited pages (disambiguation and self-refs
            # are already handled by get_out_neighbors)
            candidates = [
                c for c in candidates
                if c["title"].lower() not in visited
            ]

            if not candidates:
                # Dead-end: do NOT return a truncated path. Returning a
                # shorter walk used to silently produce questions whose
                # num_hops field was lower than the hop count baked into
                # the path id (e.g. id says _h5_ but only 1 edge was walked),
                # which then skewed every per-hop metric downstream.
                print(f"  No valid candidates at step {step + 1}, abandoning walk from {current_title} "
                      f"(requested {num_hops} hops, only reached {len(path.nodes) - 1})")
                return None

            # LLM-guided selection with top-k random sampling for path diversity
            if len(candidates) > 1:
                llm_candidates = self._preselect_candidates_for_llm(candidates)
                selected = self._llm_select_candidate(
                    current_node=current_node,
                    candidates=llm_candidates,
                    visited=visited,
                    path_so_far=[n.title for n in path.nodes],
                    direction=direction,
                    selection_mode=selection_mode,
                    answer_slot=answer_slot,
                )
            else:
                selected = candidates[0]

            # Fetch next page info
            next_title = selected["title"]
            next_text = self.kg.get_description(next_title)
            next_meta = self.kg.get_page_metadata(next_title)

            next_node = KiltWalkNode(
                title=next_title,
                anchor_text=selected.get("anchor_text", ""),
                description=next_text,
                edge_snippet=self.kg.get_edge_snippet(
                    source_title=next_title if direction == "backward" else current_title,
                    target_title=current_title if direction == "backward" else next_title,
                    anchor_text=selected.get("anchor_text", ""),
                    paragraph_id=selected.get("paragraph_id", 0),
                    max_length=getattr(config, "KILT_WALK_CANDIDATE_TEXT_CHARS", 220),
                ),
                text_snippet=self.kg.get_text(next_title, max_paragraphs=self.text_max_paragraphs, max_chars=self.text_max_chars),
                wikidata_qid=next_meta.get("wikidata_qid") if next_meta else None,
                degree=selected.get("degree", 0),
            )

            path.nodes.append(next_node)
            visited.add(next_title.lower())
            current_title = next_title
            current_node = next_node

        path.num_hops = num_hops
        return path

    def _preselect_candidates_for_llm(
        self,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Select the earliest substantive candidates for the LLM.

        We intentionally avoid whole-page diversity here. Links from later
        Wikipedia paragraphs are often background, lists, etymology, or loosely
        related context; exposing them to the LLM made chains drift off-topic.
        """
        if len(candidates) <= self.max_candidates:
            return candidates

        selected = []
        seen = set()

        def add(candidate: Dict[str, Any]) -> bool:
            title = candidate.get("title", "").lower()
            if not title or title in seen:
                return False
            selected.append(candidate)
            seen.add(title)
            return True

        def paragraph_id(candidate: Dict[str, Any]) -> int:
            para = candidate.get("paragraph_id")
            try:
                return int(para or 0)
            except Exception:
                return 0

        remaining = sorted(
            candidates,
            key=lambda c: (paragraph_id(c), int(c.get("degree", 0) or 0)),
        )
        for candidate in remaining:
            add(candidate)
            if len(selected) >= self.max_candidates:
                break

        return selected[:self.max_candidates]

    def walk_terminal(
        self,
        anchor_title: str,
        num_hops: int,
        category: str = "",
        seed_id: str = "",
    ) -> Optional[KiltWalkPath]:
        """Walk backward from anchor for terminal refusal.

        The stored walk is: anchor ← N1 ← N2 ← ... ← N_{num_hops}
        The question will be: N_{num_hops} → ... → N1 → [anchor: unanswerable seed]

        Args:
            anchor_title: The anchor entity's Wikipedia page
            num_hops: Number of hops beyond the anchor (total path length = num_hops + 1)
            category: Question category
            seed_id: Seed question ID
        """
        path = self.walk(
            start_title=anchor_title,
            num_hops=num_hops,
            category=category,
            seed_id=seed_id,
            path_id_prefix=f"terminal_{category}",
            first_hop_no_max_degree=False,
            direction="backward",
        )
        if path:
            path.refusal_position = "terminal"
            path.anchor_title = anchor_title
        return path

    def walk_root(
        self,
        forward_bridge_page: str,
        num_hops: int,
        anchor_title: str = "",
        anchor_qid: Optional[str] = None,
        forward_bridge: str = "",
        category: str = "",
        seed_id: str = "",
        selection_mode: str = "bridge_suffix",
        answer_slot: str = "",
    ) -> Optional[KiltWalkPath]:
        """Walk from the forward bridge's representative page for root refusal.

        The walk produces: forward_bridge → M1 → M2 → ... → M_{num_hops}
        The question starts with the unanswerable seed, then follows:
        [unanswerable seed] → forward_bridge → M1 → ... → M_{num_hops}

        Args:
            forward_bridge_page: Wikipedia page representing the forward bridge
            num_hops: Number of hops from the bridge page
            anchor_title: The original anchor entity title
            anchor_qid: The original anchor entity QID
            forward_bridge: Forward bridge label
            answer_slot: Seed answer slot used to guide candidate selection
            category: Question category
            seed_id: Seed question ID
        """
        path = self.walk(
            start_title=forward_bridge_page,
            num_hops=num_hops,
            category=category,
            seed_id=seed_id,
            path_id_prefix=f"root_{category}",
            # Allow first hop from type page to reach high-degree neighbors
            first_hop_no_max_degree=True,
            selection_mode=selection_mode,
            answer_slot=answer_slot,
        )
        if path:
            path.refusal_position = "root"
            path.anchor_title = anchor_title
            path.anchor_qid = anchor_qid
            path.forward_bridge = forward_bridge
            path.forward_bridge_page = forward_bridge_page
        return path

    def walk_middle(
        self,
        anchor_title: str,
        num_hops: int,
        category: str = "",
        seed_id: str = "",
        suffix_start_title: Optional[str] = None,
        forward_bridge: str = "",
        forward_bridge_page: str = "",
        answer_slot: str = "",
    ) -> Optional[KiltWalkPath]:
        """Walk from anchor for middle refusal using backlink prefix + forward suffix.

        Standard (FP/UC): both chains start from anchor.
          Prefix chain (A): anchor ← A1 ← ... ← Ak1  (reversed in question)
          Suffix chain (B): anchor → B1 → ... → Bk2  (kept in question order)
          Question form: Ak1 → ... → A1 → [anchor: unanswerable] → B1 → ... → Bk2

        Bridge variant (suffix_start_title provided): suffix starts from forward_bridge page.
          Prefix chain (A): anchor ← A1 ← ... ← Ak1  (reversed in question)
          Suffix chain (T): forward_bridge → B1 → ... → Bk2  (kept in question order)
          Question form: Ak1 → ... → A1 → [anchor: unanswerable] → forward_bridge → B1 → ... → Bk2

        Total hops = prefix_hops + suffix_hops = num_hops.
        prefix_hops is randomly chosen from [1, num_hops-1].

        Args:
            anchor_title: The anchor entity's Wikipedia page
            num_hops: Total number of hops (must be >= 2)
            category: Question category
            seed_id: Seed question ID
            suffix_start_title: If provided, suffix walk starts from this page
                instead of anchor (the Stage 1 forward_bridge page)
            forward_bridge: Forward bridge label
            forward_bridge_page: Resolved forward bridge page
            answer_slot: Seed answer slot used to guide suffix candidate selection
        """
        if num_hops < 2:
            return None

        prefix_hops = random.randint(1, num_hops - 1)
        suffix_hops = num_hops - prefix_hops

        # First walk: backlink prefix chain into anchor
        prefix_path = self.walk(
            start_title=anchor_title,
            num_hops=prefix_hops,
            category=category,
            seed_id=seed_id,
            path_id_prefix=f"mid_pre_{category}",
            first_hop_no_max_degree=False,
            direction="backward",
        )
        if not prefix_path or len(prefix_path.nodes) < 2:
            return None

        # Collect visited nodes from prefix chain
        prefix_visited = {n.title.lower() for n in prefix_path.nodes}

        # Determine suffix start point
        actual_suffix_start = suffix_start_title or anchor_title
        is_bridge_middle = bool(suffix_start_title and suffix_start_title != anchor_title)

        # Second walk: suffix chain, avoiding prefix chain nodes
        # For bridge middle (suffix from forward_bridge_page), pass ALL prefix visited nodes
        # For standard middle (suffix from anchor), exclude anchor to avoid dedup conflict
        if is_bridge_middle:
            extra_visited = prefix_visited
        else:
            extra_visited = prefix_visited - {anchor_title.lower()}

        suffix_path = self.walk(
            start_title=actual_suffix_start,
            num_hops=suffix_hops,
            category=category,
            seed_id=seed_id,
            path_id_prefix=f"mid_suf_{category}",
            extra_visited=extra_visited,
            selection_mode="bridge_suffix" if is_bridge_middle else "normal",
            answer_slot=answer_slot if is_bridge_middle else "",
        )
        if not suffix_path or len(suffix_path.nodes) < 2:
            return None

        # Merge prefix and suffix chains
        # Standard: [anchor, A1,...,Ak1] + [B1,...,Bk2] (skip duplicate suffix anchor)
        # Bridge middle: [anchor, A1,...,Ak1] + [bridge_page, B1,...,Bk2] (no overlap, keep all)
        if is_bridge_middle:
            merged_nodes = list(prefix_path.nodes) + suffix_path.nodes
        else:
            merged_nodes = list(prefix_path.nodes) + suffix_path.nodes[1:]

        # Verify no overlap beyond anchor
        titles = [n.title for n in merged_nodes]
        lower_titles = [t.lower() for t in titles]
        if len(lower_titles) != len(set(lower_titles)):
            return None

        # Build merged path
        path_id = f"mid_{category}_{seed_id}_h{num_hops}_{random.randint(1000, 9999)}"
        merged_path = KiltWalkPath(
            path_id=path_id,
            category=category,
            seed_id=seed_id,
            refusal_position="middle",
            num_hops=num_hops,
            nodes=merged_nodes,
            anchor_title=anchor_title,
            forward_bridge=forward_bridge,
            forward_bridge_page=forward_bridge_page,
            prefix_hops=prefix_hops,
            suffix_hops=suffix_hops,
            suffix_starts_from_bridge=is_bridge_middle,
        )

        return merged_path

    def walk_batch(
        self,
        start_title: str,
        target_count: int,
        hop_counts: List[int],
        refusal_position: str = "terminal",
        anchor_title: str = "",
        anchor_qid: Optional[str] = None,
        forward_bridge: str = "",
        forward_bridge_page: str = "",
        category: str = "",
        seed_id: str = "",
        suffix_start_title: Optional[str] = None,
        selection_mode: str = "normal",
        answer_slot: str = "",
        quiet: bool = False,
    ) -> List[KiltWalkPath]:
        """Generate multiple walk paths with different hop counts.

        Args:
            start_title: Starting page title (anchor for terminal, type page for root)
            target_count: Number of paths to generate
            hop_counts: List of hop counts to use
            refusal_position: "terminal", "root", or "middle"
            anchor_title: Anchor entity title (for root refusal metadata)
            anchor_qid: Anchor entity QID
            forward_bridge: Forward bridge label
            forward_bridge_page: Forward bridge representative Wikipedia page
            category: Question category
            seed_id: Seed question ID
            quiet: If True, suppress per-task progress bar (used in concurrent mode)
        """
        paths = []
        seen_paths = set()
        attempts = 0
        max_attempts = target_count * 3

        if tqdm and not quiet:
            pbar = tqdm(total=target_count, desc=f"Walk [{refusal_position}]", unit="path",
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
        else:
            pbar = None

        while len(paths) < target_count and attempts < max_attempts:
            attempts += 1
            num_hops = random.choice(hop_counts)

            if refusal_position == "terminal":
                path = self.walk_terminal(
                    anchor_title=start_title,
                    num_hops=num_hops,
                    category=category,
                    seed_id=seed_id,
                )
            elif refusal_position == "middle":
                path = self.walk_middle(
                    anchor_title=start_title,
                    num_hops=num_hops,
                    category=category,
                    seed_id=seed_id,
                    suffix_start_title=suffix_start_title,
                    forward_bridge=forward_bridge,
                    forward_bridge_page=forward_bridge_page,
                    answer_slot=answer_slot,
                )
            else:
                path = self.walk_root(
                    forward_bridge_page=start_title,
                    num_hops=num_hops,
                    anchor_title=anchor_title,
                    anchor_qid=anchor_qid,
                    forward_bridge=forward_bridge,
                    category=category,
                    seed_id=seed_id,
                    selection_mode=selection_mode,
                    answer_slot=answer_slot,
                )

            if path and len(path.nodes) >= 2:
                path_key = tuple(n.title for n in path.nodes)
                if path_key in seen_paths:
                    if pbar:
                        pbar.set_postfix(status="dup", attempts=attempts)
                    continue
                seen_paths.add(path_key)
                paths.append(path)
                if pbar:
                    pbar.update(1)
                    pbar.set_postfix(hops=num_hops, attempts=attempts)
                else:
                    print(f"  Generated path {len(paths)}/{target_count} "
                          f"({refusal_position}, {num_hops} hops)")
            elif path and len(path.nodes) < 2:
                if pbar:
                    pbar.set_postfix(status="short", attempts=attempts)
                else:
                    print(f"  Path too short ({len(path.nodes)} nodes), retrying")

        if pbar:
            pbar.close()

        return paths

    def _llm_select_candidate(
        self,
        current_node: KiltWalkNode,
        candidates: List[Dict[str, Any]],
        visited: set,
        path_so_far: Optional[List[str]] = None,
        direction: str = "forward",
        selection_mode: str = "normal",
        answer_slot: str = "",
    ) -> Dict[str, Any]:
        """Use LLM to select the best next candidate from the walk.

        Uses top-k selection with random sampling to increase path diversity:
        LLM ranks the top-k candidates, then one is randomly chosen.
        """
        if not candidates:
            raise ValueError("No candidates provided")
        if len(candidates) == 1:
            return candidates[0]

        top_k = getattr(config, "WALK_SELECT_TOP_K", 1)
        top_k = min(top_k, len(candidates))

        capped = candidates[:self.max_candidates]
        candidate_text_chars = getattr(config, "KILT_WALK_CANDIDATE_TEXT_CHARS", 220)

        # Format candidates for LLM. In backward mode, the candidate is a
        # source page that links to the current page using the shown anchor.
        if direction == "backward":
            candidate_text = "\n".join(
                f"{i+1}. {c['title']} --[{c.get('anchor_text', '')}]→ {current_node.title} "
                f"(degree: {c.get('degree', 0)}, paragraph: {c.get('paragraph_id', 0)})\n"
                f"   Definition: {self.kg.get_description(c['title'], max_length=candidate_text_chars)}\n"
                f"   Link evidence: {self.kg.get_edge_snippet(c['title'], current_node.title, c.get('anchor_text', ''), c.get('paragraph_id', 0), max_length=candidate_text_chars)}"
                for i, c in enumerate(capped)
            )
            direction_note = (
                "Backward mode: choose a source page that naturally links to the current page "
                "and can precede it in a question chain."
            )
        else:
            candidate_text = "\n".join(
                f"{i+1}. {current_node.title} --[{c.get('anchor_text', '')}]→ {c['title']} "
                f"(degree: {c.get('degree', 0)}, paragraph: {c.get('paragraph_id', 0)})\n"
                f"   Definition: {self.kg.get_description(c['title'], max_length=candidate_text_chars)}\n"
                f"   Link evidence: {self.kg.get_edge_snippet(current_node.title, c['title'], c.get('anchor_text', ''), c.get('paragraph_id', 0), max_length=candidate_text_chars)}"
                for i, c in enumerate(capped)
            )
            direction_note = (
                "Forward mode: choose a linked target page that naturally follows the current page."
            )
            if selection_mode == "bridge_suffix":
                slot_note = f" The seed answer slot is: {answer_slot}." if answer_slot else ""
                direction_note += (
                    " Bridge-suffix mode: the current page is the Stage 1 forward bridge, "
                    "a proxy for an unknown or unresolvable answer slot."
                    f"{slot_note} "
                    "Prefer candidates that could be a concrete follow-up facet, property, subtype, "
                    "ingredient, origin, participant, work, event, or other useful continuation of a "
                    "hypothetical missing answer. Avoid candidates that are merely background, history, "
                    "etymology, index/list, or broad encyclopedia context about the proxy page itself."
                )

        current_context = current_node.text_snippet[:600] if current_node.text_snippet else current_node.description

        path_history = ""
        if path_so_far and len(path_so_far) > 1:
            path_history = f"Path walked so far: {' → '.join(path_so_far)}\n"

        if top_k > 1 and len(capped) > 1:
            instruction = f"Choose the top {top_k} candidates that best continue the topical thread."
            response_format = (
                f"Respond with ONLY the numbers separated by commas (e.g., '3,1,5'), "
                f"ordered by relevance (best first). Do not include any explanation."
            )
        else:
            instruction = "Choose the one candidate that best continues the topical thread."
            response_format = (
                f"Respond with ONLY the number (1-{len(capped)}) of the best candidate."
            )

        prompt = config.KILT_WALK_SELECT_PROMPT.format(
            path_history=path_history,
            current_title=current_node.title,
            current_context=current_context,
            candidates=candidate_text,
            direction_note=direction_note,
            instruction=instruction,
            response_format=response_format,
            answer_slot=answer_slot or "Not provided",
        )

        try:
            response = self.llm.call(prompt, model=config.MODEL_LOW, temperature=0.2)

            _log_debug_call("walk", prompt, response)

            import re
            numbers = re.findall(r'\b[1-9]\b', response)

            if top_k > 1 and len(capped) > 1:
                indices = []
                seen = set()
                for n in numbers:
                    idx = int(n) - 1
                    if 0 <= idx < len(capped) and idx not in seen:
                        indices.append(idx)
                        seen.add(idx)
                        if len(indices) >= top_k:
                            break
                if not indices:
                    indices = list(range(min(top_k, len(capped))))
                chosen = random.choice(indices)
                return capped[chosen]
            else:
                if numbers:
                    choice = int(numbers[0]) - 1
                    if 0 <= choice < len(capped):
                        return capped[choice]
        except APIError:
            raise
        except Exception as e:
            print(f"  LLM selection response parsing failed: {e}, falling back to first candidate")

        return candidates[0]


class KiltPathValidator:
    """Validate KILT walk paths for quality."""

    def __init__(self, kg: KiltGraph):
        self.kg = kg

    def validate_path(self, path: KiltWalkPath) -> tuple:
        """Validate a KILT walk path.

        Returns (is_valid, reason).
        """
        if len(path.nodes) < 2:
            return False, "Path too short (less than 2 nodes)"

        # Check for duplicate nodes
        titles = [n.title for n in path.nodes]
        if len(titles) != len(set(t.lower() for t in titles)):
            return False, "Duplicate nodes in path"

        def has_forward_link(source_title: str, target_title: str) -> bool:
            anchors = self.kg.get_anchors(source_title)
            target_titles = {a["target_title"] for a in anchors}
            if target_title in target_titles:
                return True
            target_titles_lower = {t.lower() for t in target_titles}
            return target_title.lower() in target_titles_lower

        # Check that each stored step is linked in the expected graph direction.
        for i in range(len(path.nodes) - 1):
            # Middle paths have a seam between prefix and suffix chains where
            # there is no direct Wikipedia link. Skip that edge in validation.
            # Standard middle: seam at nodes[prefix_hops] → nodes[prefix_hops+1] (Ak1→B1)
            # Bridge middle: seam at nodes[prefix_hops] → nodes[prefix_hops+1] (Ak1→bridge_page)
            if path.refusal_position == "middle" and i == path.prefix_hops:
                continue

            current = path.nodes[i]
            next_node = path.nodes[i + 1]

            if path.refusal_position == "terminal":
                link_ok = has_forward_link(next_node.title, current.title)
                edge_desc = f"{next_node.title} → {current.title}"
            elif path.refusal_position == "middle" and i < path.prefix_hops:
                link_ok = has_forward_link(next_node.title, current.title)
                edge_desc = f"{next_node.title} → {current.title}"
            else:
                link_ok = has_forward_link(current.title, next_node.title)
                edge_desc = f"{current.title} → {next_node.title}"

            if not link_ok:
                return False, f"Broken link: {edge_desc}"

        return True, "OK"

    def validate_no_loop(self, path: KiltWalkPath) -> tuple:
        """Check that the path doesn't form loops when reversed (terminal refusal)."""
        titles = [n.title.lower() for n in path.nodes]
        if len(titles) != len(set(titles)):
            dupes = [t for t in titles if titles.count(t) > 1]
            return False, f"Loop detected: {set(dupes)}"
        return True, "OK"
