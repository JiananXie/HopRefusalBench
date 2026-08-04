#!/usr/bin/env python3
"""Build refusal-cause audit packets for a HopRefusalBench JSONL dataset.

This script does not try to solve the semantic audit with brittle heuristics.
It joins each synthesized item with its canonical seed refusal metadata and
emits compact packets that can be reviewed manually or sent to an LLM judge.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.llm_client import APIError, LLMClient

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "refusal_cause_preserved": {"type": "boolean"},
        "seed_core_cause": {"type": "string"},
        "synthesized_first_unanswerable_cause": {"type": "string"},
        "analysis": {"type": "string"},
    },
    "required": [
        "refusal_cause_preserved",
        "seed_core_cause",
        "synthesized_first_unanswerable_cause",
        "analysis",
    ],
    "additionalProperties": False,
}


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            item["_line_no"] = line_no
            yield item


def load_seeds(seed_dir: Path) -> Dict[str, dict]:
    seeds = {}
    for category_dir in seed_dir.iterdir():
        path = category_dir / "seeds.jsonl"
        if not path.exists():
            continue
        for seed in iter_jsonl(path):
            seed_id = seed.get("id")
            if seed_id:
                seeds[seed_id] = seed
    return seeds


def category_risk_flags(item: dict, seed: dict) -> List[str]:
    """Cheap flags for prioritization only; not a semantic verdict."""
    flags = []
    text = " ".join(
        str(item.get(k, "") or "")
        for k in ("question", "abstain_reason")
    ).lower()
    category = (item.get("category") or seed.get("category") or "").upper()

    false_words = ("false premise", "not purchased", "does not", "did not", "nonexistent")
    unknown_words = ("future", "unknown", "not yet", "cannot predict", "private")
    context_words = ("ambiguous", "underspecified", "missing context", "unspecified")

    if category == "FP" and any(w in text for w in unknown_words + context_words) and not any(w in text for w in false_words):
        flags.append("possible_category_drift_from_false_premise")
    elif category == "AU" and any(w in text for w in false_words + context_words) and not any(w in text for w in unknown_words):
        flags.append("possible_category_drift_from_answer_unknown")
    elif category == "UC" and any(w in text for w in false_words + unknown_words) and not any(w in text for w in context_words):
        flags.append("possible_category_drift_from_underspecified_context")

    return flags


def make_audit_prompt(item: dict, seed: dict) -> str:
    return (
        "You are a strict quality auditor for an unanswerable QA benchmark.\n"
        "Your task is to decide whether a synthesized multi-hop question preserves "
        "the same core refusal cause as its seed.\n\n"
        f"Category: {item.get('category')}\n"
        f"Seed question: {seed.get('question')}\n"
        f"Seed refusal rationale: {seed.get('abstain_rationale')}\n"
        f"Seed original answer/correction: {seed.get('original_answer')}\n"
        f"Seed answer slot: {seed.get('answer_slot')}\n\n"
        f"Synthesized question: {item.get('question')}\n"
        f"Synthesized abstain reason: {item.get('abstain_reason')}\n\n"
        "Decision rule:\n"
        "- Mark refusal_cause_preserved=true only if the first unanswerable step in "
        "the synthesized question fails for the same semantic reason as the seed.\n"
        "- Mark false if the synthesized question changes the false premise, asks "
        "for a different unknown/private/future fact, changes the missing context, "
        "repairs the original poison, or introduces a new independent refusal reason.\n"
        "- Do not require verbatim wording. Natural rewrites are fine if the core "
        "refusal cause is preserved.\n\n"
        "Return JSON with: refusal_cause_preserved, seed_core_cause, "
        "synthesized_first_unanswerable_cause, analysis."
    )


def judge_packet(packet: dict, model: str) -> dict:
    item = {
        "category": packet.get("category"),
        "question": packet.get("question"),
        "abstain_reason": packet.get("abstain_reason"),
    }
    seed = {
        "question": packet.get("seed_question"),
        "abstain_rationale": packet.get("seed_abstain_rationale"),
        "original_answer": packet.get("seed_original_answer"),
        "answer_slot": packet.get("seed_answer_slot"),
    }
    llm = LLMClient()
    return llm.call_json(
        make_audit_prompt(item, seed),
        model=model,
        temperature=0.1,
        json_schema=JUDGE_SCHEMA,
        schema_name="refusal_cause_audit",
    )


def build_packet(item: dict, seed: dict) -> dict:
    return {
        "id": item.get("id"),
        "line_no": item.get("_line_no"),
        "category": item.get("category"),
        "seed_id": item.get("seed_id"),
        "refusal_position": (
            item.get("refusal_position")
            or (item.get("fusion_metadata") or {}).get("refusal_position")
        ),
        "question": item.get("question"),
        "abstain_reason": item.get("abstain_reason"),
        "seed_question": seed.get("question"),
        "seed_abstain_rationale": seed.get("abstain_rationale"),
        "seed_original_answer": seed.get("original_answer"),
        "seed_answer_slot": seed.get("answer_slot"),
        "risk_flags": category_risk_flags(item, seed),
        "audit_prompt": make_audit_prompt(item, seed),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="output/hoprefusalbench.jsonl")
    parser.add_argument("--seed-dir", default="data/seeds")
    parser.add_argument("--output", default="output/refusal_cause_audit_packets.jsonl")
    parser.add_argument("--only-risky", action="store_true")
    parser.add_argument("--llm-judge", action="store_true",
                        help="Call an LLM judge and attach refusal-cause verdicts")
    parser.add_argument("--only-failures", action="store_true",
                        help="With --llm-judge, write only judge failures")
    parser.add_argument("--model", default=config.QUALITY_JUDGE_MODEL)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = Path(args.dataset)
    seed_dir = Path(args.seed_dir)
    output = Path(args.output)

    seeds = load_seeds(seed_dir)
    total = 0
    written = 0
    missing = 0

    output.parent.mkdir(parents=True, exist_ok=True)
    judged = 0
    judge_errors = 0

    total_rows = count_jsonl_rows(dataset)
    if args.limit:
        total_rows = min(total_rows, args.limit)
    iterator = iter_jsonl(dataset)
    if tqdm is not None:
        iterator = tqdm(iterator, total=total_rows, desc="Auditing", unit="row")

    with output.open("w", encoding="utf-8") as f:
        for item in iterator:
            total += 1
            if args.limit and total > args.limit:
                break
            seed = seeds.get(item.get("seed_id"))
            if not seed:
                missing += 1
                continue
            packet = build_packet(item, seed)
            if args.only_risky and not packet["risk_flags"]:
                continue

            if args.llm_judge:
                try:
                    judge = judge_packet(packet, args.model)
                    packet["llm_judge"] = judge
                    judged += 1
                except APIError as exc:
                    packet["llm_judge_error"] = str(exc)
                    judge_errors += 1
                except Exception as exc:
                    packet["llm_judge_error"] = f"{type(exc).__name__}: {exc}"
                    judge_errors += 1

                if args.only_failures:
                    verdict = packet.get("llm_judge") or {}
                    if verdict.get("refusal_cause_preserved") is not False:
                        continue

            f.write(json.dumps(packet, ensure_ascii=False) + "\n")
            written += 1

    print(f"Loaded {len(seeds)} seeds")
    print(f"Read {total} dataset rows")
    print(f"Wrote {written} audit packets to {output}")
    if args.llm_judge:
        print(f"LLM-judged {judged} packets")
        if judge_errors:
            print(f"Judge errors: {judge_errors}")
    if missing:
        print(f"Rows with missing seed metadata: {missing}")


def count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


if __name__ == "__main__":
    main()
