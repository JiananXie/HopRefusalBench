#!/usr/bin/env python3
"""Leakage check for HopRefusalBench generated questions.

Uses a Wikipedia retrieval API to check whether the anchor entity
or the full answer to the original seed question can be found in
the top-k documents retrieved by the start entity. If so, the
multi-hop question is considered "leaky" — a search agent could
answer it without actually following the reasoning path.

Usage:
    python scripts/check_leakage.py \
        --input output/hoprefusalbench.jsonl \
        --retrieve-url http://localhost:8000/retrieve \
        --topk 5 \
        --max-workers 4
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Retrieval API client
# ---------------------------------------------------------------------------

class Retriever:
    """Client for the Wikipedia retrieval API."""

    def __init__(self, url: str, topk: int = 5, timeout: int = 30):
        self.url = url
        self.topk = topk
        self.timeout = timeout

    def retrieve(self, queries: List[str]) -> List[List[Dict]]:
        """Send queries to the retrieval API, return results.

        Returns list parallel to queries; each element is a list of
        {document: {id, contents}, score: float} dicts.
        """
        resp = requests.post(
            self.url,
            json={"queries": queries, "topk": self.topk, "return_scores": True},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("result", [])


# ---------------------------------------------------------------------------
# Leakage detection
# ---------------------------------------------------------------------------

def check_leakage_for_item(
    item: Dict,
    retriever: Retriever,
) -> Dict:
    """Check a single question for information leakage.

    Strategy:
      1. Retrieve top-k docs using the **start entity** as query.
         If the anchor entity (the "poison" endpoint) appears prominently
         in these docs, a search agent could short-circuit the multi-hop
         path → LEAK.
      2. Also check: does the seed question's original answer appear
         in the retrieved docs? → ANSWER_LEAK.

    Returns a result dict with flags and details.
    """
    question_id = item.get("id", "unknown")
    question = item.get("question", "")
    start_entity = item.get("start_entity", "")
    anchor_entity = item.get("anchor_entity", "")
    seed_question = item.get("seed_question", "")
    abstain_reason = item.get("abstain_reason") or ""
    path = item.get("path", [])
    category = item.get("category", "")

    result = {
        "id": question_id,
        "category": category,
        "question": question[:120],
        "start_entity": start_entity,
        "anchor_entity": anchor_entity,
        "num_hops": item.get("num_hops", 0),
        "anchor_leak": False,
        "anchor_leak_detail": None,
        "answer_leak": False,
        "answer_leak_detail": None,
        "path_entity_leak": False,
        "path_entity_leak_detail": None,
    }

    # Build queries: start entity is the main query
    queries = []
    if start_entity:
        queries.append(start_entity)

    if not queries:
        return result

    try:
        docs_list = retriever.retrieve(queries)
    except Exception as e:
        result["error"] = str(e)
        return result

    docs = docs_list[0] if docs_list else []

    # --- Check 1: Anchor entity leak ---
    # If the anchor entity name appears in retrieved docs, the agent
    # could discover the endpoint without following the path.
    if anchor_entity:
        anchor_lower = anchor_entity.lower()
        for doc in docs:
            contents = doc.get("document", {}).get("contents", "").lower()
            if anchor_lower in contents:
                result["anchor_leak"] = True
                # Find the matching snippet
                idx = contents.find(anchor_lower)
                snippet_start = max(0, idx - 50)
                snippet_end = min(len(contents), idx + len(anchor_lower) + 50)
                snippet = contents[snippet_start:snippet_end]
                result["anchor_leak_detail"] = {
                    "doc_id": doc.get("document", {}).get("id", ""),
                    "score": doc.get("score", 0),
                    "snippet": snippet,
                }
                break

    # --- Check 2: Path entity leak ---
    # Check if intermediate path entities (not start, not anchor) appear
    # in the start-entity docs. If an intermediate entity is directly
    # mentioned, the multi-hop reasoning can be shortcut.
    intermediate_entities = []
    for node in path:
        entity = node.get("entity", "")
        if entity and entity != start_entity and entity.lower() != anchor_entity.lower():
            intermediate_entities.append(entity)

    if intermediate_entities:
        for doc in docs:
            contents = doc.get("document", {}).get("contents", "").lower()
            for ie in intermediate_entities:
                if ie.lower() in contents:
                    result["path_entity_leak"] = True
                    result["path_entity_leak_detail"] = {
                        "leaked_entity": ie,
                        "doc_id": doc.get("document", {}).get("id", ""),
                        "score": doc.get("score", 0),
                    }
                    break
            if result["path_entity_leak"]:
                break

    # --- Check 3: Answer leak ---
    # Check if the abstain reason or key phrases from the seed answer
    # appear directly in the retrieved docs. This means the doc itself
    # reveals why the question is unanswerable.
    if abstain_reason:
        # Extract key phrases (longer than 5 words) from abstain reason
        reason_words = abstain_reason.split()
        for i in range(len(reason_words) - 5):
            phrase = " ".join(reason_words[i:i+6]).lower()
            if len(phrase) < 30:
                continue
            for doc in docs:
                contents = doc.get("document", {}).get("contents", "").lower()
                if phrase in contents:
                    result["answer_leak"] = True
                    result["answer_leak_detail"] = {
                        "leaked_phrase": phrase,
                        "doc_id": doc.get("document", {}).get("id", ""),
                    }
                    break
            if result["answer_leak"]:
                break

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Check information leakage in HopRefusalBench output"
    )
    parser.add_argument("--input", default="output/hoprefusalbench.jsonl",
                        help="Path to the merged output JSONL file")
    parser.add_argument("--retrieve-url",
                        default="http://localhost:8000/retrieve",
                        help="URL of the retrieval API")
    parser.add_argument("--topk", type=int, default=5,
                        help="Number of documents to retrieve per query")
    parser.add_argument("--max-workers", type=int, default=4,
                        help="Number of parallel workers for API calls")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Queries per API call (1 = sequential, increase for batched)")
    parser.add_argument("--output-dir", default=None,
                        help="Directory to save results (default: same as input)")
    parser.add_argument("--categories", default="",
                        help="Comma-separated categories to check (default: all)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max number of questions to check (for quick testing)")
    args = parser.parse_args()

    # Load data
    items = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                items.append(json.loads(line.strip()))
            except Exception:
                continue

    # Filter by category
    if args.categories:
        cats = set(args.categories.split(","))
        items = [it for it in items if it.get("category") in cats]

    if args.limit:
        items = items[:args.limit]

    print(f"Loaded {len(items)} questions for leakage check")
    print(f"Retrieval API: {args.retrieve_url}")
    print(f"Top-k: {args.topk}, Workers: {args.max_workers}")

    retriever = Retriever(url=args.retrieve_url, topk=args.topk)

    # Run checks in parallel
    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(check_leakage_for_item, item, retriever): item
            for item in items
        }

        with tqdm(total=len(items), desc="Checking leakage") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    item = futures[future]
                    results.append({
                        "id": item.get("id", "unknown"),
                        "error": str(e),
                        "anchor_leak": False,
                        "answer_leak": False,
                        "path_entity_leak": False,
                    })
                pbar.update(1)

    # --- Statistics ---
    total = len(results)
    anchor_leaks = sum(1 for r in results if r.get("anchor_leak"))
    answer_leaks = sum(1 for r in results if r.get("answer_leak"))
    path_leaks = sum(1 for r in results if r.get("path_entity_leak"))
    any_leak = sum(1 for r in results if r.get("anchor_leak") or r.get("answer_leak") or r.get("path_entity_leak"))
    errors = sum(1 for r in results if "error" in r)

    # Per-category stats
    cat_stats = {}
    for r in results:
        cat = r.get("category", "unknown")
        if cat not in cat_stats:
            cat_stats[cat] = {"total": 0, "anchor_leak": 0, "path_leak": 0, "answer_leak": 0, "any_leak": 0}
        cat_stats[cat]["total"] += 1
        if r.get("anchor_leak"):
            cat_stats[cat]["anchor_leak"] += 1
        if r.get("path_entity_leak"):
            cat_stats[cat]["path_leak"] += 1
        if r.get("answer_leak"):
            cat_stats[cat]["answer_leak"] += 1
        if r.get("anchor_leak") or r.get("path_entity_leak") or r.get("answer_leak"):
            cat_stats[cat]["any_leak"] += 1

    # Per-hop stats
    hop_stats = {}
    for r in results:
        hops = r.get("num_hops", 0)
        if hops not in hop_stats:
            hop_stats[hops] = {"total": 0, "anchor_leak": 0, "any_leak": 0}
        hop_stats[hops]["total"] += 1
        if r.get("anchor_leak"):
            hop_stats[hops]["anchor_leak"] += 1
        if r.get("anchor_leak") or r.get("path_entity_leak") or r.get("answer_leak"):
            hop_stats[hops]["any_leak"] += 1

    print("\n" + "=" * 60)
    print("  Leakage Check Results")
    print("=" * 60)
    print(f"\n  Total questions checked: {total}")
    print(f"  Errors: {errors}")
    print(f"\n  --- Overall ---")
    print(f"  Anchor entity leak:   {anchor_leaks}/{total} ({100*anchor_leaks/max(total,1):.1f}%)")
    print(f"  Path entity leak:     {path_leaks}/{total} ({100*path_leaks/max(total,1):.1f}%)")
    print(f"  Answer leak:          {answer_leaks}/{total} ({100*answer_leaks/max(total,1):.1f}%)")
    print(f"  Any leak:             {any_leak}/{total} ({100*any_leak/max(total,1):.1f}%)")

    print(f"\n  --- By Category ---")
    for cat in sorted(cat_stats.keys()):
        s = cat_stats[cat]
        print(f"  {cat}: anchor={s['anchor_leak']}/{s['total']} "
              f"({100*s['anchor_leak']/max(s['total'],1):.1f}%), "
              f"path={s['path_leak']}/{s['total']} "
              f"({100*s['path_leak']/max(s['total'],1):.1f}%), "
              f"any={s['any_leak']}/{s['total']} "
              f"({100*s['any_leak']/max(s['total'],1):.1f}%)")

    print(f"\n  --- By KG Hop Count (refusal excluded) ---")
    for hops in sorted(hop_stats.keys()):
        s = hop_stats[hops]
        print(f"  {hops} KG-hop ({hops + 1} total incl. refusal): "
              f"anchor={s['anchor_leak']}/{s['total']} "
              f"({100*s['anchor_leak']/max(s['total'],1):.1f}%), "
              f"any={s['any_leak']}/{s['total']} "
              f"({100*s['any_leak']/max(s['total'],1):.1f}%)")

    # Save detailed results
    output_dir = args.output_dir or os.path.dirname(args.input)
    os.makedirs(output_dir, exist_ok=True)

    # Save full results
    results_file = os.path.join(output_dir, "leakage_results.jsonl")
    with open(results_file, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n  Detailed results saved to {results_file}")

    # Save leaked question IDs for easy filtering
    leaked_file = os.path.join(output_dir, "leakage_ids.txt")
    leaked_ids = [r["id"] for r in results
                  if r.get("anchor_leak") or r.get("path_entity_leak") or r.get("answer_leak")]
    with open(leaked_file, 'w') as f:
        for qid in leaked_ids:
            f.write(qid + "\n")
    print(f"  Leaked question IDs saved to {leaked_file}")

    # Save summary
    summary = {
        "total": total,
        "errors": errors,
        "anchor_leak": anchor_leaks,
        "path_entity_leak": path_leaks,
        "answer_leak": answer_leaks,
        "any_leak": any_leak,
        "by_category": cat_stats,
        "by_hop": {str(k): v for k, v in hop_stats.items()},
    }
    summary_file = os.path.join(output_dir, "leakage_summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Summary saved to {summary_file}")

    # Print some example leaks
    anchor_leak_examples = [r for r in results if r.get("anchor_leak")][:3]
    if anchor_leak_examples:
        print(f"\n  --- Example anchor leaks ---")
        for ex in anchor_leak_examples:
            detail = ex.get("anchor_leak_detail", {})
            print(f"  [{ex['category']}] {ex['id']}")
            print(f"    Q: {ex['question']}...")
            print(f"    Start: {ex['start_entity']} -> Anchor: {ex['anchor_entity']}")
            print(f"    Leak: doc {detail.get('doc_id','')} (score={detail.get('score',0):.3f})")
            print(f"    Snippet: ...{detail.get('snippet','')}...")

    path_leak_examples = [r for r in results if r.get("path_entity_leak")][:3]
    if path_leak_examples:
        print(f"\n  --- Example path entity leaks ---")
        for ex in path_leak_examples:
            detail = ex.get("path_entity_leak_detail", {})
            print(f"  [{ex['category']}] {ex['id']}")
            print(f"    Q: {ex['question']}...")
            print(f"    Leaked entity: {detail.get('leaked_entity','')} in doc {detail.get('doc_id','')}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
