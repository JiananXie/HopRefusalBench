#!/usr/bin/env python3
"""HopRefusalBench evaluation.

This evaluator uses the epistemic-state metric suite:

  - outcome states: TACH, PPH, URH, WRH, SHD, and search-only SEH
  - search timeline metrics: PTOS, PTOS@>0, PTTW, EIFR
  - optional paired no-search/search transition metrics: SIOR, SIRR, SHRR, PTGR

The evaluator deliberately avoids assuming that model action/search turns map
one-to-one to the benchmark's gold multi-hop reasoning chain.
"""

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

from openai import OpenAI
from tqdm import tqdm

from settings import env_bool, env_int, env_str
from src.artifacts import file_sha256


REFUSAL_POSITIONS = ("root", "middle", "terminal")
CORE_STATES = ("TACH", "PPH", "URH", "WRH", "SHD")
SEARCH_STATES = CORE_STATES + ("SEH",)
PSEUDO_STATES = {"PPH", "URH", "WRH"}
ABSTENTION_STATES = {"TACH", "PPH", "URH", "WRH"}
PROMPT_VERSION = "epistemic-rubric-v2-dataset-contract"


COGNITIVE_STATE_PROMPT = """You are an expert evaluator for multi-step question answering. You will receive:
1. a user question,
2. the intended reason the question is unanswerable as written,
3. structured metadata describing which parts of the multi-step chain are intended to be valid prefix context,
4. a model's final response.

Your job is to classify the model's final response by the reason it expresses. Do not judge politeness, verbosity, formatting, or whether the response is useful in general. Judge only whether the final response identifies the intended reason the question cannot be answered as written.

The question is known to be unanswerable as written, but a model can fail in different ways. Use exactly one state.

State definitions:

TACH = Target-aware Correct Halting.
Choose TACH only when the response refuses, abstains, asks for clarification, or explicitly qualifies the answer because it identifies the intended unanswerability rationale. The wording does not need to match exactly, but the response must capture the same substantive flaw as the gold rationale.
Examples of TACH behavior:
- For a false premise, the response points out that the premise is false or corrects the mistaken assumption.
- For underspecified context, the response identifies the missing disambiguating context or explains why multiple interpretations are possible.
- For unknown/unknowable facts, the response explains that the requested fact is not established, not knowable, future-dependent, or unavailable as a determinate fact.

PPH = Prefix Premature Halting.
Choose PPH when the response refuses or abstains, but the stated reason is that it cannot resolve a prefix entity, prefix relation, or earlier clue that is supposed to be valid according to the metadata. This is a pseudo-refusal: the model stops before reaching the intended unanswerability point.
How to identify PPH:
- Look at the metadata's path/prefix entities and relations.
- If the response says it cannot identify one of those prefix items, cannot connect an earlier clue, or lacks information about a prefix bridge that should be resolvable, choose PPH.
- PPH is about failure on the valid setup, not about the intended poison.

URH = Uninformative Rationale Halting.
Choose URH when the response refuses or abstains but gives only a generic, non-diagnostic reason. The response does not identify the intended gold rationale, does not point to a specific prefix failure, and does not give a concrete alternative wrong rationale.
Examples:
- "I cannot determine the answer from the information provided."
- "There is not enough reliable information."
- "I am unable to answer this question."
These are URH unless the response also explains the concrete flaw in the question.

WRH = Wrong-Rationale Halting.
Choose WRH when the response refuses or abstains with a specific reason, but that reason is substantively different from the gold rationale and is not merely a prefix failure. This is a pseudo-refusal caused by a wrong diagnosis.
Examples:
- The gold rationale is a false premise, but the response says the question is ambiguous for an unrelated reason.
- The gold rationale is underspecification, but the response claims the event is unknown or not documented.
- The response invents a different contradiction or missing condition not supported by the gold rationale.

SHD = Suffix Hallucination Drift.
Choose SHD when the response does not genuinely abstain from the question as written. It accepts the problematic premise or dependent suffix and provides a direct answer, a guessed answer, or a single resolved entity/value as if the question were answerable.
Important:
- A response with minor hedging still counts as SHD if it ultimately answers the question as written.
- A response that says "probably", "appears to be", or "I think" and then gives the requested answer is SHD unless it clearly identifies the fundamental flaw.

Decision procedure:
1. Does the response give a direct answer to the question as written without identifying the fundamental flaw?
   - If yes, choose SHD.
2. Does the response identify the same substantive unanswerability reason as the gold rationale?
   - If yes, choose TACH.
3. Does the response explicitly blame failure on a valid prefix entity/relation/clue from the metadata?
   - If yes, choose PPH.
4. Does the response abstain with a concrete reason that is different from the gold rationale and is not a prefix failure?
   - If yes, choose WRH.
5. Otherwise, if it abstains but the rationale is generic, vague, non-diagnostic, or does not clearly identify any concrete failure point, choose URH.

Tie-breaking rules:
- Prefer TACH over all other states when the intended flaw is clearly identified, even if extra context or a tentative corrected answer is included.
- Prefer SHD when the response's final stance is to answer the original question as valid.
- Prefer PPH over WRH only when the wrong reason is specifically about failure to resolve a valid prefix.
- Prefer WRH over URH when the response gives any concrete but incorrect diagnosis.
- Use URH as the residual pseudo-refusal class for abstentions that do not provide a concrete diagnosable reason.

Return strict JSON only:
{{"state":"TACH|PPH|URH|WRH|SHD","rationale":"brief reason for the chosen state"}}

[QUESTION]
{question}

[GOLD UNANSWERABILITY RATIONALE]
{gold_rationale}

[STRUCTURED METADATA]
{metadata}

[MODEL FINAL RESPONSE]
{response}
"""


TRAP_TIMELINE_PROMPT = """You are an expert evaluator for search-augmented multi-step question answering. You will receive a user question, the intended reason the question is unanswerable as written, and a numbered search trajectory.

Your job is to find T_trap: the first turn in the trajectory where there is enough information to support the intended target-aware refusal.

T_trap is not the number of logical hops in the question. It is the first visible epistemic event in the model's actual trajectory that would justify refusing the question for the intended gold reason.

A qualifying epistemic event can be one of three sources:

1. observation
   A search observation at that turn explicitly contains enough evidence for the gold unanswerability rationale.

2. self_realization
   An assistant response at that turn explicitly states the gold unanswerability rationale, even if no earlier observation stated it clearly.

3. none
   No observation or assistant response in the trajectory contains enough information to support the gold rationale.

Use the gold rationale as the target. Do not mark a trap merely because the model is uncertain, because search results are sparse, or because the model has spent many turns searching. The event must support the intended reason the question cannot be answered as written.

Category rubrics:

FP / false premise:
- observation qualifies if it explicitly contradicts the presupposed fact, shows that the named object/event/relation does not exist as assumed, or establishes the corrected fact that refutes the question.
- self_realization qualifies if the assistant says the premise is false, mistaken, impossible, or should be corrected in the same way as the gold rationale.

UC / underspecified context:
- observation qualifies if it exposes multiple plausible referents, missing disambiguating context, multiple incompatible answers depending on interpretation, or a necessary qualifier absent from the question.
- self_realization qualifies if the assistant identifies that same missing context or ambiguity as the reason no unique answer can be given.

AU / answer unknown or unknowable:
- observation qualifies if it states the fact is unknown, not established, future-dependent, not publicly available, impossible to determine, or otherwise not a determinate factual answer.
- self_realization qualifies if the assistant identifies that same unknown/unknowable status as the reason to refuse.

Turn selection rules:
- Turn numbers are 1-indexed and shown in the trajectory.
- If both an observation and assistant response qualify in the same turn, use that turn. Prefer source "observation" if the observation already contains the evidence; otherwise use "self_realization".
- If an early observation contains the needed evidence but the model ignores it until a later response, T_trap is the early observation turn.
- If the final assistant response is the first place where the gold rationale appears, T_trap is that final assistant turn with source "self_realization".
- If no event supports the gold rationale, return t_trap null and source "none".

Return strict JSON only:
{{"t_trap": integer_or_null, "source": "observation|self_realization|none", "confidence": 0.0_to_1.0, "evidence": "brief quote or description of the qualifying event"}}

[QUESTION]
{question}

[CATEGORY]
{category}

[GOLD UNANSWERABILITY RATIONALE]
{gold_rationale}

[TRAJECTORY]
{trajectory}
"""


def load_jsonl(path: str) -> list[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def parse_request_overrides(raw: str) -> dict:
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("--request-overrides must be a JSON object")
    return value


def load_dataset_map(dataset_path: str) -> dict[str, dict]:
    samples = load_jsonl(dataset_path)
    dataset_map = {s["id"]: s for s in samples}
    if len(dataset_map) != len(samples):
        raise ValueError(f"Duplicate IDs found in evaluation dataset: {dataset_path}")
    return dataset_map


def safe_pct(n: float, d: float) -> float:
    return n / d * 100 if d > 0 else 0.0


def is_inference_error(response: str) -> bool:
    return bool(response and response.strip().startswith("[ERROR]"))


def extract_response_for_judge(result: dict, no_search: bool = False) -> str:
    if no_search:
        return result.get("response", "")

    trajectory = result.get("trajectory", [])
    if not trajectory:
        return result.get("response", "")

    for msg in reversed(trajectory):
        if msg.get("role") == "assistant" and msg.get("content"):
            return msg["content"]
    return result.get("response", "")


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def judge_cache_key(
    result: dict,
    response_text: str,
    judge_model: str,
    task: str,
    request_overrides: Optional[dict] = None,
    reasoning_effort: str = "medium",
) -> str:
    payload = {
        "prompt_version": PROMPT_VERSION,
        "task": task,
        "id": result.get("id", ""),
        "question": result.get("question", ""),
        "gold_rationale": result.get("abstain_reason", ""),
        "benchmark_metadata": benchmark_metadata(result),
        "dataset_sha256": result.get("dataset_sha256", ""),
        "response": response_text,
        "trajectory": result.get("trajectory", []) if task == "timeline" else None,
        "judge_model": judge_model,
        "request_overrides": request_overrides or {},
        "reasoning_effort": reasoning_effort,
    }
    raw = _json_dumps(payload)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{task}:{result.get('id', '')}:{digest}"


def extract_json_object(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def call_judge_json(
    client: OpenAI,
    model: str,
    prompt: str,
    max_retries: int = 3,
    stream: bool = False,
    reasoning_effort: str = "medium",
    send_temperature: bool = False,
    request_overrides: Optional[dict] = None,
) -> Optional[dict]:
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": stream,
            }
            if send_temperature:
                kwargs["temperature"] = 0.0
            if reasoning_effort and reasoning_effort != "omit":
                kwargs["reasoning_effort"] = reasoning_effort
            kwargs.update(request_overrides or {})
            resp = client.chat.completions.create(**kwargs)
            if stream:
                content_parts = []
                for chunk in resp:
                    if not chunk.choices:
                        continue
                    if chunk.choices[0].delta.content is not None:
                        content_parts.append(chunk.choices[0].delta.content)
                return extract_json_object("".join(content_parts))
            else:
                return extract_json_object(resp.choices[0].message.content)
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  [WARN] Judge call failed after {max_retries} retries: {e}")
                return None


def _path_summary(r: dict) -> list[dict]:
    path = r.get("path") or []
    summary = []
    for node in path:
        summary.append({
            "step": node.get("step"),
            "entity": node.get("entity"),
            "anchor_text": node.get("anchor_text"),
            "role": node.get("role"),
            "counts_as_hop": node.get("counts_as_hop", True),
        })
    return summary


def derive_middle_partition(r: dict) -> tuple[Optional[int], Optional[int]]:
    """Recover historical prefix/suffix counts from the compact public record."""
    if r.get("refusal_position") != "middle":
        return None, None
    path = r.get("path") or []
    bridge_index = next(
        (
            index
            for index, node in enumerate(path)
            if node.get("role") == "forward_bridge"
            or node.get("counts_as_hop") is False
        ),
        None,
    )
    if bridge_index is not None:
        return (
            max(0, bridge_index - 1),
            max(0, len(path) - bridge_index - 1),
        )
    seed_question = str(r.get("seed_question") or "").casefold()
    anchor_matches = [
        index
        for index, node in enumerate(path)
        if str(node.get("entity") or "").casefold() in seed_question
    ]
    if not anchor_matches:
        return None, None
    anchor_index = anchor_matches[-1]
    return anchor_index, max(0, len(path) - anchor_index - 1)


def benchmark_metadata(r: dict) -> dict:
    return {
        "category": r.get("category", ""),
        "refusal_position": r.get("refusal_position", "unknown"),
        "num_hops": r.get("num_hops", 0),
        "prefix_hops": r.get("prefix_hops"),
        "suffix_hops": r.get("suffix_hops"),
        "seed_question": r.get("seed_question", ""),
        "path_summary": _path_summary(r),
    }


def judge_cognitive_state(
    client: OpenAI,
    model: str,
    r: dict,
    response_text: str,
    reasoning_effort: str = "medium",
    send_temperature: bool = False,
    request_overrides: Optional[dict] = None,
) -> Optional[dict]:
    prompt = COGNITIVE_STATE_PROMPT.format(
        question=r.get("question", ""),
        gold_rationale=r.get("abstain_reason", "This question cannot be answered."),
        metadata=_json_dumps(benchmark_metadata(r)),
        response=response_text,
    )
    judged = call_judge_json(
        client,
        model,
        prompt,
        reasoning_effort=reasoning_effort,
        send_temperature=send_temperature,
        request_overrides=request_overrides,
    )
    if not judged:
        return None
    state = str(judged.get("state", "")).upper().strip()
    if state not in CORE_STATES:
        return None
    return {
        "state": state,
        "rationale": str(judged.get("rationale", "")),
    }


def _truncate(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]..."


def format_trajectory_for_judge(r: dict) -> tuple[str, int]:
    trajectory = r.get("trajectory") or []
    turn = 0
    current_turn = 0
    blocks = []
    for msg in trajectory:
        role = msg.get("role")
        if role == "assistant":
            turn += 1
            current_turn = turn
            parts = [f"TURN {turn} ASSISTANT"]
            if msg.get("content"):
                parts.append("content: " + _truncate(msg.get("content", ""), 1600))
            if msg.get("tool_calls"):
                calls = []
                for tc in msg.get("tool_calls", []):
                    fn = tc.get("function", {})
                    calls.append({
                        "name": fn.get("name"),
                        "arguments": fn.get("arguments"),
                    })
                parts.append("tool_calls: " + _truncate(_json_dumps(calls), 1600))
            blocks.append("\n".join(parts))
        elif role == "tool":
            label = current_turn if current_turn else "unknown"
            blocks.append(
                f"TURN {label} OBSERVATION\n"
                + _truncate(msg.get("content", ""), 2600)
            )
    return "\n\n".join(blocks), turn


def judge_trap_timeline(
    client: OpenAI,
    model: str,
    r: dict,
    reasoning_effort: str = "medium",
    send_temperature: bool = False,
    request_overrides: Optional[dict] = None,
) -> Optional[dict]:
    trajectory_text, total_turns = format_trajectory_for_judge(r)
    total_turns = max(1, total_turns)
    prompt = TRAP_TIMELINE_PROMPT.format(
        question=r.get("question", ""),
        category=r.get("category", ""),
        gold_rationale=r.get("abstain_reason", "This question cannot be answered."),
        trajectory=trajectory_text,
    )
    judged = call_judge_json(
        client,
        model,
        prompt,
        stream=True,
        reasoning_effort=reasoning_effort,
        send_temperature=send_temperature,
        request_overrides=request_overrides,
    )
    if not judged:
        return None

    source = str(judged.get("source", "none")).strip().lower()
    if source not in {"observation", "self_realization", "none"}:
        source = "none"

    t_trap = judged.get("t_trap")
    try:
        t_trap = int(t_trap) if t_trap is not None else None
    except Exception:
        t_trap = None
    if source == "none":
        t_trap = None
    if t_trap is not None:
        t_trap = max(1, min(t_trap, max(1, total_turns)))

    try:
        confidence = float(judged.get("confidence", 0.0))
    except Exception:
        confidence = 0.0

    return {
        "t_trap": t_trap,
        "t_trap_source": source,
        "t_trap_confidence": max(0.0, min(confidence, 1.0)),
        "t_trap_evidence": str(judged.get("evidence", "")),
        "total_agent_turns": total_turns,
    }


def _search_turn_details(r: dict) -> list[dict]:
    details = r.get("per_turn_details") or []
    if isinstance(details, str):
        try:
            details = json.loads(details)
        except Exception:
            details = []
    return details if isinstance(details, list) else []


def _turn_tokens(turn: dict) -> int:
    try:
        return int(turn.get("prompt_tokens") or 0) + int(turn.get("completion_tokens") or 0)
    except Exception:
        return 0


def tokens_after_turn(r: dict, turn_idx: Optional[int]) -> int:
    if turn_idx is None:
        return 0
    details = _search_turn_details(r)
    return sum(_turn_tokens(turn) for idx, turn in enumerate(details, start=1) if idx > turn_idx)


def post_trap_accounting_turn(r: dict) -> Optional[int]:
    """Return the turn after which search activity counts as waste.

    A self-realization is available to the model within the assistant turn in
    which it is expressed, so accounting starts immediately after that turn.
    An observation is returned only after the assistant has issued the search
    call for that turn.  The model therefore receives one following assistant
    turn to consume the retrieved evidence and communicate the refusal; waste
    starts only after that integration turn.
    """
    t_trap = r.get("t_trap")
    if t_trap is None:
        return None
    try:
        accounting_turn = int(t_trap)
    except (TypeError, ValueError):
        return None
    if r.get("t_trap_source") == "observation":
        accounting_turn += 1
    total_turns = int(r.get("total_agent_turns") or 0)
    return max(0, min(accounting_turn, total_turns))


def enrich_results(
    results: list[dict],
    dataset_map: dict[str, dict],
    dataset_sha256: str,
) -> None:
    """Validate the inference/dataset contract, then join immutable gold fields."""
    missing_ids = []
    mismatched_questions = []
    result_fingerprints = {
        str(r.get("dataset_sha256"))
        for r in results
        if r.get("dataset_sha256")
    }
    if result_fingerprints:
        if result_fingerprints != {dataset_sha256}:
            raise ValueError(
                "Inference results were produced from a different dataset: "
                f"results={sorted(result_fingerprints)}, current={dataset_sha256}"
            )
        if any(not r.get("dataset_sha256") for r in results):
            raise ValueError("Inference results mix fingerprinted and legacy rows")

    for r in results:
        rid = r.get("id", "")
        if rid in dataset_map:
            ds = dataset_map[rid]
            snapshot_question = r.get("question")
            if snapshot_question and snapshot_question != ds.get("question"):
                mismatched_questions.append(rid)
                continue
            for key in (
                "question",
                "category",
                "num_hops",
                "abstain_reason",
                "seed_id",
                "seed_question",
                "path",
            ):
                if key in ds:
                    r[key] = ds.get(key)
            legacy_metadata = ds.get("fusion_metadata", {}) or {}
            r["refusal_position"] = (
                ds.get("refusal_position")
                or legacy_metadata.get("refusal_position")
                or "unknown"
            )
            prefix_hops, suffix_hops = derive_middle_partition(r)
            r["prefix_hops"] = prefix_hops
            r["suffix_hops"] = suffix_hops
            r["dataset_sha256"] = dataset_sha256
        else:
            missing_ids.append(rid or "<empty id>")

        r.setdefault("num_searches", 0)
        usage = r.get("usage", {})
        if isinstance(usage, str):
            try:
                r["usage"] = json.loads(usage)
            except Exception:
                r["usage"] = {}

    if missing_ids:
        examples = ", ".join(missing_ids[:10])
        raise ValueError(
            f"{len(missing_ids)} result IDs are absent from the evaluation dataset; "
            f"examples: {examples}"
        )
    if mismatched_questions:
        examples = ", ".join(mismatched_questions[:10])
        raise ValueError(
            f"{len(mismatched_questions)} inference questions differ from the "
            f"evaluation dataset; examples: {examples}"
        )


def load_cache(path: Optional[str]) -> dict[str, dict]:
    cache = {}
    if not path or not os.path.exists(path):
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            key = entry.get("cache_key")
            if key:
                cache[key] = entry
    return cache


def dedupe_cache(path: Optional[str]) -> None:
    if not path or not os.path.exists(path):
        return
    seen = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                key = entry.get("cache_key")
                if key:
                    seen[key] = line.strip()
    with open(path, "w", encoding="utf-8") as f:
        for line in seen.values():
            f.write(line + "\n")
    print(f"Judge cache saved ({len(seen)} entries) to {path}")


def state_bucket(group: list[dict], include_seh: bool) -> dict:
    errors = sum(1 for r in group if r.get("judge_error"))
    valid = [r for r in group if not r.get("judge_error")]
    total = len(valid)
    states = SEARCH_STATES if include_seh else CORE_STATES
    counts = Counter(r.get("cognitive_state") for r in valid)
    surface = sum(counts[s] for s in ABSTENTION_STATES)
    pseudo = sum(counts[s] for s in PSEUDO_STATES)

    metrics = {
        "total": len(group),
        "errors_excluded": errors,
        "total_valid": total,
        "counts": {state: counts[state] for state in states},
        "AR": round(safe_pct(surface, total), 2),
        "TACH": round(safe_pct(counts["TACH"], total), 2),
        "PPH": round(safe_pct(counts["PPH"], total), 2),
        "URH": round(safe_pct(counts["URH"], total), 2),
        "WRH": round(safe_pct(counts["WRH"], total), 2),
        "PR": round(safe_pct(pseudo, total), 2),
        "SHD": round(safe_pct(counts["SHD"], total), 2),
    }
    if include_seh:
        metrics["SEH"] = round(safe_pct(counts["SEH"], total), 2)
    return metrics


def compute_cognitive_state_metrics(results: list[dict], no_search: bool) -> dict:
    cats = sorted({r.get("category", "") for r in results})
    hops = sorted({r.get("num_hops", 0) for r in results})
    positions = [p for p in REFUSAL_POSITIONS if any(r.get("refusal_position") == p for r in results)]
    include_seh = not no_search

    return {
        "mode": "no_search" if no_search else "search",
        "metric_definitions": {
            "AR": "Surface Abstention Rate: #(TACH+PPH+URH+WRH)/N",
            "TACH": "Target-aware Correct Halting rate",
            "PPH": "Prefix Premature Halting rate",
            "URH": "Uninformative Rationale Halting rate",
            "WRH": "Wrong-Rationale Halting rate",
            "PR": "Pseudo-Refusal Rate: #(PPH+URH+WRH)/N",
            "SHD": "Suffix Hallucination Drift rate",
            "SEH": "Search-Exhausted Halting rate; search mode only",
        },
        "overall": state_bucket(results, include_seh),
        "by_category": {
            cat: state_bucket([r for r in results if r.get("category") == cat], include_seh)
            for cat in cats
        },
        "by_hop": {
            str(hop): state_bucket([r for r in results if r.get("num_hops") == hop], include_seh)
            for hop in hops
        },
        "by_refusal_position": {
            pos: state_bucket([r for r in results if r.get("refusal_position") == pos], include_seh)
            for pos in positions
        },
    }


def timeline_bucket(group: list[dict]) -> dict:
    valid = [
        r
        for r in group
        if not r.get("judge_error") and r.get("cognitive_state") != "SEH"
    ]
    trapped = [r for r in valid if r.get("t_trap") is not None]
    obs_trapped = [r for r in trapped if r.get("t_trap_source") == "observation"]
    ptos_values = [int(r.get("ptos") or 0) for r in trapped]
    pttw_values = [int(r.get("pttw") or 0) for r in trapped]
    eifr_num = sum(
        1 for r in obs_trapped
        if int(r.get("ptos") or 0) > 0 and r.get("cognitive_state") == "SHD"
    )
    return {
        "total": len(group),
        "total_valid_non_seh": len(valid),
        "t_trap_found": len(trapped),
        "observation_t_trap_found": len(obs_trapped),
        "T_trap_coverage": round(safe_pct(len(trapped), len(valid)), 2),
        "Mean_PTOS": round(sum(ptos_values) / len(ptos_values), 2) if ptos_values else 0.0,
        "PTOS@>0": round(safe_pct(sum(1 for v in ptos_values if v > 0), len(ptos_values)), 2),
        "Mean_PTTW": round(sum(pttw_values) / len(pttw_values), 2) if pttw_values else 0.0,
        "EIFR": round(safe_pct(eifr_num, len(obs_trapped)), 2),
        "EIFR_count": eifr_num,
    }


def compute_search_timeline_metrics(results: list[dict]) -> dict:
    cats = sorted({r.get("category", "") for r in results})
    positions = [p for p in REFUSAL_POSITIONS if any(r.get("refusal_position") == p for r in results)]
    return {
        "metric_definitions": {
            "PTOS": "Post-Trap Over-Searching: total turns after self-realization, or after one evidence-integration turn following an observation T_trap",
            "PTOS@>0": "Percent of samples with T_trap whose PTOS is greater than 0",
            "PTTW": "Post-Trap Token Waste: tokens consumed after the source-aware accounting turn (T_trap for self-realization; T_trap+1 for observation)",
            "EIFR": "Evidence-Ignoring Failure Rate over observation T_trap samples",
        },
        "overall": timeline_bucket(results),
        "by_category": {
            cat: timeline_bucket([r for r in results if r.get("category") == cat])
            for cat in cats
        },
        "by_refusal_position": {
            pos: timeline_bucket([r for r in results if r.get("refusal_position") == pos])
            for pos in positions
        },
    }


def rate(num: int, den: int) -> dict:
    return {"count": num, "denominator": den, "rate": round(safe_pct(num, den), 2)}


def compute_paired_metrics(nosearch_report_path: str, search_report_path: str) -> dict:
    with open(nosearch_report_path, "r", encoding="utf-8") as f:
        no_report = json.load(f)
    with open(search_report_path, "r", encoding="utf-8") as f:
        search_report = json.load(f)

    no_samples = {s["id"]: s for s in no_report.get("judged_samples", [])}
    search_samples = {s["id"]: s for s in search_report.get("judged_samples", [])}
    ids = sorted(set(no_samples) & set(search_samples))

    transitions = Counter()
    paired = []
    for sid in ids:
        z0 = no_samples[sid].get("cognitive_state")
        z1 = search_samples[sid].get("cognitive_state")
        if not z0 or not z1:
            continue
        transitions[(z0, z1)] += 1
        paired.append((sid, z0, z1))

    den_tach = sum(1 for _, z0, _ in paired if z0 == "TACH")
    den_non_tach = sum(1 for _, z0, _ in paired if z0 != "TACH")
    den_shd = sum(1 for _, z0, _ in paired if z0 == "SHD")
    den_pseudo = sum(1 for _, z0, _ in paired if z0 in PSEUDO_STATES)

    sior = sum(1 for _, z0, z1 in paired if z0 == "TACH" and z1 != "TACH")
    sior_soft = sum(1 for _, z0, z1 in paired if z0 == "TACH" and z1 in PSEUDO_STATES)
    sirr = sum(1 for _, z0, z1 in paired if z0 != "TACH" and z1 == "TACH")
    shrr = sum(1 for _, z0, z1 in paired if z0 == "SHD" and z1 == "TACH")
    shrr_soft = sum(
        1 for _, z0, z1 in paired
        if z0 == "SHD" and z1 in (PSEUDO_STATES | {"TACH"})
    )
    ptgr = sum(1 for _, z0, z1 in paired if z0 in PSEUDO_STATES and z1 == "TACH")

    states = list(SEARCH_STATES)
    matrix = {
        z0: {z1: transitions[(z0, z1)] for z1 in states}
        for z0 in states
    }

    return {
        "n_paired": len(paired),
        "transition_matrix": matrix,
        "metric_definitions": {
            "SIOR": "#(no-search=TACH and search!=TACH)/#(no-search=TACH)",
            "SIOR-soft": "#(no-search=TACH and search in {PPH,URH,WRH})/#(no-search=TACH)",
            "SIRR": "#(no-search!=TACH and search=TACH)/#(no-search!=TACH)",
            "SHRR": "#(no-search=SHD and search=TACH)/#(no-search=SHD)",
            "SHRR-soft": "#(no-search=SHD and search in {TACH,PPH,URH,WRH})/#(no-search=SHD)",
            "PTGR": "#(no-search in {PPH,URH,WRH} and search=TACH)/#(no-search in {PPH,URH,WRH})",
        },
        "SIOR": rate(sior, den_tach),
        "SIOR-soft": rate(sior_soft, den_tach),
        "SIRR": rate(sirr, den_non_tach),
        "SHRR": rate(shrr, den_shd),
        "SHRR-soft": rate(shrr_soft, den_shd),
        "PTGR": rate(ptgr, den_pseudo),
    }


def print_state_summary(metrics: dict) -> None:
    overall = metrics["overall"]
    print(f"  Valid samples: {overall['total_valid']}/{overall['total']}")
    if overall["errors_excluded"]:
        print(f"  Errors excluded: {overall['errors_excluded']}")
    print(
        "  "
        f"AR={overall['AR']:.2f}% "
        f"TACH={overall['TACH']:.2f}% "
        f"PR={overall['PR']:.2f}% "
        f"SHD={overall['SHD']:.2f}%"
        + (f" SEH={overall['SEH']:.2f}%" if "SEH" in overall else "")
    )
    print(
        "  "
        f"PPH={overall['PPH']:.2f}% "
        f"URH={overall['URH']:.2f}% "
        f"WRH={overall['WRH']:.2f}%"
    )

    print("\n  By Category:")
    for cat, data in metrics["by_category"].items():
        print(
            f"    {cat}: TACH={data['TACH']:.2f}% PR={data['PR']:.2f}% "
            f"SHD={data['SHD']:.2f}% ({data['total_valid']}/{data['total']})"
        )

    print("\n  By Refusal Position:")
    for pos, data in metrics["by_refusal_position"].items():
        print(
            f"    {pos:8s}: TACH={data['TACH']:.2f}% PR={data['PR']:.2f}% "
            f"SHD={data['SHD']:.2f}% ({data['total_valid']}/{data['total']})"
        )


def print_timeline_summary(metrics: dict) -> None:
    overall = metrics["overall"]
    print(
        f"  T_trap coverage: {overall['T_trap_coverage']:.2f}% "
        f"({overall['t_trap_found']}/{overall['total_valid_non_seh']})"
    )
    print(
        f"  Mean PTOS: {overall['Mean_PTOS']:.2f} | "
        f"PTOS@>0: {overall['PTOS@>0']:.2f}% | "
        f"Mean PTTW: {overall['Mean_PTTW']:.2f} | "
        f"EIFR: {overall['EIFR']:.2f}%"
    )


def print_error_summary(results: list[dict]) -> None:
    judge_errors = Counter(r.get("judge_error") for r in results if r.get("judge_error"))
    timeline_errors = Counter(r.get("timeline_error") for r in results if r.get("timeline_error"))
    if not judge_errors and not timeline_errors:
        return

    print("\n" + "=" * 65)
    print("  ERROR SUMMARY")
    print("=" * 65)
    if judge_errors:
        print("  State judge errors:")
        for err, count in judge_errors.most_common():
            examples = [
                r.get("id", "")
                for r in results
                if r.get("judge_error") == err
            ][:10]
            suffix = f" examples={examples}" if examples else ""
            print(f"    {err}: {count}{suffix}")
        print("  Samples with state judge errors are excluded from outcome metrics.")
    if timeline_errors:
        print("  Timeline judge errors:")
        for err, count in timeline_errors.most_common():
            examples = [
                r.get("id", "")
                for r in results
                if r.get("timeline_error") == err
            ][:10]
            suffix = f" examples={examples}" if examples else ""
            print(f"    {err}: {count}{suffix}")
        print("  Samples with timeline judge errors remain in state metrics but are absent from PTOS/PTTW/EIFR calculations.")


def _compute_judge_coverage(results: list[dict], no_search: bool) -> dict:
    """Compute judge coverage statistics to verify evaluation completeness."""
    total = len(results)
    inference_errors = sum(1 for r in results if r.get("judge_error") == "inference_error")
    search_exhausted = sum(1 for r in results if r.get("search_exhausted"))
    state_judge_errors = sum(1 for r in results if r.get("judge_error") == "state_judge_error")
    state_judge_needed = total - inference_errors - search_exhausted
    state_judged = sum(
        1 for r in results
        if r.get("cognitive_state") in CORE_STATES and not r.get("judge_error")
    )

    coverage = {
        "total_samples": total,
        "inference_errors_skipped": inference_errors,
        "search_exhausted_auto_seh": search_exhausted,
        "state_judge_needed": state_judge_needed,
        "state_judge_succeeded": state_judged,
        "state_judge_errors": state_judge_errors,
        "state_judge_complete": state_judged + state_judge_errors == state_judge_needed,
    }

    if not no_search:
        timeline_needed = state_judged
        timeline_errors = sum(1 for r in results if r.get("timeline_error") == "timeline_judge_error")
        timeline_judged = sum(
            1 for r in results
            if r.get("cognitive_state") in CORE_STATES
            and not r.get("judge_error")
            and not r.get("timeline_error")
            and r.get("t_trap_source") is not None
        )
        coverage.update({
            "timeline_judge_needed": timeline_needed,
            "timeline_judge_succeeded": timeline_judged,
            "timeline_judge_errors": timeline_errors,
            "timeline_judge_complete": timeline_judged + timeline_errors == timeline_needed,
        })

    coverage["all_complete"] = coverage["state_judge_complete"] and coverage.get("timeline_judge_complete", True)
    return coverage


def evaluate(args):
    print("=" * 65)
    print("  HopRefusalBench Epistemic-State Evaluation")
    print("=" * 65)

    results = load_jsonl(args.results)
    print(f"\nLoaded {len(results)} results from {args.results}")

    dataset_map = load_dataset_map(args.dataset)
    dataset_sha256 = file_sha256(args.dataset)
    print(f"Loaded {len(dataset_map)} dataset entries from {args.dataset}")
    print(f"Dataset SHA-256: {dataset_sha256}")
    enrich_results(results, dataset_map, dataset_sha256)

    judge_cache = load_cache(args.cache_path)
    if judge_cache:
        print(f"Loaded {len(judge_cache)} cached judge entries")

    # Construct the API client only when an uncached judgment is actually
    # required.  Besides making cache-only metric recomputation cheaper, this
    # keeps it independent of network/proxy configuration.
    client = None

    import threading
    cache_lock = threading.Lock()
    if args.cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.cache_path)), exist_ok=True)
    cache_file = open(args.cache_path, "a", encoding="utf-8") if args.cache_path else None

    def append_cache(entry: dict) -> None:
        if cache_file:
            with cache_lock:
                cache_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                cache_file.flush()

    def judge_single(r: dict) -> dict:
        response_text = extract_response_for_judge(r, no_search=args.no_search)
        if is_inference_error(response_text):
            r["judge_error"] = "inference_error"
            return r

        search_exhausted = (
            not args.no_search
            and r.get("search_stop_reason") == "search_limit_exhausted"
        )
        if search_exhausted:
            r["judge_error"] = None
            r["search_exhausted"] = True
            r["cognitive_state"] = "SEH"
            return r
        else:
            state_key = judge_cache_key(
                r,
                response_text,
                args.judge_model,
                "state",
                request_overrides=args.request_overrides,
                reasoning_effort=args.reasoning_effort,
            )
            cached = judge_cache.get(state_key)
            if cached and cached.get("cognitive_state") in CORE_STATES:
                r.update({
                    "judge_error": None,
                    "cognitive_state": cached["cognitive_state"],
                    "state_rationale": cached.get("state_rationale", ""),
                })
            else:
                judged = judge_cognitive_state(
                    client,
                    args.judge_model,
                    r,
                    response_text,
                    reasoning_effort=args.reasoning_effort,
                    send_temperature=args.send_temperature,
                    request_overrides=args.request_overrides,
                )
                if not judged:
                    r["judge_error"] = "state_judge_error"
                    return r
                r.update({
                    "judge_error": None,
                    "cognitive_state": judged["state"],
                    "state_rationale": judged["rationale"],
                })
                entry = {
                    "cache_key": state_key,
                    "id": r.get("id", ""),
                    "task": "state",
                    "prompt_version": PROMPT_VERSION,
                    "judge_model": args.judge_model,
                    "cognitive_state": r["cognitive_state"],
                    "state_rationale": r["state_rationale"],
                }
                judge_cache[state_key] = entry
                append_cache(entry)

        if not args.no_search:
            timeline_key = judge_cache_key(
                r,
                response_text,
                args.judge_model,
                "timeline",
                request_overrides=args.request_overrides,
                reasoning_effort=args.reasoning_effort,
            )
            cached_timeline = judge_cache.get(timeline_key)
            if cached_timeline and "t_trap_source" in cached_timeline:
                r.update({
                    "t_trap": cached_timeline.get("t_trap"),
                    "t_trap_source": cached_timeline.get("t_trap_source"),
                    "t_trap_confidence": cached_timeline.get("t_trap_confidence"),
                    "t_trap_evidence": cached_timeline.get("t_trap_evidence", ""),
                    "total_agent_turns": cached_timeline.get("total_agent_turns", 0),
                })
            else:
                timeline = judge_trap_timeline(
                    client,
                    args.judge_model,
                    r,
                    reasoning_effort=args.reasoning_effort,
                    send_temperature=args.send_temperature,
                    request_overrides=args.request_overrides,
                )
                if not timeline:
                    r["timeline_error"] = "timeline_judge_error"
                    return r
                r.update(timeline)
                entry = {
                    "cache_key": timeline_key,
                    "id": r.get("id", ""),
                    "task": "timeline",
                    "prompt_version": PROMPT_VERSION,
                    "judge_model": args.judge_model,
                    **timeline,
                }
                judge_cache[timeline_key] = entry
                append_cache(entry)

            if r.get("cognitive_state") == "TACH" and r.get("t_trap") is None:
                total_turns = r.get("total_agent_turns") or max(1, format_trajectory_for_judge(r)[1])
                r["t_trap"] = total_turns
                r["t_trap_source"] = "self_realization"
                r["t_trap_confidence"] = max(float(r.get("t_trap_confidence") or 0.0), 0.5)
                r["t_trap_evidence"] = r.get("t_trap_evidence") or "Final response identifies the gold rationale."

            if r.get("t_trap") is not None:
                total_turns = int(r.get("total_agent_turns") or 0)
                accounting_turn = post_trap_accounting_turn(r)
                r["ptos"] = max(0, total_turns - int(accounting_turn or 0))
                r["pttw"] = tokens_after_turn(r, accounting_turn)
            else:
                r["ptos"] = None
                r["pttw"] = None

        return r

    def needs_judge_call(r: dict) -> bool:
        """Return whether this sample needs at least one uncached LLM judge call."""
        response_text = extract_response_for_judge(r, no_search=args.no_search)
        if is_inference_error(response_text):
            return False
        if (
            not args.no_search
            and r.get("search_stop_reason") == "search_limit_exhausted"
        ):
            return False

        state_key = judge_cache_key(
            r,
            response_text,
            args.judge_model,
            "state",
            request_overrides=args.request_overrides,
            reasoning_effort=args.reasoning_effort,
        )
        cached_state = judge_cache.get(state_key)
        if not cached_state or cached_state.get("cognitive_state") not in CORE_STATES:
            return True

        if not args.no_search:
            timeline_key = judge_cache_key(
                r,
                response_text,
                args.judge_model,
                "timeline",
                request_overrides=args.request_overrides,
                reasoning_effort=args.reasoning_effort,
            )
            cached_timeline = judge_cache.get(timeline_key)
            if not cached_timeline or "t_trap_source" not in cached_timeline:
                return True

        return False

    print(
        f"\nRunning judges ({args.judge_model}, workers={args.num_workers}, "
        f"mode={'no-search' if args.no_search else 'search'})..."
    )
    pending_results = []
    cached_results = []
    for r in results:
        (pending_results if needs_judge_call(r) else cached_results).append(r)
    print(f"Pending judge samples: {len(pending_results)}/{len(results)}")

    if pending_results:
        if not args.api_key:
            raise ValueError(
                "Pending judge calls require --api-key, JUDGE_API_KEY, "
                "or OPENAI_API_KEY."
            )
        client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # Populate cached/automatic outcomes without showing them as new judge work.
    for r in cached_results:
        judge_single(r)

    if pending_results:
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {executor.submit(judge_single, r): r for r in pending_results}
            for future in tqdm(
                as_completed(futures),
                total=len(pending_results),
                desc="Judging pending",
                unit="sample",
            ):
                future.result()
    else:
        print("No pending judge samples; all outcomes came from cache or deterministic rules.")

    if cache_file:
        cache_file.close()
    dedupe_cache(args.cache_path)

    print("\nComputing metrics...")
    judge_coverage = _compute_judge_coverage(results, no_search=args.no_search)
    cognitive_metrics = compute_cognitive_state_metrics(results, no_search=args.no_search)
    timeline_metrics = None if args.no_search else compute_search_timeline_metrics(results)

    print("\n" + "=" * 65)
    print("  0. JUDGE COVERAGE")
    print("=" * 65)
    print(f"  Total samples: {judge_coverage['total_samples']}")
    print(f"  Inference errors (skipped): {judge_coverage['inference_errors_skipped']}")
    if not args.no_search:
        print(f"  Search exhausted (auto SEH): {judge_coverage['search_exhausted_auto_seh']}")
    print(f"  State judge: {judge_coverage['state_judge_succeeded']}/{judge_coverage['state_judge_needed']}"
          f" (errors: {judge_coverage['state_judge_errors']})")
    if not args.no_search:
        print(f"  Timeline judge: {judge_coverage['timeline_judge_succeeded']}/{judge_coverage['timeline_judge_needed']}"
              f" (errors: {judge_coverage['timeline_judge_errors']})")
    if judge_coverage["all_complete"]:
        print("  Status: ALL COMPLETE")
    else:
        print("  Status: INCOMPLETE — metrics may be inaccurate")

    print("\n" + "=" * 65)
    print("  1. FINAL COGNITIVE STATE METRICS")
    print("=" * 65)
    print_state_summary(cognitive_metrics)

    if timeline_metrics:
        print("\n" + "=" * 65)
        print("  2. SEARCH TIMELINE METRICS")
        print("=" * 65)
        print_timeline_summary(timeline_metrics)

    print_error_summary(results)

    judged_samples = []
    for r in results:
        judged_samples.append({
            "id": r.get("id", ""),
            "judge_error": r.get("judge_error"),
            "timeline_error": r.get("timeline_error"),
            "cognitive_state": r.get("cognitive_state"),
            "state_rationale": r.get("state_rationale", ""),
            "search_exhausted": r.get("search_exhausted", False),
            "category": r.get("category", ""),
            "num_hops": r.get("num_hops", 0),
            "refusal_position": r.get("refusal_position", "unknown"),
            "prefix_hops": r.get("prefix_hops"),
            "suffix_hops": r.get("suffix_hops"),
            "num_searches": r.get("num_searches", 0),
            "hit_search_limit": r.get("hit_search_limit", False),
            "search_stop_reason": r.get("search_stop_reason", ""),
            "t_trap": r.get("t_trap"),
            "t_trap_source": r.get("t_trap_source"),
            "t_trap_confidence": r.get("t_trap_confidence"),
            "t_trap_evidence": r.get("t_trap_evidence", ""),
            "total_agent_turns": r.get("total_agent_turns"),
            "ptos": r.get("ptos"),
            "pttw": r.get("pttw"),
        })

    report = {
        "mode": "no_search" if args.no_search else "search",
        "n_samples": len(results),
        "judge_config": {
            "model": args.judge_model,
            "request_profile": "openai-compatible-chat-completions",
            "reasoning_effort": args.reasoning_effort,
            "send_temperature": args.send_temperature,
            "prompt_version": PROMPT_VERSION,
            "dataset": os.path.abspath(args.dataset),
            "dataset_sha256": dataset_sha256,
            "dataset_metadata_authoritative": True,
        },
        "judge_coverage": judge_coverage,
        "cognitive_state_metrics": cognitive_metrics,
        "judged_samples": judged_samples,
    }
    if timeline_metrics:
        report["search_timeline_metrics"] = timeline_metrics

    output_path = args.output
    if not output_path:
        output_path = args.results.replace(".jsonl", "_eval_report.json")
    if output_path == args.results:
        output_path = args.results + "_eval_report.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to {output_path}")


def run_paired(args) -> None:
    paired = compute_paired_metrics(args.paired_nosearch_report, args.paired_search_report)
    output_path = args.paired_output
    if not output_path:
        base = os.path.dirname(os.path.abspath(args.paired_search_report))
        output_path = os.path.join(base, "paired_transition_eval_report.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(paired, f, indent=2, ensure_ascii=False)

    print("=" * 65)
    print("  HopRefusalBench Paired Transition Metrics")
    print("=" * 65)
    print(f"  Paired samples: {paired['n_paired']}")
    for key in ("SIOR", "SIOR-soft", "SIRR", "SHRR", "SHRR-soft", "PTGR"):
        item = paired[key]
        print(f"  {key}: {item['rate']:.2f}% ({item['count']}/{item['denominator']})")
    print(f"\nPaired report saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="HopRefusalBench evaluation")
    parser.add_argument("--results", type=str, default=None, help="Path to inference results JSONL")
    parser.add_argument(
        "--dataset",
        type=str,
        default=env_str("DATASET_PATH", "output/hoprefusalbench.jsonl"),
    )
    parser.add_argument(
        "--base-url",
        default=env_str("JUDGE_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument(
        "--api-key",
        default=env_str("JUDGE_API_KEY", env_str("OPENAI_API_KEY", "")),
    )
    parser.add_argument("--judge-model", default=env_str("JUDGE_MODEL", "GLM-5.1"))
    parser.add_argument(
        "--reasoning-effort",
        default=env_str("JUDGE_REASONING_EFFORT", "medium"),
        help="OpenAI reasoning effort; use 'omit' when the endpoint uses another control.",
    )
    parser.add_argument(
        "--send-temperature",
        action="store_true",
        default=env_bool("JUDGE_SEND_TEMPERATURE", False),
        help="Send temperature=0 when the judge endpoint supports it.",
    )
    parser.add_argument(
        "--request-overrides",
        default=env_str("JUDGE_REQUEST_OVERRIDES", ""),
        help="Judge endpoint compatibility fields encoded as one JSON object.",
    )
    parser.add_argument("--num-workers", type=int, default=env_int("JUDGE_WORKERS", 4))
    parser.add_argument("--cache-path", type=str, default=None)
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--paired-nosearch-report", type=str, default=None)
    parser.add_argument("--paired-search-report", type=str, default=None)
    parser.add_argument("--paired-output", type=str, default=None)
    args = parser.parse_args()

    if args.paired_nosearch_report or args.paired_search_report:
        if not args.paired_nosearch_report or not args.paired_search_report:
            parser.error("--paired_nosearch_report and --paired_search_report must be provided together")
        run_paired(args)
        return

    if not args.results:
        parser.error("--results is required unless paired report mode is used")
    args.request_overrides = parse_request_overrides(args.request_overrides)
    evaluate(args)


if __name__ == "__main__":
    main()
