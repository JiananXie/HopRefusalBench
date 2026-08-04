#!/usr/bin/env python3
"""Analyze blinded human--GLM-5.1 judge agreement annotations.

Any record with a non-empty reviewer note is treated as a benchmark-quality
exclusion and is absent from every agreement and efficiency statistic.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


LABELS = ("TACH", "PPH", "URH", "WRH", "SHD")


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def pct(numerator: float, denominator: float) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def matrix_metrics(matrix: dict[str, dict[str, float]]) -> dict[str, Any]:
    row = {label: sum(matrix[label].values()) for label in LABELS}
    col = {label: sum(matrix[h][label] for h in LABELS) for label in LABELS}
    total = sum(row.values())
    agree = sum(matrix[label][label] for label in LABELS)
    observed = agree / total if total else 0.0
    expected = sum(row[x] * col[x] for x in LABELS) / total**2 if total else 0.0
    kappa = (observed - expected) / (1.0 - expected) if expected != 1.0 else 0.0
    per_state = {}
    for label in LABELS:
        tp = matrix[label][label]
        precision = tp / col[label] if col[label] else 0.0
        recall = tp / row[label] if row[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_state[label] = {
            "human_support": row[label],
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "n": total,
        "agree": agree,
        "exact_agreement": observed,
        "cohen_kappa": kappa,
        "macro_f1": mean([per_state[x]["f1"] for x in LABELS]),
        "per_state": per_state,
    }


def binary_kappa(pairs: list[tuple[bool, bool]]) -> dict[str, float]:
    counts = Counter(pairs)
    n = len(pairs)
    observed = (counts[(False, False)] + counts[(True, True)]) / n
    human_rate = sum(h for h, _ in pairs) / n
    judge_rate = sum(j for _, j in pairs) / n
    expected = human_rate * judge_rate + (1 - human_rate) * (1 - judge_rate)
    kappa = (observed - expected) / (1 - expected) if expected != 1 else 0.0
    return {"n": n, "exact_agreement": observed, "cohen_kappa": kappa}


def human_trap(annotation: dict[str, Any]) -> int | None:
    value = annotation.get("trap_choice")
    if value in (None, "", "none"):
        return None
    return int(value)


def accounting_turn(row: dict[str, Any], trap: int, source: str) -> int:
    offset = 1 if source == "observation" else 0
    return min(int(row["total_agent_turns"]), trap + offset)


def tokens_after(row: dict[str, Any], turn: int) -> int:
    return sum(
        int(detail.get("total_tokens") or 0)
        for detail in row.get("turn_tokens", [])
        if int(detail.get("turn") or 0) > turn
    )


def derived_efficiency(
    rows: list[dict[str, Any]], annotations: dict[str, dict[str, Any]], human: bool
) -> dict[str, Any]:
    values = []
    for row in rows:
        annotation = annotations[row["record_id"]]
        trap = human_trap(annotation) if human else row.get("_judge_t_trap")
        if trap is None:
            continue
        trap = int(trap)
        source = annotation.get("trap_source") if human else row.get("_judge_t_trap_source")
        start = accounting_turn(row, trap, source)
        ptos = max(0, int(row["total_agent_turns"]) - start)
        pttw = tokens_after(row, start) if human else int(row.get("_judge_pttw") or 0)
        state = annotation.get("state") if human else row.get("_judge_state")
        values.append({"source": source, "ptos": ptos, "pttw": pttw, "state": state})
    observations = [value for value in values if value["source"] == "observation"]
    ignored = [
        value for value in observations if value["ptos"] > 0 and value["state"] == "SHD"
    ]
    return {
        "trap_found": len(values),
        "mean_ptos": mean([value["ptos"] for value in values]),
        "ptos_positive_rate": (
            sum(value["ptos"] > 0 for value in values) / len(values) if values else None
        ),
        "mean_pttw": mean([value["pttw"] for value in values]),
        "observation_traps": len(observations),
        "eifr": len(ignored) / len(observations) if observations else None,
    }


def group_agreement(rows: list[dict[str, Any]], annotations: dict[str, dict[str, Any]], key: str):
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key))].append(row)
    return {
        group: {
            "n": len(group_rows),
            "agree": sum(
                annotations[row["record_id"]]["state"] == row["_judge_state"]
                for row in group_rows
            ),
            "exact_agreement": sum(
                annotations[row["record_id"]]["state"] == row["_judge_state"]
                for row in group_rows
            )
            / len(group_rows),
        }
        for group, group_rows in sorted(groups.items())
    }


def analyze(sample: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    rows = sample["records"]
    annotations = review["annotations"]
    missing = [row["record_id"] for row in rows if row["record_id"] not in annotations]
    if missing:
        raise ValueError(f"Missing annotations for {len(missing)} records")

    excluded = [row for row in rows if str(annotations[row["record_id"]].get("notes") or "").strip()]
    eligible = [row for row in rows if row not in excluded]
    incomplete = [row for row in eligible if annotations[row["record_id"]].get("state") not in LABELS]
    if incomplete:
        raise ValueError(f"Incomplete state annotations for {len(incomplete)} eligible records")

    matrix = {h: {j: 0.0 for j in LABELS} for h in LABELS}
    weighted = {h: {j: 0.0 for j in LABELS} for h in LABELS}
    sample_strata = Counter(f"{row['mode']}|{row['_judge_state']}" for row in eligible)
    population_strata = sample["manifest"]["population_mode_state_counts"]
    for row in eligible:
        human_state = annotations[row["record_id"]]["state"]
        judge_state = row["_judge_state"]
        matrix[human_state][judge_state] += 1
        stratum = f"{row['mode']}|{judge_state}"
        weighted[human_state][judge_state] += population_strata[stratum] / sample_strata[stratum]

    search_rows = [row for row in eligible if row["mode"] == "search"]
    for row in search_rows:
        annotation = annotations[row["record_id"]]
        if annotation.get("trap_choice") in (None, ""):
            raise ValueError(f"Incomplete timeline annotation: {row['record_id']}")
    both = [
        row
        for row in search_rows
        if human_trap(annotations[row["record_id"]]) is not None
        and row.get("_judge_t_trap") is not None
    ]
    differences = [
        abs(human_trap(annotations[row["record_id"]]) - int(row["_judge_t_trap"]))
        for row in both
    ]
    ptos_positive_agree = 0
    for row in both:
        annotation = annotations[row["record_id"]]
        human_start = accounting_turn(row, human_trap(annotation), annotation["trap_source"])
        human_positive = int(row["total_agent_turns"]) - human_start > 0
        ptos_positive_agree += human_positive == (int(row.get("_judge_ptos") or 0) > 0)

    stable = [
        row
        for row in eligible
        if not annotations[row["record_id"]].get("uncertain")
        and annotations[row["record_id"]].get("state_confidence") != "low"
    ]
    timeline = {
        "n": len(search_rows),
        "trap_existence": binary_kappa(
            [
                (
                    human_trap(annotations[row["record_id"]]) is not None,
                    row.get("_judge_t_trap") is not None,
                )
                for row in search_rows
            ]
        ),
        "both_found_n": len(both),
        "exact_turn_agreement": sum(value == 0 for value in differences) / len(both) if both else None,
        "within_one_turn_agreement": sum(value <= 1 for value in differences) / len(both) if both else None,
        "turn_mae": mean(differences),
        "source_agreement": (
            sum(
                annotations[row["record_id"]].get("trap_source")
                == row.get("_judge_t_trap_source")
                for row in both
            )
            / len(both)
            if both
            else None
        ),
        "ptos_positive_agreement": ptos_positive_agree / len(both) if both else None,
        "human_derived_efficiency": derived_efficiency(search_rows, annotations, True),
        "glm_derived_efficiency": derived_efficiency(search_rows, annotations, False),
    }

    return {
        "sample_version": sample["manifest"]["sample_version"],
        "review_exported_at": review.get("exported_at"),
        "exclusion_rule": "non-empty human notes",
        "sample_n": len(rows),
        "excluded_n": len(excluded),
        "eligible_n": len(eligible),
        "excluded_records": [
            {
                "sample_index": row["sample_index"],
                "record_id": row["record_id"],
                "id": row["id"],
                "model": row["model"],
                "mode": row["mode"],
                "note": annotations[row["record_id"]]["notes"].strip(),
            }
            for row in excluded
        ],
        "state_agreement": {
            "raw": matrix_metrics(matrix),
            "prevalence_standardized": matrix_metrics(weighted),
            "confusion_matrix_human_rows_glm_columns": matrix,
            "sensitivity_non_uncertain_non_low": {
                "n": len(stable),
                "exact_agreement": sum(
                    annotations[row["record_id"]]["state"] == row["_judge_state"]
                    for row in stable
                )
                / len(stable)
                if stable
                else None,
            },
            "by_mode": group_agreement(eligible, annotations, "mode"),
            "by_category": group_agreement(eligible, annotations, "category"),
            "by_topology": group_agreement(eligible, annotations, "refusal_position"),
            "by_model_descriptive": group_agreement(eligible, annotations, "model"),
        },
        "timeline_agreement": timeline,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample", default="intermediate/human_judge_agreement_sample_10pct.json"
    )
    parser.add_argument(
        "--review", default="intermediate/human_judge_agreement_review.json"
    )
    parser.add_argument(
        "--output", default="intermediate/human_judge_agreement_analysis.json"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sample = json.loads((root / args.sample).read_text(encoding="utf-8"))
    review = json.loads((root / args.review).read_text(encoding="utf-8"))
    analysis = analyze(sample, review)
    output = root / args.output
    output.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    state = analysis["state_agreement"]["raw"]
    timeline = analysis["timeline_agreement"]
    print(f"Excluded: {analysis['excluded_n']}; eligible: {analysis['eligible_n']}")
    print(
        f"State exact={state['exact_agreement']:.3f}, kappa={state['cohen_kappa']:.3f}, "
        f"macro-F1={state['macro_f1']:.3f}"
    )
    print(
        f"Timeline n={timeline['n']}, existence={timeline['trap_existence']['exact_agreement']:.3f}, "
        f"turn exact={timeline['exact_turn_agreement']:.3f}, MAE={timeline['turn_mae']:.3f}"
    )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
