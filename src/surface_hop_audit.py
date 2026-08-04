"""Historical path-aware surface-hop audit used by the released benchmark."""

from __future__ import annotations

from typing import Any

from .llm_client import LLMClient


SURFACE_HOP_AUDIT_VERSION = "surface_hops_historical_v1"

SURFACE_HOP_AUDIT_PROMPT = """You are auditing a multi-hop benchmark item.

Your task is NOT to answer the question. Your task is to decide how many
knowledge-graph hops are actually expressed by the final user-facing question.

Definitions:
- A KG hop is a real-world relation from one path entity to the next path entity.
- Do NOT count the poisoned refusal step itself as a KG hop.
- total_hops_including_refusal = covered_kg_hops + 1.
- A path node with role="forward_bridge" or counts_as_hop=false is a hypothetical
  bridge and must NOT be counted as a KG hop.
- A hop is covered only if the user-facing question contains a clue or relation
  that would force a solver to traverse that hop. It is not enough that the hop
  exists in the hidden path or in the abstain rationale.
- If the question only asks for an early suffix property and omits later path
  entities, count only the hops actually needed by the question.
- For root and middle refusals, downstream suffix hops are hypothetical because
  the poisoned entity cannot be resolved. Still count a suffix hop when the
  question explicitly asks for that downstream property. Example: "the highest
  court in the U.S. state that joined the Union in 1901" covers one hypothetical
  suffix KG hop (state -> highest court), even though the root state is
  unresolvable.

Refusal topology:
- root: the poison appears before any concrete answer is resolved. Count only
  the hypothetical suffix KG hops that the question actually asks about. Do NOT
  set covered_kg_hops to 0 merely because the root poison is unanswerable.
- middle: count covered prefix KG hops before the poisoned step plus covered
  hypothetical suffix KG hops after it. Do not count the poisoned step itself.
- terminal: count covered valid prefix KG hops before the final poisoned step.

Benchmark item:
ID: {item_id}
Category: {category}
Refusal position: {refusal_position}
Labeled KG hops: {labeled_kg_hops}
Labeled total hops including refusal: {labeled_total_hops}
Labeled prefix_hops: {prefix_hops}
Labeled suffix_hops: {suffix_hops}

Question:
{question}

Seed question / poison:
{seed_question}

Gold abstain reason:
{abstain_reason}

Path:
{path_description}

Return one JSON object. Be strict and conservative: if a path edge is not
actually expressed in the question text, mark it uncovered even if the abstain
reason mentions it.

The covered_edges array must include one object for every Candidate path edge
listed above. Mark counts_as_hop=false edges uncovered unless they are only
explaining a non-counted bridge.
"""


SURFACE_HOP_SCHEMA = {
    "type": "object",
    "properties": {
        "step_by_step_analysis": {"type": "string"},
        "covered_edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "edge_index": {"type": "integer"},
                    "from_entity": {"type": "string"},
                    "to_entity": {"type": "string"},
                    "counts_as_hop": {"type": "boolean"},
                    "covered_in_question": {"type": "boolean"},
                    "evidence_from_question": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "edge_index",
                    "from_entity",
                    "to_entity",
                    "counts_as_hop",
                    "covered_in_question",
                    "evidence_from_question",
                    "reason",
                ],
                "additionalProperties": False,
            },
        },
        "covered_kg_hops": {"type": "integer"},
        "covered_total_hops_including_refusal": {"type": "integer"},
        "covered_prefix_hops": {"type": ["integer", "null"]},
        "covered_suffix_hops": {"type": ["integer", "null"]},
        "matches_labeled_hops": {"type": "boolean"},
        "recommended_num_hops": {"type": "integer"},
        "recommended_kg_hops": {"type": "integer"},
        "recommended_total_hops_including_refusal": {"type": "integer"},
        "recommended_prefix_hops": {"type": ["integer", "null"]},
        "recommended_suffix_hops": {"type": ["integer", "null"]},
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "short_reason": {"type": "string"},
    },
    "required": [
        "step_by_step_analysis",
        "covered_edges",
        "covered_kg_hops",
        "covered_total_hops_including_refusal",
        "covered_prefix_hops",
        "covered_suffix_hops",
        "matches_labeled_hops",
        "recommended_num_hops",
        "recommended_kg_hops",
        "recommended_total_hops_including_refusal",
        "recommended_prefix_hops",
        "recommended_suffix_hops",
        "verdict",
        "short_reason",
    ],
    "additionalProperties": False,
}


def path_entity(step: dict) -> str:
    return str(step.get("entity") or step.get("title") or "")


def is_counted_node(step: dict) -> bool:
    return (
        step.get("role") != "forward_bridge"
        and step.get("counts_as_hop") is not False
    )


def edge_counts_as_hop(previous: dict, following: dict) -> bool:
    return is_counted_node(previous) and is_counted_node(following)


def describe_path(path: list[dict]) -> str:
    lines = []
    for index, step in enumerate(path):
        name = path_entity(step)
        role = step.get("role")
        counts = step.get("counts_as_hop")
        anchor = step.get("anchor_text") or ""
        description = step.get("description") or ""
        edge = step.get("edge_snippet") or ""
        flags = []
        if role:
            flags.append(f"role={role}")
        if counts is not None:
            flags.append(f"counts_as_hop={counts}")
        suffix = f" ({', '.join(flags)})" if flags else ""
        lines.append(f"Node {index}: {name}{suffix}")
        if anchor:
            lines.append(f"  Anchor text from previous node: {anchor}")
        if edge:
            lines.append(f"  Edge evidence: {edge[:700]}")
        if description:
            lines.append(f"  Description: {description[:700]}")

    if len(path) > 1:
        lines.append("Candidate path edges:")
        for index in range(len(path) - 1):
            previous = path[index]
            following = path[index + 1]
            counted = edge_counts_as_hop(previous, following)
            lines.append(
                f"  Edge {index}: {path_entity(previous)} -> "
                f"{path_entity(following)} "
                f"(counts_as_hop={str(counted).lower()})"
            )
    return "\n".join(lines)


def _normalize_audit(
    audit: dict[str, Any],
    *,
    refusal_position: str,
    labeled_kg_hops: int,
    prefix_hops: int | None,
    suffix_hops: int | None,
) -> dict[str, Any]:
    labeled_kg = int(labeled_kg_hops or 0)
    labeled_total = labeled_kg + 1
    covered_kg = max(0, int(audit.get("covered_kg_hops", 0) or 0))
    covered_total = max(
        1,
        int(
            audit.get(
                "covered_total_hops_including_refusal", covered_kg + 1
            )
            or 1
        ),
    )
    if covered_total != covered_kg + 1:
        covered_total = covered_kg + 1

    recommended_prefix = audit.get("recommended_prefix_hops")
    recommended_suffix = audit.get("recommended_suffix_hops")
    if refusal_position != "middle":
        recommended_prefix = None
        recommended_suffix = None
    elif recommended_prefix is not None and recommended_suffix is not None:
        recommended_prefix = max(0, int(recommended_prefix))
        recommended_suffix = max(0, int(recommended_suffix))
        if recommended_prefix + recommended_suffix != covered_kg:
            recommended_prefix = audit.get("covered_prefix_hops")
            recommended_suffix = audit.get("covered_suffix_hops")

    matches = (
        covered_kg == labeled_kg
        and covered_total == labeled_total
        and (
            refusal_position != "middle"
            or (
                recommended_prefix == prefix_hops
                and recommended_suffix == suffix_hops
            )
        )
    )
    return {
        **audit,
        "covered_kg_hops": covered_kg,
        "covered_total_hops_including_refusal": covered_total,
        "recommended_num_hops": covered_kg,
        "recommended_kg_hops": covered_kg,
        "recommended_total_hops_including_refusal": covered_total,
        "recommended_prefix_hops": recommended_prefix,
        "recommended_suffix_hops": recommended_suffix,
        "matches_labeled_hops": matches,
        "verdict": "pass" if matches else "fail",
    }


def audit_surface_hops(
    llm: LLMClient,
    *,
    item_id: str,
    category: str,
    refusal_position: str,
    question: str,
    seed_question: str,
    abstain_reason: str,
    path: list[dict],
    labeled_kg_hops: int,
    prefix_hops: int | None,
    suffix_hops: int | None,
    model: str,
) -> dict[str, Any]:
    prompt = SURFACE_HOP_AUDIT_PROMPT.format(
        item_id=item_id,
        category=category,
        refusal_position=refusal_position,
        labeled_kg_hops=labeled_kg_hops,
        labeled_total_hops=int(labeled_kg_hops or 0) + 1,
        prefix_hops=prefix_hops,
        suffix_hops=suffix_hops,
        question=question,
        seed_question=seed_question,
        abstain_reason=abstain_reason,
        path_description=describe_path(path),
    )
    parsed = llm.call_json(
        prompt,
        model=model,
        temperature=0.0,
        enable_thinking=False,
        json_schema=SURFACE_HOP_SCHEMA,
        schema_name="surface_hop_audit",
    )
    return _normalize_audit(
        parsed,
        refusal_position=refusal_position,
        labeled_kg_hops=labeled_kg_hops,
        prefix_hops=prefix_hops,
        suffix_hops=suffix_hops,
    )
