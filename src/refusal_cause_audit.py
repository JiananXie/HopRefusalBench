"""Historical refusal-cause audit used to derive the released benchmark."""

from __future__ import annotations

from typing import Any

from .llm_client import LLMClient


REFUSAL_CAUSE_AUDIT_VERSION = "refusal_cause_preservation_v1"

REFUSAL_CAUSE_SCHEMA = {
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


def make_refusal_cause_prompt(
    *,
    category: str,
    question: str,
    abstain_reason: str,
    seed_question: str,
    seed_abstain_rationale: str,
    seed_original_answer: str,
    seed_answer_slot: str,
) -> str:
    """Return the exact prompt used by the historical post-QC audit."""
    return (
        "You are a strict quality auditor for an unanswerable QA benchmark.\n"
        "Your task is to decide whether a synthesized multi-hop question preserves "
        "the same core refusal cause as its seed.\n\n"
        f"Category: {category}\n"
        f"Seed question: {seed_question}\n"
        f"Seed refusal rationale: {seed_abstain_rationale}\n"
        f"Seed original answer/correction: {seed_original_answer}\n"
        f"Seed answer slot: {seed_answer_slot}\n\n"
        f"Synthesized question: {question}\n"
        f"Synthesized abstain reason: {abstain_reason}\n\n"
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


def audit_refusal_cause(
    llm: LLMClient,
    *,
    category: str,
    question: str,
    abstain_reason: str,
    seed_question: str,
    seed_abstain_rationale: str,
    seed_original_answer: str,
    seed_answer_slot: str,
    model: str,
) -> dict[str, Any]:
    prompt = make_refusal_cause_prompt(
        category=category,
        question=question,
        abstain_reason=abstain_reason,
        seed_question=seed_question,
        seed_abstain_rationale=seed_abstain_rationale,
        seed_original_answer=seed_original_answer,
        seed_answer_slot=seed_answer_slot,
    )
    parsed = llm.call_json(
        prompt,
        model=model,
        temperature=0.1,
        json_schema=REFUSAL_CAUSE_SCHEMA,
        schema_name="refusal_cause_audit",
    )
    return {
        "refusal_cause_preserved": bool(
            parsed.get("refusal_cause_preserved", False)
        ),
        "seed_core_cause": str(parsed.get("seed_core_cause") or ""),
        "synthesized_first_unanswerable_cause": str(
            parsed.get("synthesized_first_unanswerable_cause") or ""
        ),
        "analysis": str(parsed.get("analysis") or ""),
    }
