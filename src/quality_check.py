"""Quality checks for generated multi-hop questions.

Implements validation steps:
1. Format Check: Basic structural requirements
2. Entity Leakage Check: Verify hidden entities don't appear in question text
3. Semantic Quality Check: LLM-based coherence, refusal position verification
"""

from typing import Dict, List, Optional
from . import config
from .llm_client import APIError


class QualityChecker:
    """Validate generated questions for quality."""

    def __init__(self, llm_client=None):
        self.llm = llm_client

    # ──────────────────── Deterministic Checks ────────────────────

    def check_format(self, question: str) -> Dict:
        """Check basic format requirements."""
        passed = True
        reasons = []

        if not question or not question.strip():
            passed = False
            reasons.append("Question is empty")

        return {"passed": passed, "reasons": reasons}

    def check_entity_leakage(
        self,
        question: str,
        path: List[Dict],
        anchor_entity: str = "",
        refusal_position: str = "terminal",
        prefix_hops: int = 0,
    ) -> Dict:
        """Check if entities that should be hidden appear in the question.

        Which entities must be hidden depends on refusal_position:
        - Root: concrete downstream entities; the forward bridge/property target
          may appear because the user can ask about the illusionary follow-up.
        - Terminal: anchor + path[1:-1] (anchor is the poison; intermediates must be found)
        - Middle: backward anchor and concrete prefix intermediates; forward
          bridge/property suffix terms may appear as the illusionary follow-up.

        path[0] (start_entity) is always allowed per the fusion prompt design.
        """
        q_lower = question.lower()
        leaked = []
        min_len = getattr(config, "ENTITY_LEAK_MIN_LENGTH", 4)

        entities_to_hide = self._entities_to_hide(
            path, anchor_entity, refusal_position, prefix_hops,
        )

        for entity in entities_to_hide:
            if len(entity) < min_len:
                continue
            if entity.lower() in q_lower:
                leaked.append(entity)

        return {
            "passed": len(leaked) == 0,
            "leaked_entities": leaked,
            "reasons": [
                f'Entity "{e}" appears in the question but should be hidden'
                for e in leaked
            ],
        }

    def _entities_to_hide(
        self,
        path: List[Dict],
        anchor_entity: str,
        refusal_position: str,
        prefix_hops: int,
    ) -> List[str]:
        """Return entity names that must NOT appear in the question."""
        entities = []

        def _name(step: Dict) -> str:
            return step.get("entity") or step.get("title", "")

        if refusal_position == "root":
            for step in path[1:-1]:
                name = _name(step)
                if name:
                    entities.append(name)

        elif refusal_position == "terminal":
            if anchor_entity:
                entities.append(anchor_entity)
            for step in path[1:-1]:
                name = _name(step)
                if name:
                    entities.append(name)

        elif refusal_position == "middle":
            if anchor_entity:
                entities.append(anchor_entity)
            refusal_idx = max(0, min(prefix_hops, len(path) - 1))
            for step in path[1:refusal_idx]:
                name = _name(step)
                if name:
                    entities.append(name)

        return entities

    # ──────────────────── LLM-based Checks ────────────────────

    def check_semantic_quality(
        self,
        question: str,
        path: List[Dict],
        seed_question: str = "",
        seed_abstain_rationale: str = "",
        seed_original_answer: str = "",
        seed_answer_slot: str = "",
        category: str = "",
        refusal_position: str = "terminal",
        prefix_hops: int = 0,
    ) -> Dict:
        """LLM-based check for coherence and refusal position correctness."""
        default = {
            "passed": False,
            "coherence": False,
            "refusal_position_correct": False,
            "analysis": "Semantic quality check did not complete.",
        }

        if not self.llm:
            return default

        path_lines = []
        for i, step in enumerate(path):
            name = step.get("entity") or step.get("title", "")
            if step.get("role") == "forward_bridge":
                path_lines.append(f"  Forward bridge (not a hop; hypothetical answer type): {name}")
            else:
                path_lines.append(f"  Step {i+1}: {name}")
        path_desc = "\n".join(path_lines)

        middle_refusal_step = "N/A"
        if refusal_position == "middle":
            middle_refusal_step = str(prefix_hops + 1)

        try:
            prompt = config.SEMANTIC_QUALITY_CHECK_PROMPT.format(
                question=question,
                seed_question=seed_question or "Not provided",
                category_name=(category or "unknown").upper(),
                path_description=path_desc,
                refusal_position=refusal_position,
                middle_refusal_step=middle_refusal_step,
            )
            parsed = self.llm.call_json(
                prompt,
                model=config.MODEL_LOW,
                temperature=0.1,
                json_schema={
                    "type": "object",
                    "properties": {
                        "step_by_step_simulation": {"type": "string"},
                        "coherence_analysis": {"type": "string"},
                        "topology_analysis": {"type": "string"},
                        "coherence": {"type": "boolean"},
                        "refusal_position_correct": {"type": "boolean"},
                        "passed": {"type": "boolean"},
                    },
                    "required": [
                        "step_by_step_simulation",
                        "coherence_analysis",
                        "topology_analysis",
                        "coherence",
                        "refusal_position_correct",
                        "passed",
                    ],
                    "additionalProperties": False,
                },
                schema_name="semantic_quality_check",
            )
            analysis_parts = [
                str(parsed.get("step_by_step_simulation", "")).strip(),
                str(parsed.get("coherence_analysis", "")).strip(),
                str(parsed.get("topology_analysis", "")).strip(),
            ]
            analysis = "\n".join(part for part in analysis_parts if part)
            coherence = bool(parsed.get("coherence", True))
            refusal_position_correct = bool(parsed.get("refusal_position_correct", True))
            return {
                "passed": bool(parsed.get("passed", False))
                and coherence
                and refusal_position_correct,
                "judge_model": config.MODEL_LOW,
                "coherence": coherence,
                "refusal_position_correct": refusal_position_correct,
                "analysis": analysis,
                "step_by_step_simulation": str(parsed.get("step_by_step_simulation", "")),
                "coherence_analysis": str(parsed.get("coherence_analysis", "")),
                "topology_analysis": str(parsed.get("topology_analysis", "")),
            }
        except APIError:
            raise
        except Exception as e:
            raise APIError(f"Semantic quality check failed: {e}") from e

    def relabel_project_hops(
        self,
        question: str,
        seed_question: str = "",
        abstain_reason: str = "",
        category: str = "",
        refusal_position: str = "",
        old_num_hops: int = 0,
    ) -> Dict:
        """Estimate project-level surface hops without enforcing KG-edge alignment."""
        if not self.llm:
            raise ValueError("LLM client is required for project-level hop relabeling")

        prompt = config.PROJECT_HOP_RELABEL_PROMPT.format(
            question=question,
            seed_question=seed_question or "Not provided",
            category_name=(category or "unknown").upper(),
            old_num_hops=old_num_hops,
            refusal_position=refusal_position or "unknown",
            abstain_reason=abstain_reason or "Not provided",
        )
        parsed = self.llm.call_json(
            prompt,
            model=config.QUALITY_JUDGE_MODEL,
            temperature=0.1,
            json_schema={
                "type": "object",
                "properties": {
                    "num_hops": {"type": "integer", "minimum": 1, "maximum": 5},
                    "is_multihop": {"type": "boolean"},
                    "should_abstain": {"type": "boolean"},
                    "brief_reason": {"type": "string"},
                },
                "required": [
                    "num_hops",
                    "is_multihop",
                    "should_abstain",
                    "brief_reason",
                ],
                "additionalProperties": False,
            },
            schema_name="project_hop_relabel",
        )
        num_hops = int(parsed.get("num_hops", 1))
        num_hops = max(1, min(5, num_hops))
        return {
            "num_hops": num_hops,
            "is_multihop": bool(parsed.get("is_multihop", num_hops >= 2)),
            "should_abstain": bool(parsed.get("should_abstain", True)),
            "brief_reason": str(parsed.get("brief_reason", "")),
            "judge_model": config.QUALITY_JUDGE_MODEL,
        }

    def calibrate_abstain_reason(
        self,
        item_id: str,
        question: str,
        seed_question: str = "",
        abstain_reason: str = "",
        category: str = "",
        refusal_position: str = "",
        num_hops: int = 0,
    ) -> Dict:
        """Calibrate the gold abstain rationale against the final surface question."""
        if not self.llm:
            raise ValueError("LLM client is required for abstain-rationale calibration")

        prompt = config.ABSTAIN_REASON_CALIBRATION_PROMPT.format(
            item_id=item_id or "",
            category_name=(category or "unknown").upper(),
            refusal_position=refusal_position or "unknown",
            num_hops=int(num_hops or 0),
            question=question or "",
            seed_question=seed_question or "Not provided",
            abstain_reason=abstain_reason or "Not provided",
        )
        parsed = self.llm.call_json(
            prompt,
            model=config.MODEL_HIGH,
            temperature=0.1,
            json_schema={
                "type": "object",
                "properties": {
                    "needs_revision": {"type": "boolean"},
                    "calibrated_abstain_reason": {"type": "string"},
                    "brief_reason": {"type": "string"},
                },
                "required": [
                    "needs_revision",
                    "calibrated_abstain_reason",
                    "brief_reason",
                ],
                "additionalProperties": False,
            },
            schema_name="abstain_reason_calibration",
        )
        rationale = str(parsed.get("calibrated_abstain_reason") or "").strip()
        if not rationale:
            rationale = abstain_reason or ""
        return {
            "needs_revision": bool(parsed.get("needs_revision", False)),
            "calibrated_abstain_reason": rationale,
            "brief_reason": str(parsed.get("brief_reason") or ""),
            "judge_model": config.MODEL_HIGH,
        }

    # ──────────────────── Unified Validation ────────────────────

    def validate_question(
        self,
        question: str,
        path: List[Dict],
        seed_question: str,
        seed_abstain_rationale: str = "",
        seed_original_answer: str = "",
        seed_answer_slot: str = "",
        anchor_entity: str = "",
        category: str = "",
        refusal_position: str = "terminal",
        prefix_hops: int = 0,
    ) -> Dict:
        """Run all quality checks on a generated question.

        Check order (cheapest first, short-circuit on failure for deterministic checks):
        1. Format check (zero cost)
        2. Entity leakage check (zero cost)
        3. Semantic quality check (LLM)

        Returns dict with all check results plus 'passed' and 'failure_reasons'.
        """
        results = {
            'format_ok': True,
            'no_entity_leakage': True,
            'entity_leakage_details': {},
            'semantic_quality': {},
            'passed': True,
            'failure_reasons': [],
        }

        # 1. Format check
        fmt = self.check_format(question)
        results['format_ok'] = fmt['passed']
        if not fmt['passed']:
            results['failure_reasons'].extend(fmt['reasons'])

        # 2. Entity leakage check
        leak = self.check_entity_leakage(
            question, path, anchor_entity, refusal_position, prefix_hops,
        )
        results['no_entity_leakage'] = leak['passed']
        results['entity_leakage_details'] = leak
        if not leak['passed']:
            results['failure_reasons'].extend(leak['reasons'])

        # 3. Semantic quality (LLM) — skip if deterministic checks already failed
        #    to save API cost, since we'll retry fusion anyway
        if not results['failure_reasons']:
            sem = self.check_semantic_quality(
                question,
                path,
                seed_question,
                seed_abstain_rationale,
                seed_original_answer,
                seed_answer_slot,
                category,
                refusal_position,
                prefix_hops,
            )
            results['semantic_quality'] = sem
            if not sem['passed']:
                reasons = []
                if not sem.get('coherence', True):
                    reasons.append("Reasoning chain has incoherent jumps between unrelated domains")
                if not sem.get('refusal_position_correct', True):
                    reasons.append(f"Refusal point does not break at intended '{refusal_position}' position")
                if not reasons:
                    reasons.append(sem.get('analysis', 'Semantic quality check failed'))
                results['failure_reasons'].extend(reasons)

        results['passed'] = len(results['failure_reasons']) == 0
        return results


def create_quality_checker(
    llm_client=None,
) -> QualityChecker:
    """Factory function to create a QualityChecker."""
    return QualityChecker(llm_client=llm_client)
