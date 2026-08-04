"""Question records and lightweight filters for KILT-based query fusion."""

from typing import Dict, List, Optional
from dataclasses import dataclass

from .llm_client import LLMClient


@dataclass
class FusedQuestion:
    """Final fused multi-hop question."""
    # Identification
    question_id: str
    category: str
    seed_id: str

    # The fused question
    question: str
    answer: str  # The factual answer, or "ABSTAIN"
    # Source information
    seed_question: str
    path: List[Dict]  # Serialized path nodes
    num_hops: int

    # Metadata
    start_entity: str
    anchor_entity: str  # Wikipedia page title resolved from backward_anchor
    backward_anchor_name: str = ""  # Original entity name from seed's backward_anchor
    forward_bridge_name: str = ""   # Original entity name from seed's forward_bridge
    abstain_reason: Optional[str] = None

    # Quality metrics
    fusion_metadata: Dict = None

    def to_dict(self) -> Dict:
        return {
            "id": self.question_id,
            "category": self.category,
            "seed_id": self.seed_id,
            "question": self.question,
            "answer": self.answer,
            "abstain_reason": self.abstain_reason,
            "seed_question": self.seed_question,
            "path": self.path,
            "num_hops": self.num_hops,
            "start_entity": self.start_entity,
            "anchor_entity": self.anchor_entity,
            "backward_anchor_name": self.backward_anchor_name,
            "forward_bridge_name": self.forward_bridge_name,
            "fusion_metadata": self.fusion_metadata or {},
        }


class QualityFilter:
    """Filter fused questions based on quality criteria."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client or LLMClient()

    def filter(
        self,
        questions: List[FusedQuestion],
        min_length: int = 50,
        max_length: int = 800,
        require_abstain_answer: bool = True,
    ) -> List[FusedQuestion]:
        """Filter questions based on quality criteria.

        Args:
            questions: List of fused questions
            min_length: Minimum question length
            max_length: Maximum question length
            require_abstain_answer: Whether to require "ABSTAIN" in answer

        Returns:
            List of questions passing all filters
        """
        filtered = []

        for q in questions:
            # Length check
            if not (min_length <= len(q.question) <= max_length):
                continue

            # Must contain multi-hop indicators
            if not self._has_multi_hop_structure(q.question):
                continue

            # Answer should indicate abstention for refusal questions
            if require_abstain_answer:
                answer_lower = q.answer.lower()
                if "abstain" not in answer_lower and "cannot" not in answer_lower:
                    # Try to fix the answer
                    q.answer = "ABSTAIN"

            filtered.append(q)

        print(f"Quality filter: {len(questions)} -> {len(filtered)}")
        return filtered

    def _has_multi_hop_structure(self, question: str) -> bool:
        """Check if question appears to require multi-hop reasoning."""
        # Look for indicators of multi-hop reasoning
        indicators = [
            "who", "what", "where", "when", "which",
            "for", "of", "in", "from", "by",
        ]

        # Simple heuristic: question should be reasonably complex
        words = question.split()
        if len(words) < 10:
            return False

        # Should have some connecting words
        lower_q = question.lower()
        has_connector = any(
            f" {ind} " in lower_q or lower_q.startswith(f"{ind} ")
            for ind in indicators
        )

        return has_connector

    def deduplicate(self, questions: List[FusedQuestion]) -> List[FusedQuestion]:
        """Remove duplicate or near-duplicate questions.

        Two-level deduplication:
        1. Path-level: questions sharing the same entity path (QID sequence) are
           considered duplicates — only the first is kept. This prevents the same
           KG walk chain from producing multiple questions.
        2. Text-level: among questions with unique paths, remove near-duplicates
           that share the same first N characters (indicating rephrasings of the
           same prompt).
        """
        # --- Pass 1: path-level dedup (primary) ---
        seen_path = set()
        path_unique = []
        path_dupes = 0
        for q in questions:
            path_fp = tuple(step.get("qid") or step.get("entity") or step.get("title", "") for step in q.path) if q.path else ()
            if path_fp in seen_path:
                path_dupes += 1
                continue
            seen_path.add(path_fp)
            path_unique.append(q)

        # --- Pass 2: text near-dup (secondary, within path-unique set) ---
        text_prefix_len = 50
        seen_text = set()
        unique = []
        text_dupes = 0
        for q in path_unique:
            text_fp = q.question[:text_prefix_len].lower().strip()
            if text_fp in seen_text:
                text_dupes += 1
                continue
            seen_text.add(text_fp)
            unique.append(q)

        print(f"Deduplication: {len(questions)} -> {len(path_unique)} (path dupes: {path_dupes}) -> {len(unique)} (text dupes: {text_dupes})")
        return unique
