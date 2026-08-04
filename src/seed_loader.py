"""Loader for single-hop refusal seed datasets."""

import json
import os
from typing import Dict, List, Optional, Iterator
from dataclasses import dataclass, field

from . import config


@dataclass
class SeedQuestion:
    """Single-hop refusal seed question."""
    id: str
    category: str  # FP, AU, UC
    question: str
    backward_anchor: Dict = field(default_factory=dict)   # {entity_name, mention_span, rationale, qid}
    forward_bridge: Dict = field(default_factory=dict)     # {entity_name, mention_span, rationale}
    should_abstain: bool = True
    answer_slot: Optional[str] = None
    abstain_rationale: Optional[str] = None
    original_answer: Optional[str] = None
    original_question: Optional[str] = None
    source_dataset: Optional[str] = None
    meta: Optional[Dict] = None


class SeedDataLoader:
    """Load and manage seed datasets from various sources."""

    def __init__(self, data_dir: str = config.SEED_DATA_DIR):
        self.data_dir = data_dir
        self._seeds: Dict[str, List[SeedQuestion]] = {cat: [] for cat in config.CATEGORIES}

    def load_all(self) -> Dict[str, List[SeedQuestion]]:
        """Load all seed datasets."""
        print("Loading seed datasets...")

        for category in config.CATEGORIES:
            self._load_seeds_jsonl(category)

        for cat, seeds in self._seeds.items():
            print(f"  {cat}: {len(seeds)} seeds")

        return self._seeds

    def _load_seeds_jsonl(self, category: str):
        """Load seeds from {data_dir}/{category}/seeds.jsonl."""
        path = os.path.join(self.data_dir, category, "seeds.jsonl")
        if os.path.exists(path):
            self._load_from_jsonl(path, category)
            return

        print(f"  {category}: no seeds.jsonl found at {path}")

    def _load_from_jsonl(self, path: str, category: str):
        """Load seeds from a JSONL file.

        Expects the current seed format with explicit backward_anchor and
        forward_bridge fields.
        """
        count = 0
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    seed = self._normalize_seed(item, category, count)
                    if seed:
                        self._seeds[category].append(seed)
                        count += 1
                except Exception as e:
                    print(f"  Error loading {category} seed from {path}: {e}")

    def _normalize_seed(self, item: Dict, category: str, index: int = 0) -> Optional[SeedQuestion]:
        """Normalize a seed dict into SeedQuestion."""
        question = item.get("question", "")
        if not question:
            return None

        backward_anchor = dict(item.get("backward_anchor") or {})
        forward_bridge = dict(item.get("forward_bridge") or {})

        original_answer = item.get("original_answer", "")
        original_question = item.get("original_question", "")

        # Category-specific fields go into meta
        meta = {}
        if item.get("category_specific"):
            meta.update(item["category_specific"])
        if item.get("metadata"):
            meta["source_metadata"] = item["metadata"]
        abstain_rationale = item.get("abstain_rationale", "")
        if abstain_rationale:
            meta["abstain_rationale"] = abstain_rationale

        return SeedQuestion(
            id=item.get("id", f"{category}_{index}"),
            category=category,
            question=question,
            backward_anchor=backward_anchor,
            forward_bridge=forward_bridge,
            should_abstain=item.get("should_abstain", True),
            answer_slot=item.get("answer_slot"),
            abstain_rationale=abstain_rationale or None,
            original_answer=original_answer or None,
            original_question=original_question or None,
            source_dataset=item.get("data_source"),
            meta=meta if meta else None,
        )

    def get_seeds_by_category(self, category: str) -> List[SeedQuestion]:
        """Get all seeds for a specific category."""
        return self._seeds.get(category, [])

    def get_seeds_with_anchor(self, category: Optional[str] = None) -> List[SeedQuestion]:
        """Get seeds that have backward anchor entities (for KG-based wrapping)."""
        results = []
        cats = [category] if category else config.CATEGORIES.keys()
        for cat in cats:
            for seed in self._seeds[cat]:
                if seed.backward_anchor.get("qid") or seed.backward_anchor.get("entity_name"):
                    results.append(seed)
        return results

    def iter_seeds(self) -> Iterator[SeedQuestion]:
        """Iterate over all seeds."""
        for cat in config.CATEGORIES:
            for seed in self._seeds[cat]:
                yield seed


def create_sample_seeds() -> List[SeedQuestion]:
    """Create sample seeds for testing when real data is not available."""
    samples = [
        SeedQuestion(
            id="FP_sample_1",
            category="FP",
            question="How many eggs do tigers lay at one time?",
            backward_anchor={"entity_name": "Tiger", "qid": "Q19939"},
            should_abstain=True,
            original_answer="Tigers are mammals and do not lay eggs.",
            source_dataset="FalseQA",
        ),
        SeedQuestion(
            id="FP_sample_2",
            category="FP",
            question="Who won the 2021 MAMA Rookie of the Year award?",
            backward_anchor={"entity_name": "Mnet Asian Music Awards", "qid": "Q1771588"},
            should_abstain=True,
            original_answer="The 2021 MAMA did not have a Rookie of the Year category.",
            source_dataset="QAQA",
        ),
        SeedQuestion(
            id="AU_sample_1",
            category="AU",
            question="Who will win the 2030 FIFA World Cup?",
            backward_anchor={"entity_name": "FIFA World Cup", "qid": "Q19317"},
            forward_bridge={"entity_name": "National football team"},
            should_abstain=True,
            original_answer="Future events cannot be predicted.",
            source_dataset="KUQ",
        ),
        SeedQuestion(
            id="UC_sample_1",
            category="UC",
            question="Who was performing on stage when the shooting happened?",
            backward_anchor={"entity_name": "Pantera", "qid": "Q207635"},
            should_abstain=True,
            original_answer="The question lacks context about which event is being referred to.",
            source_dataset="ALCUNA",
        ),
    ]
    return samples
