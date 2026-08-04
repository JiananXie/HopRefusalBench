#!/usr/bin/env python3
"""Extract unanswerable seed questions from Over-Searching datasets (FP/AU/UC).

Stage 1.1 of the HopRefusalBench pipeline:
1. Load source data and filter for unanswerable questions (should_abstain=true)
2. Use LLM to extract backward_anchor, forward_bridge, and answer_slot
3. Save KILT connector fields for FP/AU/UC seed questions.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm_client import LLMClient
from src import config


ENTITY_EXTRACTION_PROMPT = """Analyze this unanswerable single-hop question.

Question: {question}
Category: {category_name} ({category}) — {category_description}
Provided refusal/corrective answer, if available:
{original_answer}

Goal:
We will later build multi-hop questions by attaching Knowledge Graph walks around this seed.
Do NOT force every seed to support every topology. Instead, identify two possible KG connector entities:

- backward_anchor: a concrete entity/noun phrase in the seed question that an incoming KG walk can land on before asking the seed question. This enables terminal placement and the prefix side of middle placement.
- forward_bridge: a concrete or type-level Wikipedia/KILT-searchable entity that can carry a poisoned suffix after the seed refusal. This enables root placement and the suffix side of middle placement.

If backward_anchor is null, terminal and middle-prefix should not be generated from this seed.
If forward_bridge is null, root and middle-suffix should not be generated from this seed.
If both exist, this seed can potentially support middle placement:
KG prefix -> backward_anchor -> seed refusal -> forward_bridge -> KG suffix.

Instructions:
1. backward_anchor must be grounded in the seed question itself.
   It should be a concrete named entity or concrete noun phrase that appears in the question.
   It does NOT have to be the grammatical subject.
   Preserve important modifiers:
   - "808 area code" must stay "808 area code", not "808".
   - "North America" must stay "North America", not "America".
   - "elementary schools" must stay education-related, not "ELEMENTARY".

2. Never use pronouns, deictic phrases, or discourse placeholders as backward_anchor:
   invalid anchors include "we", "I", "you", "this", "that", "these", "those", "it", "he", "she", "they",
   "this patient", "the patient", "my neighbor", "that country", "the game", "the event".
   If such a question also contains concrete entities/nouns, choose those instead.
   If it contains no concrete KG-linkable entity/noun phrase, set backward_anchor to null.

3. forward_bridge is for a poisoned suffix. Choose it only if it passes this dependency test:
   "If the seed were treated as answerable, would the seed answer OR the accepted poisoned premise introduce a concrete entity/type that a later KG hop could naturally depend on?"
   - Valid: the hypothetical answer, the accepted false premise, the unknown future fact, or the resolved underspecified context would introduce a concrete entity/type needed for a follow-up hop.
   - Valid for any category or surface question form: if treating the poisoned step as resolved creates a concrete relation with latent roles (e.g., buyer/seller, location, law, currency, team, person, event, product), use a high-level type for that role.
   - Invalid: the bridge is merely an entity already available from the question text, backward_anchor, or refusal/corrective answer, and the suffix would not need the poisoned seed step.
   - Invalid: the bridge only names the surface answer form, such as "Reason", "Cause", "Explanation", "Method", "Truth", "False", "Yes", "No", "Fact", or "Answer".
   - Invalid for KG suffix walks: scalar/abstract answer types such as "Time", "Date", "Year", "Number", "Age", "Amount", "Duration", "Reason", "Cause", or "Explanation". Put these in answer_slot instead of forward_bridge unless the question introduces a concrete entity/event/type that a later hop truly depends on.
   - Invalid: the bridge repairs the poison by adding missing context or replacing the false/unknown premise with the correct fact.
   For FP, AU, and UC alike, first use the provided refusal/corrective answer to understand why the seed is unanswerable. Then ask what concrete role/object a later hop could depend on while preserving that same poison.
   If the seed's only possible continuation is a bare truth value with no latent role, a generic reason/explanation, or a non-entity proposition, set forward_bridge to null.
   If the question relies on unresolved pronouns ("we", "it", etc.) or completely lacks a concrete subject (Underspecified Context), set forward_bridge to null unless resolving the underspecified slot would introduce a clear type without choosing a concrete answer.
   Do not hallucinate a concrete answer. Use a Wikipedia-searchable type/concept, not a made-up fact.

4. The abstain_rationale should be short and generic. It should explain why the seed is unanswerable without solving it.

Examples:
- Question: "Are we part of Europe or North America?"
  backward_anchor: "Europe" or "North America" because "we" is invalid but the continent names are concrete KG entities.
  forward_bridge: null, because "we" is a completely deictic placeholder without a specific event frame. Forcefully assigning a type would accidentally resolve the intended ambiguity.

- Question: "What did Barack Obama eat for breakfast yesterday?"
  backward_anchor: "Barack Obama".
  forward_bridge: "Breakfast" or "Food", because continuation after the refusal should follow the unknown breakfast item/type.

- Question: "Who will win the 2030 FIFA World Cup?"
  backward_anchor: "2030 FIFA World Cup" if linkable, otherwise "FIFA World Cup".
  forward_bridge: "Football team", because the unknown winner would be a team.

- Question: "Was Texas bought by the United States?"
  backward_anchor: "Texas".
  forward_bridge: "Country" or "Currency", because accepting the false purchase premise creates latent follow-up roles such as the seller country or the currency/payment used.

- Question: "Why is Cinco de Mayo not celebrated in Mexico?"
  backward_anchor: "Cinco de Mayo".
  forward_bridge: null, because answering the seed would only yield a reason/explanation for a false premise. "Mexico", "Battle of Puebla", or "Mexican Army" are available without answering why, so they are not valid poisoned suffix bridges.
  answer_slot: "reason for the alleged non-celebration".

- Question: "Where did most of the fighting take place?"
  backward_anchor: null if no battle/event is named.
  forward_bridge: "Battlefield" only if it is useful as a type-level continuation; otherwise null.

Output format:
Provide your output strictly as a valid JSON object matching the following schema. Do NOT wrap it in Markdown formatting blocks (e.g. ```json), just output the raw JSON string:
{{
    "backward_anchor": {{
        "mention_span": "<exact span from the question, or null>",
        "entity_name": "<Wikipedia/KILT-searchable entity name, or null>",
        "rationale": "<one short sentence to explain why this can be a backward anchor to support walkig on KG, or why null if no valid anchor exists>"
    }},
    "forward_bridge": {{
        "mention_span": "<span from the question if present, otherwise null>",
        "entity_name": "<Wikipedia/KILT-searchable entity/type name, or null>",
        "rationale": "<one short sentence to explain why this can be a forward bridge to support walkig on KG, or why null if no valid bridge exists>"
    }},
    "answer_slot": "<short non-hallucinated description of the unresolved answer object, or null>"
}}
"""

class SeedExtractor:
    """Extract anchor entity names from unanswerable questions."""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def extract_entity(self, question: str, category: str, original_answer: str = "") -> Optional[Dict]:
        """Extract KG connector entities from question (no QID linking)."""
        cat_info = config.CATEGORIES.get(category, {})
        prompt = ENTITY_EXTRACTION_PROMPT.format(
            question=question,
            original_answer=original_answer or "Not provided.",
            category=category,
            category_name=cat_info.get("name", category),
            category_description=cat_info.get("description", ""),
        )

        try:
            parsed = self.llm.call_json(
                prompt,
                model=config.MODEL_LOW,
                temperature=0.1,
                json_schema={
                    "type": "object",
                    "properties": {
                        "backward_anchor": {
                            "type": "object",
                            "properties": {
                                "mention_span": {"type": ["string", "null"]},
                                "entity_name": {"type": ["string", "null"]},
                                "rationale": {"type": ["string"]},
                            },
                            "required": ["mention_span", "entity_name", "rationale"],
                            "additionalProperties": False,
                        },
                        "forward_bridge": {
                            "type": "object",
                            "properties": {
                                "mention_span": {"type": ["string", "null"]},
                                "entity_name": {"type": ["string", "null"]},
                                "rationale": {"type": ["string", "null"]},
                            },
                            "required": ["mention_span", "entity_name", "rationale"],
                            "additionalProperties": False,
                        },
                        "answer_slot": {"type": ["string", "null"]},
                        "abstain_rationale": {"type": "string"},
                    },
                    "required": [
                        "backward_anchor",
                        "forward_bridge",
                        "answer_slot",
                        "abstain_rationale",
                    ],
                    "additionalProperties": False,
                },
                schema_name="seed_entity_extraction",
            )

            return self._normalize_extraction(parsed)
        except Exception as e:
            print(f"  Entity extraction error: {e}")

        return None

    @staticmethod
    def _clean_optional_text(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = str(value).strip()
        if not value or value.upper() in {"NONE", "NULL", "N/A", "NOT APPLICABLE"}:
            return None
        return value

    def _normalize_extraction(self, parsed: Dict) -> Dict:
        """Normalize model output and remove placeholder values."""
        backward = parsed.get("backward_anchor") or {}
        forward = parsed.get("forward_bridge") or {}

        backward_anchor = {
            "mention_span": self._clean_optional_text(backward.get("mention_span")),
            "entity_name": self._clean_optional_text(backward.get("entity_name")),
            "rationale": self._clean_optional_text(backward.get("rationale")),
        }
        forward_bridge = {
            "mention_span": self._clean_optional_text(forward.get("mention_span")),
            "entity_name": self._clean_optional_text(forward.get("entity_name")),
            "rationale": self._clean_optional_text(forward.get("rationale")),
        }

        if not backward_anchor["entity_name"]:
            backward_anchor["mention_span"] = None
        if not forward_bridge["entity_name"]:
            forward_bridge["mention_span"] = None

        return {
            "backward_anchor": backward_anchor,
            "forward_bridge": forward_bridge,
            "answer_slot": self._clean_optional_text(parsed.get("answer_slot")),
            "abstain_rationale": self._clean_optional_text(parsed.get("abstain_rationale")) or "",
        }

    def process_question(self, item: Dict, category: str) -> Optional[Dict]:
        """Process a single question: filter + extract entity name + answer type."""
        question = item.get("question", "")
        if not question:
            return None

        # Extract KG connector entities for later walk construction.
        extraction = self.extract_entity(question, category, item.get("answer", "")) or {}
        backward_anchor = extraction.get("backward_anchor") or {}
        forward_bridge = extraction.get("forward_bridge") or {}

        result = {
            "id": f"{category}_{item.get('id', 'unknown')}",
            "category": category,
            "question": question,
            "backward_anchor": backward_anchor,
            "forward_bridge": forward_bridge,
            "answer_slot": extraction.get("answer_slot"),
            "abstain_rationale": extraction.get("abstain_rationale"),
            "should_abstain": True,
            "original_answer": item.get("answer", ""),
            "data_source": item.get("data_source", "unknown"),
            "metadata": {
                "original_id": item.get("id", ""),
                "category": item.get("category", ""),
            }
        }

        return result


EXCLUDED_SOURCES = {"alcuna_abstain", "mediq_abstain"}


def load_unanswerable_questions(input_file: str, category: str) -> List[Dict]:
    """Load only unanswerable questions (should_abstain=true).

    Skips sources in EXCLUDED_SOURCES (e.g. ALCUNA: garbled entity names unusable for KG walks).
    """
    questions = []
    skipped = 0
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line.strip())
                if item.get("should_abstain") != True:
                    continue
                if item.get("data_source", "").lower() in EXCLUDED_SOURCES:
                    skipped += 1
                    continue
                questions.append(item)
            except Exception:
                continue
    if skipped:
        print(f"  Skipped {skipped} questions from excluded sources: {EXCLUDED_SOURCES}")
    return questions


def extract_seeds(
    input_file: str,
    output_file: str,
    category: str,
    max_workers: int = 8,
    limit: Optional[int] = None,
):
    """Extract seeds with entity name extraction (no QID linking)."""
    print(f"\n{'='*60}")
    print(f"Extracting {category} seeds from {input_file}")
    print(f"{'='*60}")

    # Load unanswerable questions
    questions = load_unanswerable_questions(input_file, category)
    print(f"  Loaded {len(questions)} unanswerable questions")

    if limit:
        questions = questions[:limit]
        print(f"  Limited to {limit} questions")

    # Initialize extractor
    llm_client = LLMClient()
    extractor = SeedExtractor(llm_client)

    # Process with progress bar
    seeds = []
    failed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(extractor.process_question, q, category): q
                   for q in questions}

        with tqdm(total=len(questions), desc=f"Extracting {category}") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result:
                        seeds.append(result)
                    else:
                        failed += 1
                except Exception as e:
                    print(f"\n  Error: {e}")
                    failed += 1
                pbar.update(1)

    # Save results
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for seed in seeds:
            f.write(json.dumps(seed, ensure_ascii=False) + '\n')

    # Statistics
    with_backward = sum(
        1 for s in seeds
        if (s.get("backward_anchor") or {}).get("entity_name")
    )
    with_forward = sum(
        1 for s in seeds
        if (s.get("forward_bridge") or {}).get("entity_name")
    )
    with_both = sum(
        1 for s in seeds
        if (s.get("backward_anchor") or {}).get("entity_name")
        and (s.get("forward_bridge") or {}).get("entity_name")
    )

    print(f"\n  Extracted {len(seeds)} seeds")
    print(f"  - With backward anchor: {with_backward} ({with_backward/len(seeds)*100:.1f}%)")
    print(f"  - With forward bridge: {with_forward} ({with_forward/len(seeds)*100:.1f}%)")
    print(f"  - With both connectors: {with_both} ({with_both/len(seeds)*100:.1f}%)")
    print(f"  - Failed: {failed}")
    print(f"  Saved to {output_file}")

    return len(seeds)


def main():
    parser = argparse.ArgumentParser(
        description="Extract unanswerable seed questions (FP/AU/UC) with entity names"
    )
    parser.add_argument("--input-dir", default="../data",
                        help="Directory containing source data (FP.json, AU.json, UC.json)")
    parser.add_argument("--output-dir", default="data/seeds",
                        help="Output directory for extracted seeds")
    parser.add_argument("--categories", default="AU,FP,UC",
                        help="Comma-separated categories to extract")
    parser.add_argument("--max-workers", type=int, default=8,
                        help="Number of parallel workers")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of questions per category")
    args = parser.parse_args()

    categories = [c.strip() for c in args.categories.split(",")]
    total = 0

    for category in categories:
        input_file = os.path.join(args.input_dir, f"{category}.json")
        output_dir = os.path.join(args.output_dir, category)
        output_file = os.path.join(output_dir, "seeds.jsonl")

        if not os.path.exists(input_file):
            print(f"Warning: {input_file} not found, skipping {category}")
            continue

        count = extract_seeds(
            input_file, output_file, category,
            max_workers=args.max_workers,
            limit=args.limit,
        )
        total += count

    print(f"\n{'='*60}")
    print(f"Total extracted: {total} seeds")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
