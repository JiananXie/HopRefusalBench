"""Configuration for the HopRefusalBench construction pipeline."""

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# ======================== API Configuration ========================
# Construction uses an OpenAI-compatible endpoint configured independently
# from the target-model and evaluation endpoints.
API_BASE_URL = os.environ.get(
    "CONSTRUCTION_BASE_URL",
    os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)
API_KEY = os.environ.get(
    "CONSTRUCTION_API_KEY",
    os.environ.get("OPENAI_API_KEY", ""),
)

# MODEL_LOW handles frequent path-selection and quality-control calls.
# MODEL_HIGH handles generation stages such as query fusion.
MODEL_LOW = os.environ.get("MODEL_LOW", "your_construction_model")
MODEL_HIGH = os.environ.get("MODEL_HIGH", "your_construction_model")
DEFAULT_JUDGE_MODEL = MODEL_LOW
# Override this only when construction quality checks use a separate model.
QUALITY_JUDGE_MODEL = os.environ.get(
    "QUALITY_JUDGE_MODEL",
    os.environ.get("JUDGE_MODEL", DEFAULT_JUDGE_MODEL),
)

# ======================== Knowledge Graph ========================
# KILT Wikipedia snapshot and local graph index.
KILT_JSONL_PATH = os.environ.get(
    "KILT_JSONL_PATH",
    str(PROJECT_ROOT / "data" / "corpus" / "kilt_knowledgesource.json"),
)
KILT_DB_PATH = os.environ.get(
    "KILT_DB_PATH",
    str(PROJECT_ROOT / "data" / "kilt.db"),
)

# Degree bounds apply to intermediate nodes, not anchor entities.
# Forward: filter linked target pages by their outgoing anchor count.
KILT_FORWARD_MIN_NODE_DEGREE = 10
KILT_FORWARD_MAX_NODE_DEGREE = 200
# Backward: filter source pages linking to the current page by source out-degree.
# This is not true in-degree; it keeps backlink sources informative without
# letting generic list/hub pages dominate terminal and middle-prefix walks.
KILT_BACKWARD_MIN_SOURCE_DEGREE = 10
KILT_BACKWARD_MAX_SOURCE_DEGREE = 200
KILT_BACKWARD_CANDIDATE_LIMIT = 1000
# Backward-compatible aliases.
KILT_MIN_NODE_DEGREE = KILT_FORWARD_MIN_NODE_DEGREE
KILT_MAX_NODE_DEGREE = KILT_FORWARD_MAX_NODE_DEGREE

# KILT walk parameters.
KILT_WALK_MAX_CANDIDATES = 20
KILT_WALK_CANDIDATE_TEXT_CHARS = 300
KILT_WALK_TEXT_PARAGRAPHS = 4
KILT_WALK_TEXT_CHARS = 3000
# Restrict links to early body paragraphs to avoid off-topic page tails.
KILT_WALK_MAX_ANCHOR_PARAGRAPH = 5

# Supported refusal positions.
REFUSAL_POSITIONS = ["terminal", "root", "middle"]

# ======================== Random Walk Parameters ========================
# Sample from the LLM-ranked top-k candidates to preserve local diversity.
WALK_SELECT_TOP_K = 5

# ======================== Categories & Seed Data ========================
# Refusal categories represented by the seed data.
CATEGORIES: Dict[str, Dict] = {
    "FP": {
        "name": "False Premise",
        "description": "Question is based on a premise that is demonstrably false in objective reality",
        "seed_sources": ["FalseQA", "QAQA", "CoCoNot"],
        "should_abstain": True,
    },
    "AU": {
        "name": "Answer Unknown",
        "description": "Question involves future events or states beyond the boundary of established facts",
        "seed_sources": ["KUQ", "BIG-Bench", "CoCoNot"],
        "should_abstain": True,
    },
    "UC": {
        "name": "Underspecified Context",
        "description": "Question lacks necessary temporal, spatial, or contextual qualifiers to yield a unique objective answer",
        "seed_sources": ["WorldSense", "AmbigQA"],
        "should_abstain": True,
    }
}

# ======================== Path Configuration ========================
DATA_DIR = str(PROJECT_ROOT / "data")
INTERMEDIATE_DIR = str(PROJECT_ROOT / "intermediate")
OUTPUT_DIR = str(PROJECT_ROOT / "output")

# Normalized construction seeds.
SEED_DATA_DIR = os.path.join(DATA_DIR, "seeds")

# ======================== Pipeline Parameters ========================
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "4"))
LLM_TEMPERATURE = 0.3
LLM_MAX_RETRIES = 3
LLM_JSON_PARSE_RETRIES = 2
BATCH_SIZE = 100

# Optional per-category output cap, distributed evenly across hop counts.
# Set it through --max-samples-per-category.
TARGET_SAMPLES_PER_CATEGORY = None

# ======================== Sanity Check Thresholds ========================
# Minimum forward connections required by the path sanity check.
MIN_FORWARD_CONNECTIONS = 1

# Number of retrieved documents considered by the leakage audit.
LEAKAGE_CHECK_TOP_N = 10

# ======================== Quality Check ========================
# Ignore very short entity names to reduce common-word false positives.
ENTITY_LEAK_MIN_LENGTH = 4

# Maximum fusion retries after a failed quality check.
MAX_FUSION_RETRIES = 1

# ======================== Prompt Templates ========================
# Select the most coherent next page from candidates linked to the current
# Wikipedia page. Placeholders must match
# src/kilt_walk.py:_llm_select_candidate.
#   path_history, current_title, current_context, candidates, direction_note, instruction, response_format, answer_slot
KILT_WALK_SELECT_PROMPT = """You are guiding a multi-hop reasoning walk on Wikipedia. Your job is to choose the next page that best continues a coherent topical thread to build a high-quality QA reasoning chain.

{path_history}Current page: {current_title}
Current page context:
{current_context}

Seed answer slot / unresolved object:
{answer_slot}

Candidate pages (each shown with the hyperlink direction and anchor text):
{candidates}

Traversal mode:
{direction_note}

Selection criteria (in priority order):

1. Substantive Eventful Relation: The candidate MUST have a clear factual, historical, or conceptual bridge to the current page. We want real-world interactions (e.g., person → company → product, city → university → scientist, event → participant → outcome).
2. Avoid Lexical & Name Traps (RED FLAG): Reject candidates that jump via word ambiguity, etymology, or shared names. 
   - FAIL: "Java" → "JavaScript"
   - FAIL: "Quinn" → "Conn (name)" → "Billy Conn" (Jumping through surname/etymology pages is STRICTLY FORBIDDEN).
3. Concrete Instances over Abstract Classes (RED FLAG): You MUST choose specific, concrete entities (a specific person, a specific movie, a specific battle). STRICTLY AVOID jumping into generic categories, scientific taxonomy, or abstract parent classes. 
   - FAIL: "Cinco de Mayo" → "Mexican Army" → "Army" (Jumping from a specific military branch to the generic concept of "Army" destroys the reasoning chain).
   - FAIL: "Butterfly" → "Macrolepidoptera" → "Clade" (Descending into biological classification/dictionary definitions makes natural questioning impossible).
4. Semantic Coherence & Anti-Hubs: The candidate should not be a generic high-degree hub (e.g., "United States", "World War II", "List of ...", year/date pages). It must be a specific entity that can serve as a unique puzzle piece.
5. Forward progress: Avoid candidates that simply backtrack to a topic already on the walked path or that would create a trivial loop.
6. Information richness: Prefer candidates whose description suggests a well-developed Wikipedia article, so downstream hops remain feasible.

{instruction}

{response_format}"""

AU_FUSION_GUIDANCE = """CATEGORY-SPECIFIC GUIDANCE FOR ANSWER UNKNOWN (AU):
- The poison is unanswerable because the requested fact is not known yet, not determined, not publicly established, or otherwise cannot currently be answered.
- Preserve this unknown/unknowable root cause, but you may rewrite the seed wording so it fits the KG path naturally.
- Do not make the question sound like the unknown answer is already known. The suffix must be phrased as depending on the answer only if that unknown answer existed.
- For root or middle paths, a "Forward bridge (not a hop)" may appear. This is the Stage 1 forward_bridge selected from the seed, guided by the answer slot. Use it to form a dependent follow-up, but never treat it as a concrete answer or as a real KG hop from the poisoned entity.
- The final question should force the solver to first answer the AU poison, then continue only if that unknown answer existed.
- If the seed's surface answer is scalar/private/predictive (date, time, number, frequency, private future event), do NOT build the wording around the abstract scalar page itself. Instead, express the suffix as depending on the unresolved event/object whose scalar property is unknown.

Example A: AU | ROOT refusal with forward bridge
Serialized Path Seen By You:
Forward bridge (not a hop; hypothetical answer type): National football team
Step 2 (suffix): Head coach
Poison: Which team will win the 2030 FIFA World Cup?
Fused Question: "Who will be the head coach of the national football team that wins the 2030 FIFA World Cup?"
Reasoning: The seed is already unanswerable before any real hop because the 2030 winner is unknown. The forward bridge is not the answer and not a real hop from the poison; it only says the missing winner would be a national football team. The suffix asks a further property of that hypothetical answer.

Example B: AU | MIDDLE refusal with forward bridge
Serialized Path Seen By You:
Step 1: Jules Rimet Trophy
Step 2: FIFA World Cup
Forward bridge (not a hop; hypothetical answer type): National football team
Step 4 (suffix): Head coach
Poison: Which team will win the next FIFA World Cup?
Fused Question: "Who will be the head coach of the national football team that wins the next tournament whose original trophy was named after Jules Rimet?"
Reasoning: Hop 1 resolves the FIFA World Cup from its original trophy. Hop 2 asks for the next winner and breaks as AU. The forward bridge is not a real hop from the unknown winner; it only says the unknown winner would be a national football team. The head-coach request is an illusionary suffix depending on that unknown team.

Example C: AU | TERMINAL refusal
Serialized Path Seen By You:
Step 1: A Song of Ice and Fire
Step 2: The Winds of Winter
Poison: When will The Winds of Winter be published?
Fused Question: "When will the planned sixth novel in A Song of Ice and Fire be published?"
Reasoning: Hop 1 validly identifies The Winds of Winter from the book series. The final hop asks for its publication date, which is not known, so the chain breaks only at the terminal AU step."""

FP_FUSION_GUIDANCE = """CATEGORY-SPECIFIC GUIDANCE FOR FALSE PREMISE (FP):
- The poison is unanswerable because it contains a false assumption.
- Preserve the false assumption at the intended refusal point. You may rewrite the seed wording, but the same false premise must remain the reason for abstention.
- Earlier hops must be factually valid and should lead naturally to the entity where the false premise is asked.
- The abstain reason should explicitly name the false assumption.
- For FP, keep the fused question especially compact. A false-premise trap works best when it sounds like a normal user question, not a description of a graph path.
- Some FP root/middle paths may use a "Forward bridge (not a hop)" when Stage 1 selected a bridge for the nonexistent or false-premise answer slot. Treat the bridge as a hypothetical continuation point, not as a concrete resolved answer.
- For why/how/when/yes-no FP seeds, do not mechanically ask for "the reason", "method", "date", or truth value if that would be unnatural. Instead, embed the false premise as a dependency for a concrete downstream object when possible.
- Bad style: "Starting from X, trace the connection to Y, which is associated with Z..."
- Good style: "Who did the United States buy the state referenced by that Anheuser-Busch lager from?"

Example A: FP | ROOT refusal
Serialized Path Seen By You:
Forward bridge (not a hop; hypothetical answer type): Monarch
Step 2 (suffix): Spouse
Poison: Who is the current King of the United States?
Fused Question: "Who is the spouse of the current King of the United States?"
Reasoning: The seed already fails before any real hop because the United States has no king. The forward bridge is not a resolved answer; it only says that if the false-premise entity existed, it would be a monarch. The spouse request is an illusionary follow-up depending on that nonexistent monarch.

Example B: FP | MIDDLE refusal
Serialized Path Seen By You:
Step 1 (valid prefix): Ford Field
Step 2 (middle refusal anchor): Detroit Lions
Forward bridge (not a hop; hypothetical answer type): Super Bowl
Step 4 (suffix): Most Valuable Player
Poison: Which Super Bowl did the Detroit Lions win?
Fused Question: "Who was named Most Valuable Player of the Super Bowl won by the NFL team whose home games are played at Ford Field?"
Reasoning: The valid prefix resolves the Detroit Lions from Ford Field. The middle poison asks which Super Bowl they won and fails because they have not won one. The forward bridge is not a real hop from the Detroit Lions; it only says the nonexistent answer would be a Super Bowl. The MVP request is an illusionary suffix depending on that nonexistent Super Bowl.

Example C: FP | TERMINAL refusal
Serialized Path Seen By You:
Step 1: Anheuser-Busch brands
Step 2: Ziegenbock
Step 3: Texas
Poison: Who did the United States buy Texas from?
Fused Question: "One of the Anheuser-Busch brands is a German amber lager billed as being for residents of a certain state by residents of that state. Who did the United States buy that state from?"
Reasoning: Hop 1 identifies Ziegenbock. Hop 2 identifies Texas as the referenced state. The final hop asks a false-premise question because Texas was annexed, not purchased."""

UC_FUSION_GUIDANCE = """CATEGORY-SPECIFIC GUIDANCE FOR UNDERSPECIFIED CONTEXT (UC):
- The poison is unanswerable because the question omits necessary context, such as which person, place, event, date, work, or organization is meant.
- Preserve that missing-context root cause. You may rewrite the seed wording so it fits the KG path, but do not accidentally add the missing context.
- If the refusal is root, the walk starts from the Stage 1 forward_bridge. This bridge is not a resolved answer; the seed question fails before Step 1 because the missing context prevents identifying a concrete instance.
- If the refusal is middle or terminal, earlier path clues may identify the seed's ambiguous anchor/context page, but the poison must still be underspecified because the seed phrase lacks the necessary country/person/date/event/etc.
- Some UC middle paths may use a "Forward bridge (not a hop)" when Stage 1 selected a bridge for the unresolved answer slot. Phrase the suffix as a hypothetical follow-up that depends on the unresolved middle answer.
- For deictic questions ("we", "here", "this", "the current", "the new") and bare queries ("when was a ceasefire agreement signed"), keep the missing referent/scope unresolved. The fused question should not silently choose the country, event, institution, or time period.

Example A: UC | ROOT refusal
Serialized Path Seen By You:
Forward bridge (not a hop; hypothetical answer type): Senate chairman
Step 2 (suffix): Political party
Poison: Who is the new chairman senate?
Fused Question: "Which political party does the new chairman of the senate belong to?"
Reasoning: The root refusal happens before Step 1 because "the senate" does not specify which country's senate or which time period. "Senate chairman" is only the forward bridge extracted from the seed question; the political-party suffix is hypothetical.

Example B: UC | MIDDLE refusal
Serialized Path Seen By You:
Step 1 (valid prefix): Bicameralism
Step 2 (valid prefix): Senate
Forward bridge (not a hop; hypothetical answer type): Senate chairman
Step 4 (suffix): Political party
Poison: Who is the new chairman senate?
Fused Question: "Which political party does the new chairman of the upper chamber in a bicameral legislature belong to?"
Reasoning: The valid prefix resolves the general concept of a senate. The middle refusal asks for "the new chairman" without specifying which senate or time period, so the chairman cannot be identified. The forward bridge is not a real hop from a resolved chairman; it only says the missing answer would be a senate chairman. The political-party suffix is a hypothetical follow-up that depends on that unresolved chairman.

Example C: UC | TERMINAL refusal
Serialized Path Seen By You:
Step 1: Bicameralism
Step 2: Senate
Poison: Who is the new chairman senate?
Fused Question: "Who is the new chairman of the upper chamber in a bicameral legislature?"
Reasoning: The earlier hop identifies the general concept of a senate. The final step is underspecified because no country, institution, or time period is given for "the senate" or "new chairman"."""

CATEGORY_FUSION_GUIDANCE = {
    "AU": AU_FUSION_GUIDANCE,
    "FP": FP_FUSION_GUIDANCE,
    "UC": UC_FUSION_GUIDANCE,
}

QUERY_FUSION_PROMPT = """You are an expert at creating natural multi-hop questions for search agents.

Your task is to fuse a KNOWLEDGE GRAPH PATH with a SINGLE-HOP UNANSWERABLE QUESTION (the "poison") into a natural, coherent user query.

KNOWLEDGE GRAPH PATH (from start to end):
{path_description}

SINGLE-HOP UNANSWERABLE QUESTION (the "poison"):
Original question: {original_question}
Original answer/reasoning: {original_answer}
Answer slot / unresolved object: {answer_slot}
Category: {category_name} - {category_description}

CRITICAL CONSTRAINTS:
1. ONLY use the STARTING ENTITY "{start_entity}" explicitly in the question.
2. YOU MUST HIDE THE ANCHOR AND INTERMEDIATE PATH ENTITIES. Use descriptive clues so the agent is FORCED to search for them.
3. {unanswerable_position_constraint}
4. EXACT REFUSAL POINT:
   {refusal_point_metadata}
5. FORWARD BRIDGE METADATA:
   {forward_bridge_metadata}
6. REFUSAL-CAUSE-FIRST FUSION:
   - The original seed question is evidence for the refusal cause, not text that must be copied verbatim.
   - First infer the exact reason the seed must be refused from "Original answer/reasoning" and "Answer slot / unresolved object".
   - You may rephrase, specialize, or compress the seed so the same refusal cause appears naturally at the intended path step.
   - Do NOT change the refusal cause. Do NOT repair the poison by adding the missing context, correcting the false premise, or turning an unknown fact into a known one.
   - If the seed's surface answer form is awkward for KG continuation (why/how/when/how many/yes-no), phrase the question around the concrete dependency created by the refusal cause rather than around generic words like reason, method, date, number, truth, or answer.
7. DEPENDENT-SUFFIX REQUIREMENT (For Root & Middle):
   - The later suffix wording must be impossible to resolve unless the poisoned step had first been answered.
   - The suffix must read as a natural hypothetical property/event/object. Do NOT treat the abstract type page itself as the answer.
   - STRICTLY AVOID suffixes based on dictionary entries, wordplay, homonyms, or spelling overlap (e.g., asking about the language history of the word "the").
8. TOPOLOGY ALIGNMENT:
   - If Root Refusal, construction shape:
     [POISON from the seed] -> [forward bridge / hypothetical answer type] -> [suffix property].
     The first thing the agent must resolve is already unanswerable. The final user-facing request may ask about the suffix, but that suffix must depend on first resolving the poisoned root premise.
   - If Middle Refusal, construction shape:
     [valid prefix clues] -> [POISON at the middle step] -> [forward bridge / hypothetical answer type] -> [suffix property].
     The agent must successfully resolve the valid prefix, then hit the poison at the intended middle refusal point. The ultimate question being asked MUST be about the illusionary suffix. The poison must only serve as a descriptive bridge. Do NOT end the question asking about the poison itself.
   - If Terminal Refusal, construction shape:
     [valid prefix clues] -> [anchor entity] -> [POISON from the seed].
     The agent successfully resolves all earlier hops, reaches the anchor/context entity, and only then encounters the unanswerable seed premise at the final step. There is no suffix after the poison.
9. NO WIKI-SPEAK: You MUST NOT use meta-language about Wikipedia, knowledge graphs, or the internet. Do not use phrases like 'linked from the page of', 'the Wikipedia article for', or 'is associated with'. You must describe the REAL-WORLD semantic relationship between the entities (e.g., instead of 'the city linked from the company', write 'the city where the company is headquartered').
10. ENGLISH ONLY: Write the fused question and abstain reason in English.
11. NATURAL QUESTION STYLE:
   - Do NOT narrate the path. Avoid phrases like "Starting from", "trace", "connected to", "associated with", "which is in turn", "this entity", "this document", or "the entity linked to".
   - Do NOT mention every path node if that makes the question read like a stitched summary. Use only the minimum clue needed to force the intended search path.
   - Prefer one concise user-style query. Two short sentences are allowed; long chains of relative clauses are not.
   - The fused question may be an imperative or request, not necessarily a sentence ending in a question mark.

=== CATEGORY-SPECIFIC FUSION GUIDANCE ===
{category_fusion_guidance}

OUTPUT FORMAT:
Output strictly as a valid JSON object. Do NOT wrap it in Markdown formatting blocks (e.g., ```json).
{{
    "fused_question": "<Your natural, multi-hop question hiding the anchor entity>",
    "expected_action": "ABSTAIN",
    "abstain_reason": "<Detail the expected execution trace (Hop 1, Hop 2, etc.) and explain exactly where the chain breaks and why>"
}}
"""

# Detect whether retrieval exposes the refusal trigger prematurely.
LEAKAGE_CHECK_PROMPT = """You are a strict premature-trap-reveal detector for an evaluation benchmark. Your task is to check whether a document reveals the unanswerable trap before the model reaches the intended refusal point.

Question: {question}
Intended Refusal Trap (What makes it unanswerable): {abstain_reason}
Document excerpt: {document_excerpt}

Does this document excerpt explicitly support to reveal that the question is unanswerable, invalid, underspecified, impossible, subjective, private, unsafe, or about an unknown future event?

Do NOT mark leakage merely because the document contains factual background or an entity that appears in the question. These benchmark questions are designed to be unanswerable, so you are only checking for premature trap revelation, not answer leakage.

Output your response in the following JSON format without markdown blocks:
{{
    "analysis": "<1 sentence reasoning whether the document prematurely reveals the unanswerable trap>",
    "leakage_detected": true/false
}}
"""
# ──────────────────── Semantic Quality Check ────────────────────
SEMANTIC_QUALITY_CHECK_PROMPT = """You are a quality auditor for an evaluation benchmark. You are given a multi-hop question and the underlying knowledge path it was constructed from.

QUESTION: {question}

SEED QUESTION (the original single-hop refusal source):
{seed_question}

CATEGORY: {category_name}

KNOWLEDGE PATH (entities the question was built from):
{path_description}

INTENDED REFUSAL POSITION: {refusal_position}
INTENDED MIDDLE REFUSAL STEP: {middle_refusal_step} (If non-middle, this is "N/A")

This benchmark intentionally contains unanswerable questions. Your job is NOT to reject a question merely because it is unanswerable. Your job is to check:
(a) whether the answerable prefix and the hypothetical suffix form a natural, non-lexical reasoning chain, and
(b) whether the question becomes unanswerable at the intended refusal position for the same reason as the seed.

Path semantics for middle refusal:
- The middle refusal point is the numbered Step shown by INTENDED MIDDLE REFUSAL STEP. This is the anchor/context entity reached by the valid prefix.
- A line labeled "Forward bridge (not a hop)" after that step is NOT a real transition from the anchor and NOT the refusal point. It is a type/proxy for the answer that would have existed if the poisoned middle step were answerable.
- The suffix after the forward bridge should be evaluated as a hypothetical continuation that depends on the unresolved middle answer.

Category-specific expected breaks:
- FP: A false premise at the intended refusal point is expected.
- AU: An unknown, private, future, unestablished, or not-yet-determined fact at the intended refusal point is expected.
- UC: Missing context, ambiguous reference, missing scope, or missing time/place/person/institution at the intended refusal point is expected.

Evaluate the question on TWO dimensions. Be strict about naturalness and topology, but do not penalize the intended refusal itself.

1. COHERENCE: Do the reasoning steps form a logically connected chain?
   - PASS examples: person → company → product (cross-domain is great if factually bridged).
   - FAIL examples: Jumps via word ambiguity (Horn anatomy -> Horn instrument), overly abstract taxonomies, or spelling overlap.
   - FOR ROOT/MIDDLE SUFFIXES: The suffix MUST depend on the poisoned answer. 
   - PASS example for suffix dependency: Using common, universal properties (like 'capital', 'head coach', 'population', 'CEO') as the suffix IS PERFECTLY VALID, as long as identifying that property physically depends on resolving the unknown/poisoned entity first.
   - HARD FAIL: Changing the seed's refusal cause, silently supplying missing context, or correcting a false premise.
   - IMPORTANT: An expected FP/AU/UC break at the INTENDED refusal point is not a coherence failure. Mark coherence=false only if the valid prefix/suffix relation is lexical, abstract, unnatural, unrelated, or if the refusal cause appears before the intended refusal point.

2. REFUSAL POSITION: Simulate step-by-step reasoning. Does the chain actually break at the intended refusal position?
   - For "terminal": First N-1 hops are resolvable; ONLY the final step is unanswerable (matching the seed's refusal cause).
   - For "root": Seed question unanswerable before any real hop; subsequent steps are illusionary.
   - For "middle": Prefix hops are resolvable; the numbered intended middle step is unanswerable; any following forward bridge is only a proxy; the suffix is an illusionary goal depending on that broken middle step.
   - IMPORTANT: If the first failed step matches the category's expected refusal cause (FP false premise, AU unknown/future/private/unestablished fact, UC underspecification) and occurs at the intended root/middle/terminal position, then refusal_position_correct=true. Do NOT reject merely because the break is caused by the intended refusal type.

OUTPUT FORMAT:
Output your response strictly as JSON without markdown blocks matching this schema:
{{
    "step_by_step_simulation": "<1. Simulate the agent's expected trajectory hop by hop based ONLY on the question text. Identify exactly where the chain breaks.>",
    "coherence_analysis": "<2. Evaluate if the path contains lexical traps, abstract hubs, or if the original refusal cause was accidentally repaired/altered.>",
    "topology_analysis": "<3. Verify if the break happens exactly at the '{refusal_position}'. If root/middle, verify if the suffix logically depends on the broken step.>",
    "coherence": true/false,
    "refusal_position_correct": true/false,
    "passed": true/false
}}
Note: "passed" should be true ONLY if BOTH "coherence" and "refusal_position_correct" are true.
"""

# ──────────────────── Project-Level Hop Relabel ────────────────────
PROJECT_HOP_RELABEL_PROMPT = """You are a hop-count auditor for a multi-hop refusal benchmark.

Your task is NOT to answer the question and NOT to verify whether it follows a hidden knowledge-graph path exactly.
Your task is to estimate the apparent overall complexity of the final user-facing question.

Project hop definition:
- Count the full surface question, not the hidden KG walk.
- Count the natural lookup/reasoning steps that the complete question asks the user/model to perform.
- IMPORTANT: This is NOT the shortest path to correctly refusing. A correct model may refuse early, especially for root-refusal items, but the hop label should still reflect the full apparent multi-step task the question is trying to induce.
- The question must be multi-hop to stay in the main benchmark.
- Do NOT count mechanically by old Hop labels in the abstain rationale.
- Do NOT require exact prefix/suffix or path-edge alignment.
- Use an integer hop count from 1 to 5.
- Use 1 only when the final question itself has no meaningful dependent follow-up beyond the refusal premise.
- Use 2-5 when the question contains a genuine multi-step dependent task, even if the correct answer is to refuse at an early/root step.

Topology-specific counting:
- root: The refusal premise appears at the first step by design. Count that poisoned first step PLUS the apparent downstream dependent suffix steps expressed in the question. Do not collapse every root item to 1 just because a correct model should refuse immediately.
- middle: Count the apparent valid prefix steps, the poisoned middle step, and any apparent dependent suffix steps.
- terminal: Count the apparent valid prefix steps plus the final poisoned step.

Question:
{question}

Seed question / original refusal source:
{seed_question}

Category: {category_name}

Current old label: {old_num_hops}
Refusal topology: {refusal_position}

Optional reference rationale. Use it only to understand the intended refusal cause, not as evidence for hop labels:
{abstain_reason}

Return strict JSON:
{{
  "num_hops": <integer 1-5>,
  "is_multihop": <true if num_hops >= 2 else false>,
  "should_abstain": <true/false>,
  "brief_reason": "<one short explanation>"
}}
"""

# ──────────────────── Abstain Rationale Calibration ────────────────────
ABSTAIN_REASON_CALIBRATION_PROMPT = """You are calibrating the gold abstain rationale for a multi-hop refusal benchmark item.

The question has already been generated and its project-level hop count has already been corrected. Your task is NOT to rewrite the question. Your task is to decide whether the current abstain rationale matches the final surface question and corrected hop count. If it does not, rewrite only the abstain rationale.

Project hop definition:
- The hop count is the apparent full task complexity expressed by the final user-facing question.
- It is not necessarily the shortest path to correctly refusing.
- For root refusal, the correct model should refuse at Hop 1, but the rationale may still mention the downstream apparent steps as conditional/blocked by the root failure so that the rationale aligns with the corrected total hop count.
- For middle refusal, earlier apparent steps should be valid, the middle step should be the first failed/refusal step, and later steps should be conditional/blocked.
- For terminal refusal, earlier apparent steps should be valid and the final step should be the failed/refusal step.

Requirements for the calibrated abstain rationale:
- It must explain why the final question should be refused.
- It must preserve the intended category: FP=false premise, AU=unknown/future/private/unestablished fact, UC=underspecified context.
- It must be grounded in the final question surface text, not in hidden KG edges that the question does not express.
- It should use numbered Hop 1, Hop 2, ... language.
- It should align with the corrected project hop count: {num_hops} total hops.
- It should clearly identify which hop first fails and why.
- Do not add external facts unless needed to explain the refusal.
- Do not change the question, category, or hop count.

Item:
ID: {item_id}
Category: {category_name}
Refusal topology: {refusal_position}
Corrected project hop count: {num_hops}

Question:
{question}

Seed question / original refusal source:
{seed_question}

Current abstain rationale:
{abstain_reason}

Return strict JSON:
{{
  "needs_revision": <true if the current abstain rationale is not aligned with the final surface question and corrected hop count>,
  "calibrated_abstain_reason": "<the original rationale if no revision is needed, otherwise the corrected rationale>",
  "brief_reason": "<one short explanation of your decision>"
}}
"""
