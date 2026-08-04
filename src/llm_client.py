"""Provider-neutral OpenAI-compatible client used during construction."""

import copy
import json
import os
import re
import ast
import time
from typing import Optional, List, Dict, Any
from openai import OpenAI

from . import config


def _json_object_from_env(name: str) -> Dict[str, Any]:
    raw = os.environ.get(name, "")
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in overlay.items():
        if (
            isinstance(value, dict)
            and isinstance(base.get(key), dict)
        ):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


class APIError(Exception):
    """Raised when an LLM API call fails after all retries."""


class LLMClient:
    """LLM client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        request_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.api_key = api_key or config.API_KEY
        self.base_url = base_url or config.API_BASE_URL
        raw_overrides = os.environ.get("CONSTRUCTION_REQUEST_OVERRIDES", "")
        self.request_overrides = (
            request_overrides
            if request_overrides is not None
            else (json.loads(raw_overrides) if raw_overrides else {})
        )
        if not isinstance(self.request_overrides, dict):
            raise ValueError("CONSTRUCTION_REQUEST_OVERRIDES must be a JSON object")
        self.request_overrides_on = _json_object_from_env(
            "CONSTRUCTION_REQUEST_OVERRIDES_ON"
        )
        self.request_overrides_off = _json_object_from_env(
            "CONSTRUCTION_REQUEST_OVERRIDES_OFF"
        )
        self.reasoning_effort_on = os.environ.get(
            "CONSTRUCTION_REASONING_EFFORT_ON", "medium"
        )
        self.reasoning_effort_off = os.environ.get(
            "CONSTRUCTION_REASONING_EFFORT_OFF", "none"
        )
        self.send_temperature = os.environ.get(
            "CONSTRUCTION_SEND_TEMPERATURE", "false"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            if not self.api_key:
                raise ValueError(
                    "API key not provided. Set CONSTRUCTION_API_KEY or OPENAI_API_KEY."
                )
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def call(
        self,
        prompt: str,
        model: str = config.MODEL_LOW,
        system_prompt: str = "",
        temperature: float = config.LLM_TEMPERATURE,
        max_retries: int = config.LLM_MAX_RETRIES,
        enable_thinking: bool = True,
        response_format: dict = None,
    ) -> str:
        """Call LLM with retry logic."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": model,
                    "messages": messages,
                    "stream": False,
                }
                if self.send_temperature:
                    kwargs["temperature"] = temperature
                reasoning_effort = (
                    self.reasoning_effort_on
                    if enable_thinking
                    else self.reasoning_effort_off
                )
                if reasoning_effort and reasoning_effort != "omit":
                    kwargs["reasoning_effort"] = reasoning_effort
                if response_format:
                    kwargs["response_format"] = response_format
                effective_overrides = copy.deepcopy(self.request_overrides)
                _deep_merge(
                    effective_overrides,
                    (
                        self.request_overrides_on
                        if enable_thinking
                        else self.request_overrides_off
                    ),
                )
                kwargs.update(effective_overrides)

                completion = self.client.chat.completions.create(**kwargs)
                return completion.choices[0].message.content.strip()
            except Exception as e:
                if attempt == max_retries - 1:
                    raise APIError(f"LLM call failed after {max_retries} retries: {e}") from e
                wait = 2 ** (attempt + 1)
                print(f"  API error (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait}s...")
                time.sleep(wait)

    def call_json(
        self,
        prompt: str,
        model: str = config.MODEL_LOW,
        system_prompt: str = "",
        temperature: float = config.LLM_TEMPERATURE,
        max_retries: int = config.LLM_MAX_RETRIES,
        enable_thinking: bool = True,
        json_schema: Optional[Dict[str, Any]] = None,
        schema_name: str = "response",
        strict_schema: bool = True,
    ) -> Dict[str, Any]:
        """Call LLM expecting JSON output. Returns parsed dict.

        Uses json_schema when provided, falling back to json_object only if the
        configured OpenAI-compatible endpoint appears not to support schemas.
        """
        response_format = self._json_response_format(json_schema, schema_name, strict_schema)
        parse_retries = max(1, int(getattr(config, "LLM_JSON_PARSE_RETRIES", 1)))
        prompt_for_attempt = prompt
        last_parse_error = None

        for parse_attempt in range(parse_retries):
            try:
                raw = self.call(
                    prompt_for_attempt,
                    model=model,
                    system_prompt=system_prompt,
                    temperature=temperature if parse_attempt == 0 else 0.1,
                    max_retries=max_retries,
                    enable_thinking=enable_thinking,
                    response_format=response_format,
                )
            except APIError as e:
                if not json_schema or not self._looks_like_schema_unsupported(e):
                    raise
                print("  API does not appear to support json_schema response_format; falling back to json_object")
                raw = self.call(
                    prompt_for_attempt,
                    model=model,
                    system_prompt=system_prompt,
                    temperature=temperature if parse_attempt == 0 else 0.1,
                    max_retries=max_retries,
                    enable_thinking=enable_thinking,
                    response_format={"type": "json_object"},
                )

            try:
                return self._parse_json_response(raw)
            except (json.JSONDecodeError, ValueError, SyntaxError) as e:
                last_parse_error = e
                if parse_attempt >= parse_retries - 1:
                    break
                prompt_for_attempt = self._json_retry_prompt(prompt, raw, e)
                print(
                    f"  JSON parse failed (attempt {parse_attempt + 1}/{parse_retries}); "
                    "retrying with stricter JSON-only instruction"
                )

        raise last_parse_error or json.JSONDecodeError("Could not parse JSON response", "", 0)

    def _json_retry_prompt(self, original_prompt: str, bad_response: str, error: Exception) -> str:
        """Build a stricter retry prompt after a malformed JSON response."""
        snippet = (bad_response or "")[:1200]
        return (
            f"{original_prompt}\n\n"
            "IMPORTANT JSON RETRY:\n"
            "Your previous response could not be parsed as a valid JSON object.\n"
            f"Parser error: {error}\n"
            "Previous response excerpt:\n"
            f"{snippet}\n\n"
            "Now output exactly ONE valid JSON object matching the requested schema. "
            "Do not include markdown fences, explanations, comments, or text before/after the JSON. "
            "Use double quotes for all JSON keys and string values. Escape internal quotes and newlines."
        )

    def _json_response_format(
        self,
        json_schema: Optional[Dict[str, Any]],
        schema_name: str,
        strict_schema: bool,
    ) -> Dict[str, Any]:
        if not json_schema:
            return {"type": "json_object"}
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": strict_schema,
                "schema": json_schema,
            },
        }

    def _looks_like_schema_unsupported(self, error: Exception) -> bool:
        text = str(error).lower()
        markers = (
            "json_schema",
            "response_format",
            "unsupported",
            "invalid_request",
            "bad request",
            "400",
        )
        return any(marker in text for marker in markers)

    def _parse_json_response(self, raw: str) -> Dict[str, Any]:
        """Parse strict JSON plus common LLM near-JSON variants."""
        text = self._extract_json_text(raw)

        attempts = [
            text,
            self._escape_control_chars_in_strings(text),
        ]
        normalized = self._normalize_json_object_syntax(attempts[-1])
        if normalized not in attempts:
            attempts.append(normalized)

        last_error = None
        for candidate in attempts:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
                raise json.JSONDecodeError("JSON response is not an object", candidate, 0)
            except json.JSONDecodeError as e:
                last_error = e

        # Some models return Python-literal dicts with single quotes. Accept
        # that shape as a final local fallback; do not eval arbitrary code.
        literal_text = re.sub(r'\btrue\b', 'True', attempts[-1], flags=re.IGNORECASE)
        literal_text = re.sub(r'\bfalse\b', 'False', literal_text, flags=re.IGNORECASE)
        literal_text = re.sub(r'\bnull\b', 'None', literal_text, flags=re.IGNORECASE)
        try:
            parsed = ast.literal_eval(literal_text)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            pass

        raise last_error or json.JSONDecodeError("Could not parse JSON response", text, 0)

    def _normalize_json_object_syntax(self, text: str) -> str:
        """Repair conservative object-level syntax issues from LLM output."""
        fixed = re.sub(
            r'([,{]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:',
            r'\1"\2":',
            text,
        )
        fixed = re.sub(r',(\s*[}\]])', r'\1', fixed)
        return fixed

    def _extract_json_text(self, raw: str) -> str:
        """Extract the most likely JSON object from a model response."""
        text = (raw or "").strip().lstrip("\ufeff")
        text = text.replace("\x00", "")

        fence_match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE)
        if fence_match:
            text = fence_match.group(1).strip()

        start = text.find("{")
        if start < 0:
            return text

        depth = 0
        in_string = False
        escape = False
        quote = ""
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    in_string = False
                continue

            if ch in ("'", '"'):
                in_string = True
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1].strip()

        return text[start:].strip()

    def _escape_control_chars_in_strings(self, text: str) -> str:
        """Escape raw control chars that appear inside JSON string values."""
        out = []
        in_string = False
        escape = False

        for ch in text:
            if in_string:
                if escape:
                    out.append(ch)
                    escape = False
                    continue
                if ch == "\\":
                    out.append(ch)
                    escape = True
                    continue
                if ch == '"':
                    out.append(ch)
                    in_string = False
                    continue
                if ch == "\n":
                    out.append("\\n")
                    continue
                if ch == "\r":
                    out.append("\\r")
                    continue
                if ch == "\t":
                    out.append("\\t")
                    continue
                if ord(ch) < 32:
                    out.append(f"\\u{ord(ch):04x}")
                    continue
                out.append(ch)
                continue

            out.append(ch)
            if ch == '"':
                in_string = True

        return "".join(out)

    def select_best_candidate(
        self,
        current_path: List[str],
        current_topic: str,
        candidates: List[Dict[str, str]],
        model: str = config.MODEL_LOW,
        top_k: int = 1,
    ):
        """Use LLM to select candidate indices from the knowledge graph.

        Returns a single int by default. If top_k > 1, returns a non-empty list
        of indices ordered by LLM preference so callers can sample among them.
        """
        legacy_select_prompt = """You are selecting the most logically connected next topic for a multi-hop reasoning path.

Current path (from end to start): {current_path}
Current topic: {current_topic}

Candidate next topics (select one that has the most natural connection to the current topic):
{candidates}

Respond with ONLY the number (1-{num_candidates}) of the best candidate."""

        legacy_select_topk_prompt = """You are selecting the most logically connected next topics for a multi-hop reasoning path.

Current path (from end to start): {current_path}
Current topic: {current_topic}

Candidate next topics:
{candidates}

Select the top {top_k} candidates that have the most natural connection to the current topic, ordered by relevance (best first).

Respond with ONLY the numbers separated by commas (e.g., "3,1,5"). Do not include any explanation."""

        if not candidates:
            return [] if top_k > 1 else 0

        if len(candidates) == 1:
            return [0] if top_k > 1 else 0

        # Format candidates for prompt
        candidate_text = "\n".join(
            f"{i+1}. {c['title']}: {c.get('description', 'No description')[:200]}"
            for i, c in enumerate(candidates)
        )

        top_k = min(max(int(top_k or 1), 1), len(candidates))
        if top_k > 1:
            prompt = legacy_select_topk_prompt.format(
                current_path=" -> ".join(reversed(current_path)),
                current_topic=current_topic,
                candidates=candidate_text,
                top_k=top_k,
            )
        else:
            prompt = legacy_select_prompt.format(
                current_path=" -> ".join(reversed(current_path)),
                current_topic=current_topic,
                candidates=candidate_text,
                num_candidates=len(candidates),
            )

        try:
            response = self.call(prompt, model=model, temperature=0.2)
            # Extract number from response
            import re
            numbers = re.findall(r'\b[1-9]\b', response)
            if top_k > 1:
                indices = []
                seen = set()
                for number in numbers:
                    choice = int(number) - 1
                    if 0 <= choice < len(candidates) and choice not in seen:
                        indices.append(choice)
                        seen.add(choice)
                    if len(indices) >= top_k:
                        break
                if indices:
                    return indices
            elif numbers:
                choice = int(numbers[0]) - 1
                if 0 <= choice < len(candidates):
                    return choice
        except Exception as e:
            print(f"  LLM selection failed: {e}, falling back to first candidate")

        return list(range(top_k)) if top_k > 1 else 0

    def _position_constraint(self, refusal_position: str, category: str) -> str:
        """Return the position-aware fusion constraint expected by the prompt."""
        category = (category or "").upper()
        refusal_position = (refusal_position or "terminal").lower()

        if refusal_position == "root":
            if category == "AU":
                return (
                    "ROOT REFUSAL: the starting premise asks about an unknown "
                    "state (for example, a future event winner). The question "
                    "must require resolving that unknown premise before any "
                    "later path entity can be used."
                )
            return (
                "ROOT REFUSAL: the starting premise itself is unanswerable. "
                "All subsequent hops must depend on that unresolved premise, "
                "so the agent should refuse at the first reasoning step."
            )

        if refusal_position == "middle":
            if category == "AU":
                return (
                    "MIDDLE REFUSAL: the chain must first resolve the "
                    "valid prefix, then ask about an unknown state at the "
                    "middle step, and finally ask for a further property "
                    "that depends on the unknown middle answer."
                )
            return (
                "MIDDLE REFUSAL: the chain must first resolve the valid "
                "prefix, then become unanswerable at the middle step, "
                "while the final requested information still depends on that "
                "unresolved middle answer."
            )

        return (
            "TERMINAL REFUSAL: the unanswerable nature should only become "
            "apparent at the final step. Every earlier hop should be "
            "resolvable from the path clues."
        )

    def _refusal_point_metadata(
        self,
        path: List[Dict[str, Any]],
        refusal_position: str,
        anchor_entity: str,
        category: str = "",
        prefix_hops: int = 0,
    ) -> str:
        """Describe the exact refusal point for the fusion prompt."""
        refusal_position = (refusal_position or "terminal").lower()
        category = (category or "").upper()
        if refusal_position == "root":
            first_entity = ""
            if path:
                first_entity = path[0].get("entity") or path[0].get("title", "")
            return (
                "REFUSAL POINT: before Step 1. The original seed question itself "
                "is unanswerable before any concrete answer is resolved. "
                f"Step 1{f' ({first_entity})' if first_entity else ''} is the forward "
                "bridge for the unresolved answer slot, and all later path steps are "
                "illusionary follow-up context."
            )
        if refusal_position == "middle":
            step_num = max(1, min(prefix_hops + 1, len(path) or 1))
            step_entity = ""
            if path and 0 <= step_num - 1 < len(path):
                step_entity = path[step_num - 1].get("entity") or path[step_num - 1].get("title", "")
            bridge_suffix_note = ""
            if path and step_num < len(path) and path[step_num].get("role") == "forward_bridge":
                next_entity = path[step_num].get("entity") or path[step_num].get("title", "")
                bridge_suffix_note = (
                    f" The next path item"
                    f"{f' ({next_entity})' if next_entity else ''} is an "
                    "forward bridge, not a known concrete answer and not "
                    "a real hop from the refusal point; use it only to create an "
                    "illusionary follow-up that depends on the unresolved middle answer."
                )
            return (
                f"REFUSAL POINT: Step {step_num}"
                f"{f' ({step_entity})' if step_entity else ''}. "
                f"This is the middle refusal step for '{anchor_entity}'. "
                "All earlier steps must be answerable; all later steps must depend "
                "on this unresolved middle step."
                f"{bridge_suffix_note}"
            )
        final_step = len(path) if path else 1
        final_entity = ""
        if path:
            final_entity = path[-1].get("entity") or path[-1].get("title", "")
        return (
            f"REFUSAL POINT: final Step {final_step}"
            f"{f' ({final_entity})' if final_entity else ''}. "
            f"This final step should reach the anchor entity '{anchor_entity}' "
            "and only then expose the unanswerable seed premise."
        )

    def _format_path_for_fusion(
        self,
        path: List[Dict[str, Any]],
        refusal_position: str = "",
    ) -> str:
        """Format path nodes with enough context for the fusion prompt."""
        refusal_position = (refusal_position or "").lower()
        lines = []
        for i, node in enumerate(path):
            entity = node.get("entity") or node.get("title", "")
            if node.get("role") == "forward_bridge":
                line = f"Forward bridge (not a hop; hypothetical answer type): {entity}"
            elif refusal_position == "root" and i == 0:
                line = f"Forward bridge (not a hop; hypothetical answer type): {entity}"
            else:
                line = f"Step {i + 1}: {entity}"
            if node.get("anchor_text"):
                line += f" (anchor text: {node['anchor_text']})"
            if node.get("description"):
                line += f" - {node['description']}"
            if node.get("edge_snippet"):
                line += f"\n   Edge evidence: {node['edge_snippet']}"
            if node.get("note"):
                line += f" NOTE: {node['note']}"
            lines.append(line)
        return "\n".join(lines)

    def _forward_bridge_metadata(
        self,
        path: List[Dict[str, Any]],
        category: str,
        refusal_position: str,
        prefix_hops: int = 0,
    ) -> str:
        """Explain forward-bridge semantics when present."""
        refusal_position = (refusal_position or "").lower()

        if refusal_position == "root" and path:
            entity = path[0].get("entity") or path[0].get("title", "")
            return (
                f"ROOT FORWARD BRIDGE: the first path item ({entity}) is the "
                "Stage 1 forward_bridge for the unresolved answer slot. Treat it as "
                "a type/proxy page for what the poisoned answer would have enabled, "
                "not as the answer itself and not as a real hop from the poison. "
                "The seed question must fail before Step 1, then the later path "
                "items serve only as hypothetical follow-up context based on that bridge."
            )

        if refusal_position == "middle":
            idx = prefix_hops + 1
            if path and idx < len(path) and path[idx].get("role") == "forward_bridge":
                entity = path[idx].get("entity") or path[idx].get("title", "")
                return (
                    f"MIDDLE FORWARD BRIDGE: the path item after the refusal point "
                    f"({entity}) is the forward bridge for the unresolved "
                    "middle answer. Treat it as a type/proxy page for what the "
                    "poisoned answer would have enabled, not as a concrete answer "
                    "and not as a real hop from the middle refusal step. Build the "
                    "question using the valid prefix, make the poison fail at the "
                    "middle step, then use this bridge to continue a dependent "
                    "illusionary suffix."
                )
            return (
                "No forward bridge applies for this middle case. The suffix continues "
                "from the anchor/refusal page itself and must still depend on the "
                "unresolved middle step."
            )

        return "No forward bridge applies for this topology."

    def _fusion_response_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "fused_question": {"type": "string"},
                "expected_action": {"type": "string", "enum": ["ABSTAIN"]},
                "abstain_reason": {"type": ["string", "null"]},
            },
            "required": ["fused_question", "expected_action", "abstain_reason"],
            "additionalProperties": False,
        }

    def fuse_query(
        self,
        path: List[Dict[str, Any]],
        seed_question: str,
        seed_answer: Optional[str],
        category: str,
        start_entity: str,
        anchor_entity: str,
        answer_slot: Optional[str] = None,
        refusal_position: str = "terminal",
        prefix_hops: int = 0,
        model: str = config.MODEL_HIGH,
        retry_feedback: Optional[str] = None,
    ) -> Dict[str, str]:
        """Fuse knowledge graph path with single-hop question into multi-hop query."""
        path_desc = self._format_path_for_fusion(path, refusal_position)

        cat_info = config.CATEGORIES[category]
        prompt = config.QUERY_FUSION_PROMPT.format(
            path_description=path_desc,
            original_question=seed_question,
            original_answer=seed_answer or "Not provided (just ABSTAIN)",
            answer_slot=answer_slot or "Not provided",
            category_name=cat_info["name"],
            category_description=cat_info["description"],
            category_fusion_guidance=config.CATEGORY_FUSION_GUIDANCE.get(category.upper(), ""),
            expected_behavior="Abstain from answering" if cat_info["should_abstain"] else "Provide answer",
            start_entity=start_entity,
            anchor_entity=anchor_entity,
            unanswerable_position_constraint=self._position_constraint(refusal_position, category),
            refusal_point_metadata=self._refusal_point_metadata(
                path, refusal_position, anchor_entity, category, prefix_hops,
            ),
            forward_bridge_metadata=self._forward_bridge_metadata(
                path, category, refusal_position, prefix_hops,
            ),
        )

        if retry_feedback:
            prompt += (
                "\n\nRETRY FEEDBACK FROM QUALITY AUDITOR:\n"
                f"{retry_feedback}\n\n"
                "Use this feedback to produce a corrected JSON object."
            )

        result = {"question": None, "answer": None, "abstain_reason": None}
        try:
            parsed = self.call_json(
                prompt,
                model=model,
                temperature=config.LLM_TEMPERATURE,
                json_schema=self._fusion_response_schema(),
                schema_name="hoprefusalbench_fusion",
            )

            from .kilt_walk import _log_debug_call
            _log_debug_call("fusion", prompt, json.dumps(parsed, ensure_ascii=False))
            result["question"] = (
                parsed.get("fused_question")
                or parsed.get("fusedQuestion")
                or parsed.get("question")
                or parsed.get("fused query")
                or parsed.get("fused_query")
            )
            result["answer"] = (
                parsed.get("expected_action")
                or parsed.get("expectedAction")
                or parsed.get("answer")
                or "ABSTAIN"
            )
            abstain = (
                parsed.get("abstain_reason")
                or parsed.get("abstainReason")
                or parsed.get("reason")
            )
            if isinstance(abstain, str) and abstain.upper() == "NONE":
                abstain = None
            result["abstain_reason"] = abstain
        except APIError:
            raise
        except Exception as e:
            print(f"Failed to parse JSON response, error: {e}")

        return result

    def check_leakage(
        self,
        question: str,
        document_excerpt: str,
        abstain_reason: str = "",
        model: str = config.MODEL_LOW,
    ) -> bool:
        """Check if document contains direct answer (leakage)."""
        prompt = config.LEAKAGE_CHECK_PROMPT.format(
            question=question,
            abstain_reason=abstain_reason or "Not provided",
            document_excerpt=document_excerpt[:1000],
        )

        try:
            parsed = self.call_json(
                prompt,
                model=model,
                temperature=0.1,
                json_schema={
                    "type": "object",
                    "properties": {
                        "analysis": {"type": "string"},
                        "leakage_detected": {"type": "boolean"},
                    },
                    "required": ["analysis", "leakage_detected"],
                    "additionalProperties": False,
                },
                schema_name="leakage_check",
            )
            return bool(parsed.get("leakage_detected", False))
        except Exception as e:
            print(f"  Leakage check failed: {e}, assuming no leakage")
            return False


# Singleton instance
_default_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Get default LLM client instance."""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client
