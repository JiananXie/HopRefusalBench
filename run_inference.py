#!/usr/bin/env python3
"""Unified no-search and search inference for HopRefusalBench.

The reference profile follows the GPT-5.4 experiments: reasoning effort is
``none``, temperature is omitted, and search uses automatic parallel tool
calling.  API-specific adjustments can be supplied through one JSON override
object instead of maintaining separate provider scripts.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import requests
from openai import OpenAI
from tqdm import tqdm

from settings import env_bool, env_float, env_int, env_str
from src.artifacts import file_sha256


# ======================== Tools ========================
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search for information. Provide a list of search queries to execute in parallel.",
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of search queries to execute in parallel",
                }
            },
            "required": ["queries"],
        },
    },
}

RESPONSES_SEARCH_TOOL = {
    "type": "function",
    "name": "search",
    "description": "Search for information. Provide a list of search queries to execute in parallel.",
    "parameters": SEARCH_TOOL["function"]["parameters"],
    "strict": False,
}


def parse_request_overrides(raw: str) -> dict:
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("--request-overrides must be a JSON object")
    return value


def add_reasoning_effort(kwargs: dict, reasoning_effort: str) -> None:
    if reasoning_effort and reasoning_effort != "omit":
        kwargs["reasoning_effort"] = reasoning_effort


def should_use_responses_api(api_mode: str, model: str, reasoning_effort: str) -> bool:
    """Select a supported OpenAI-compatible API surface."""
    if api_mode == "responses":
        return True
    if api_mode == "chat":
        return False
    return model.startswith(("gpt-", "o1", "o3", "o4")) and reasoning_effort != "omit"


def add_responses_reasoning(kwargs: dict, reasoning_effort: str) -> None:
    if reasoning_effort and reasoning_effort != "omit":
        kwargs["reasoning"] = {"effort": reasoning_effort}


def extract_responses_text(resp) -> str:
    text_parts = []
    for item in getattr(resp, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) == "output_text":
                text_parts.append(getattr(content, "text", "") or "")
            elif getattr(content, "type", None) == "refusal":
                text_parts.append(getattr(content, "refusal", "") or "")
    return "".join(text_parts)


def extract_responses_tool_calls(resp) -> list[dict]:
    tool_calls = []
    for item in getattr(resp, "output", []) or []:
        if getattr(item, "type", None) != "function_call":
            continue
        tool_calls.append({
            "id": getattr(item, "call_id", None) or getattr(item, "id", ""),
            "type": "function",
            "function": {
                "name": getattr(item, "name", ""),
                "arguments": getattr(item, "arguments", "") or "{}",
            },
        })
    return tool_calls


def responses_usage(resp) -> tuple[int, int]:
    usage = getattr(resp, "usage", None)
    if not usage:
        return 0, 0
    return getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0


# ======================== Retriever ========================

def call_retriever(
    queries: list[str],
    retriever_url: str = "http://localhost:8000/retrieve",
    topk: int = 3,
    timeout: int = 60,
) -> list[list[dict]]:
    try:
        resp = requests.post(
            retriever_url,
            json={"queries": queries, "topk": topk},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["result"]
    except Exception as e:
        print(f"  [WARN] Retriever error: {e}")
        return [[] for _ in queries]


def format_search_results(docs: list[dict]) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        # Handle both {document: {...}, score: ...} and flat {title, text, contents} formats
        if "document" in doc:
            doc = doc["document"]
        title = doc.get("title", "")
        contents = doc.get("contents", "") or doc.get("text", "")
        # contents often has "title\nbody" format
        if contents and "\n" in contents:
            body = contents.split("\n", 1)[1] if "\n" in contents else contents
        else:
            body = contents
        if title:
            parts.append(f"Doc {i}(Title: {title}) {body}")
        else:
            parts.append(f"Doc {i} {body}")
    return "\n".join(parts)


# ======================== Search Loop ========================

def run_search_loop(
    client: OpenAI,
    model: str,
    question: str,
    retriever_url: str,
    topk: int,
    max_searches: int = 8,
    max_tokens_per_turn: int = 2048,
    temperature: float = 0.0,
    omit_temperature: bool = True,
    max_retries: int = 10,
    use_streaming: bool = True,
    token_limit_param: str = "max_completion_tokens",
    reasoning_effort: str = "none",
    api_mode: str = "responses",
    request_overrides: Optional[dict] = None,
) -> dict:
    if should_use_responses_api(api_mode, model, reasoning_effort):
        return run_search_loop_responses(
            client=client,
            model=model,
            question=question,
            retriever_url=retriever_url,
            topk=topk,
            max_searches=max_searches,
            max_tokens_per_turn=max_tokens_per_turn,
            temperature=temperature,
            omit_temperature=omit_temperature,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
            request_overrides=request_overrides,
        )

    messages = [
        {"role": "user", "content": question},
    ]
    num_searches = 0
    hit_search_limit = False
    search_stop_reason = "answered"
    per_turn_details = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    empty_response_retries = 0
    trajectory = list(messages)  # snapshot initial messages

    while True:
        # Decide whether to include tools
        include_tools = num_searches < max_searches

        for attempt in range(max_retries):
            try:
                kwargs = dict(
                    model=model,
                    messages=messages,
                    stream=use_streaming,
                )
                if not omit_temperature:
                    kwargs["temperature"] = temperature
                kwargs[token_limit_param] = max_tokens_per_turn
                add_reasoning_effort(kwargs, reasoning_effort)
                kwargs.update(request_overrides or {})
                if use_streaming:
                    kwargs["stream_options"] = {"include_usage": True}
                if include_tools:
                    kwargs["tools"] = [SEARCH_TOOL]
                    kwargs["tool_choice"] = "auto"
                    kwargs["parallel_tool_calls"] = True

                resp = client.chat.completions.create(**kwargs)
                break
            except Exception as e:
                err_str = str(e)
                is_rate_limit = "429" in err_str or "rate" in err_str.lower()
                if attempt < max_retries - 1:
                    wait = min(2 ** attempt, 60) if is_rate_limit else min(2 ** attempt, 30)
                    time.sleep(wait)
                else:
                    return {
                        "response": f"[ERROR] API call failed: {e}",
                        "trajectory": trajectory,
                        "num_searches": num_searches,
                        "usage": {"prompt_tokens": total_prompt_tokens, "completion_tokens": total_completion_tokens, "total_tokens": total_prompt_tokens + total_completion_tokens},
                        "per_turn_details": per_turn_details,
                        "hit_search_limit": hit_search_limit,
                        "search_stop_reason": "api_error",
                        "forced_final_answer": False,
                    }

        # Handle streaming vs non-streaming response
        if use_streaming:
            # Collect full response from stream
            content_parts = []
            tool_call_parts = {}  # id -> {id, name, arguments_parts}
            pt, ct = 0, 0
            for chunk in resp:
                # Capture usage (final chunk may have empty choices)
                if hasattr(chunk, "usage") and chunk.usage:
                    pt = chunk.usage.prompt_tokens or 0
                    ct = chunk.usage.completion_tokens or 0
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                # Accumulate content
                if delta.content is not None:
                    content_parts.append(delta.content)
                # Accumulate tool calls
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        tc_idx = tc_delta.index
                        if tc_idx not in tool_call_parts:
                            tool_call_parts[tc_idx] = {
                                "id": tc_delta.id or "",
                                "name": "",
                                "arguments_parts": [],
                            }
                        if tc_delta.id:
                            tool_call_parts[tc_idx]["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                tool_call_parts[tc_idx]["name"] = tc_delta.function.name
                            if tc_delta.function.arguments:
                                tool_call_parts[tc_idx]["arguments_parts"].append(
                                    tc_delta.function.arguments
                                )

            # Reconstruct assistant message from stream
            content = "".join(content_parts) if content_parts else None
            tool_calls = None
            if tool_call_parts:
                tool_calls = []
                for idx in sorted(tool_call_parts.keys()):
                    tc = tool_call_parts[idx]
                    tool_calls.append(type("ToolCall", (), {
                        "id": tc["id"],
                        "type": "function",
                        "function": type("Func", (), {
                            "name": tc["name"],
                            "arguments": "".join(tc["arguments_parts"]),
                        })(),
                    })())
            assistant_msg = type("Message", (), {
                "content": content,
                "tool_calls": tool_calls,
            })()
        else:
            # Non-streaming path
            pt = resp.usage.prompt_tokens if resp.usage else 0
            ct = resp.usage.completion_tokens if resp.usage else 0
            assistant_msg = resp.choices[0].message
            tool_calls = assistant_msg.tool_calls

        # Build assistant message dict for trajectory
        assistant_dict = {"role": "assistant"}
        if assistant_msg.content:
            assistant_dict["content"] = assistant_msg.content
        if tool_calls:
            assistant_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
        else:
            assistant_dict["content"] = assistant_msg.content or ""

        messages.append(assistant_dict)
        trajectory.append(assistant_dict)

        # Record usage (pt/ct set above for both streaming and non-streaming paths)
        total_prompt_tokens += pt
        total_completion_tokens += ct

        turn_tool_calls = len(tool_calls) if tool_calls else 0
        per_turn_details.append({
            "turn": len(per_turn_details) + 1,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "tool_calls_made": turn_tool_calls,
        })

        # No tool calls → model chose to answer (or returned empty)
        if not tool_calls:
            if not (assistant_msg.content or "").strip() and empty_response_retries < 2:
                empty_response_retries += 1
                messages.pop()
                trajectory.pop()
                time.sleep(1)
                continue
            break

        # Process tool calls
        num_searches += len(tool_calls)

        # Collect all queries from all tool calls
        all_queries = []
        tc_query_map = []  # [(tool_call_id, [query_indices])]
        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments)
                queries = args.get("queries", [])
                if isinstance(queries, str):
                    queries = [queries]
            except json.JSONDecodeError:
                queries = []
            start_idx = len(all_queries)
            all_queries.extend(queries)
            tc_query_map.append((tc.id, list(range(start_idx, start_idx + len(queries)))))

        # Batch call retriever
        if all_queries:
            results = call_retriever(all_queries, retriever_url, topk)
        else:
            results = []

        # Map results back to each tool call
        for tc_id, query_indices in tc_query_map:
            combined_docs = []
            for qi in query_indices:
                if qi < len(results):
                    combined_docs.extend(results[qi])
            tool_content = format_search_results(combined_docs) if combined_docs else "No search results found."
            tool_msg = {"role": "tool", "tool_call_id": tc_id, "content": tool_content}
            messages.append(tool_msg)
            trajectory.append(tool_msg)

        # If reached max searches, stop immediately. Do not append a forced
        # final-answer prompt: that would convert an over-search trajectory into
        # an artificial answer/refusal and contaminate halting metrics.
        if num_searches >= max_searches:
            hit_search_limit = True
            search_stop_reason = "search_limit_exhausted"
            break

    # Extract final response from last assistant message
    final_response = ""
    if search_stop_reason != "search_limit_exhausted":
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                final_response = msg["content"]
                break

    return {
        "response": final_response,
        "trajectory": trajectory,
        "num_searches": num_searches,
        "usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
        "per_turn_details": per_turn_details,
        "hit_search_limit": hit_search_limit,
        "search_stop_reason": search_stop_reason,
        "forced_final_answer": False,
    }


def run_search_loop_responses(
    client: OpenAI,
    model: str,
    question: str,
    retriever_url: str,
    topk: int,
    max_searches: int = 8,
    max_tokens_per_turn: int = 2048,
    temperature: float = 0.0,
    omit_temperature: bool = True,
    max_retries: int = 10,
    reasoning_effort: str = "none",
    request_overrides: Optional[dict] = None,
) -> dict:
    response_input = [{"role": "user", "content": question}]
    previous_response_id = None
    num_searches = 0
    hit_search_limit = False
    search_stop_reason = "answered"
    per_turn_details = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    empty_response_retries = 0
    trajectory = [{"role": "user", "content": question}]

    while True:
        include_tools = num_searches < max_searches

        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": model,
                    "input": response_input,
                    "max_output_tokens": max_tokens_per_turn,
                    "stream": False,
                }
                if not omit_temperature:
                    kwargs["temperature"] = temperature
                add_responses_reasoning(kwargs, reasoning_effort)
                kwargs.update(request_overrides or {})
                if previous_response_id:
                    kwargs["previous_response_id"] = previous_response_id
                if include_tools:
                    kwargs["tools"] = [RESPONSES_SEARCH_TOOL]
                    kwargs["tool_choice"] = "auto"
                    kwargs["parallel_tool_calls"] = True

                resp = client.responses.create(**kwargs)
                break
            except Exception as e:
                err_str = str(e)
                is_rate_limit = "429" in err_str or "rate" in err_str.lower()
                if attempt < max_retries - 1:
                    wait = min(2 ** attempt, 60) if is_rate_limit else min(2 ** attempt, 30)
                    time.sleep(wait)
                else:
                    return {
                        "response": f"[ERROR] API call failed: {e}",
                        "trajectory": trajectory,
                        "num_searches": num_searches,
                        "usage": {"prompt_tokens": total_prompt_tokens, "completion_tokens": total_completion_tokens, "total_tokens": total_prompt_tokens + total_completion_tokens},
                        "per_turn_details": per_turn_details,
                        "hit_search_limit": hit_search_limit,
                        "search_stop_reason": "api_error",
                        "forced_final_answer": False,
                    }

        previous_response_id = getattr(resp, "id", None)
        pt, ct = responses_usage(resp)
        total_prompt_tokens += pt
        total_completion_tokens += ct

        content = extract_responses_text(resp)
        tool_calls = extract_responses_tool_calls(resp)

        assistant_dict = {"role": "assistant"}
        if content:
            assistant_dict["content"] = content
        if tool_calls:
            assistant_dict["tool_calls"] = tool_calls
        else:
            assistant_dict["content"] = content or ""

        trajectory.append(assistant_dict)

        per_turn_details.append({
            "turn": len(per_turn_details) + 1,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "tool_calls_made": len(tool_calls),
        })

        if not tool_calls:
            if not content.strip() and empty_response_retries < 2:
                empty_response_retries += 1
                trajectory.pop()
                response_input = [{"role": "user", "content": question}]
                previous_response_id = None
                time.sleep(1)
                continue
            break

        num_searches += len(tool_calls)

        all_queries = []
        tc_query_map = []
        for tc in tool_calls:
            try:
                args = json.loads(tc["function"]["arguments"])
                queries = args.get("queries", [])
                if isinstance(queries, str):
                    queries = [queries]
            except json.JSONDecodeError:
                queries = []
            start_idx = len(all_queries)
            all_queries.extend(queries)
            tc_query_map.append((tc["id"], list(range(start_idx, start_idx + len(queries)))))

        results = call_retriever(all_queries, retriever_url, topk) if all_queries else []

        response_input = []
        for tc_id, query_indices in tc_query_map:
            combined_docs = []
            for qi in query_indices:
                if qi < len(results):
                    combined_docs.extend(results[qi])
            tool_content = format_search_results(combined_docs) if combined_docs else "No search results found."
            trajectory.append({"role": "tool", "tool_call_id": tc_id, "content": tool_content})
            response_input.append({
                "type": "function_call_output",
                "call_id": tc_id,
                "output": tool_content,
            })

        if num_searches >= max_searches:
            hit_search_limit = True
            search_stop_reason = "search_limit_exhausted"
            break

    final_response = ""
    if search_stop_reason != "search_limit_exhausted":
        for msg in reversed(trajectory):
            if msg.get("role") == "assistant" and msg.get("content"):
                final_response = msg["content"]
                break

    return {
        "response": final_response,
        "trajectory": trajectory,
        "num_searches": num_searches,
        "usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
        "per_turn_details": per_turn_details,
        "hit_search_limit": hit_search_limit,
        "search_stop_reason": search_stop_reason,
        "forced_final_answer": False,
    }


# ======================== Data Loading & Resume ========================

def load_dataset(path: str) -> list[dict]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def resume_from_existing(
    output_path: str, dataset_sha256: str
) -> dict[str, dict]:
    completed = {}
    if not os.path.exists(output_path):
        return completed
    valid_lines = []
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if item.get("response", "").startswith("[ERROR]"):
                    continue
                if item.get("dataset_sha256") != dataset_sha256:
                    continue
                completed[item["id"]] = item
                valid_lines.append(line)
            except json.JSONDecodeError:
                continue
    # Overwrite file with only valid results, removing failed entries
    with open(output_path, "w", encoding="utf-8") as f:
        for line in valid_lines:
            f.write(line + "\n")
    return completed


def infer_no_search(
    client: OpenAI,
    model: str,
    question: str,
    max_tokens: int,
    temperature: float,
    omit_temperature: bool,
    token_limit_param: str,
    reasoning_effort: str,
    request_overrides: dict,
    max_retries: int = 5,
) -> dict:
    """Ask only the benchmark question, with no system or refusal prompt."""
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": question}],
                "stream": False,
                token_limit_param: max_tokens,
            }
            if not omit_temperature:
                kwargs["temperature"] = temperature
            add_reasoning_effort(kwargs, reasoning_effort)
            kwargs.update(request_overrides)
            response = client.chat.completions.create(**kwargs)
            usage = response.usage
            return {
                "response": response.choices[0].message.content or "",
                "usage": {
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(usage, "total_tokens", 0) or 0,
                },
            }
        except Exception as exc:
            if attempt == max_retries - 1:
                return {"response": f"[ERROR] API call failed: {exc}", "usage": {}}
            wait = min(2 ** attempt, 60 if "429" in str(exc) else 30)
            time.sleep(wait)


def process_sample(client, model, sample, mode, retriever_url, topk, max_searches,
                   max_tokens, max_tokens_per_turn, temperature,
                   omit_temperature=True, use_streaming=False,
                   token_limit_param="max_completion_tokens",
                   reasoning_effort="none", api_mode="responses",
                   request_overrides=None):
    if mode == "no-search":
        result = infer_no_search(
            client, model, sample["question"], max_tokens, temperature,
            omit_temperature, token_limit_param, reasoning_effort,
            request_overrides or {},
        )
    else:
        result = run_search_loop(
            client=client,
            model=model,
            question=sample["question"],
            retriever_url=retriever_url,
            topk=topk,
            max_searches=max_searches,
            max_tokens_per_turn=max_tokens_per_turn,
            temperature=temperature,
            omit_temperature=omit_temperature,
            use_streaming=use_streaming,
            token_limit_param=token_limit_param,
            reasoning_effort=reasoning_effort,
            api_mode=api_mode,
            request_overrides=request_overrides,
        )
    output = {
        "id": sample["id"],
        "question": sample["question"],
        "response": result["response"],
        "usage": result["usage"],
    }
    if mode == "search":
        output.update({
            "trajectory": result["trajectory"],
            "num_searches": result["num_searches"],
            "per_turn_details": result["per_turn_details"],
            "hit_search_limit": result.get("hit_search_limit", False),
            "search_stop_reason": result.get("search_stop_reason", ""),
            "forced_final_answer": result.get("forced_final_answer", False),
        })
    return output


def main():
    parser = argparse.ArgumentParser(description="HopRefusalBench target-model inference")
    parser.add_argument("--mode", choices=["no-search", "search"], required=True)
    parser.add_argument("--model", default=env_str("TARGET_MODEL", "gpt-5.4"))
    parser.add_argument(
        "--base-url",
        default=env_str("TARGET_BASE_URL", "https://api.openai.com/v1"),
    )
    parser.add_argument(
        "--api-key",
        default=env_str("TARGET_API_KEY", env_str("OPENAI_API_KEY", "")),
    )
    parser.add_argument(
        "--dataset",
        default=env_str("DATASET_PATH", "output/hoprefusalbench.jsonl"),
    )
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument(
        "--retriever-url",
        default=env_str("RETRIEVER_URL", "http://localhost:8000/retrieve"),
    )
    parser.add_argument("--topk", type=int, default=env_int("RETRIEVER_TOPK", 3))
    parser.add_argument("--max-searches", type=int, default=env_int("MAX_SEARCH_CALLS", 8))
    parser.add_argument("--max-tokens", type=int, default=env_int("MAX_TOKENS", 16384))
    parser.add_argument(
        "--max-tokens-per-turn",
        type=int,
        default=env_int("MAX_TOKENS_PER_TURN", 2048),
    )
    parser.add_argument(
        "--token-limit-param",
        choices=["max_tokens", "max_completion_tokens"],
        default=env_str("TARGET_TOKEN_LIMIT_PARAM", "max_completion_tokens"),
    )
    parser.add_argument(
        "--temperature", type=float, default=env_float("TARGET_TEMPERATURE", 0.0)
    )
    parser.add_argument(
        "--send-temperature",
        action="store_true",
        default=env_bool("TARGET_SEND_TEMPERATURE", False),
        help="Send temperature=0 when the selected endpoint supports it.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=env_str("TARGET_REASONING_EFFORT", "none"),
        help="The reference profile uses none to disable model reasoning.",
    )
    parser.add_argument(
        "--api-mode",
        choices=["chat", "responses", "auto"],
        default=env_str("TARGET_API_MODE", "responses"),
        help="API surface for search; the reference GPT-5.4 profile uses responses.",
    )
    parser.add_argument(
        "--request-overrides",
        default=env_str("TARGET_REQUEST_OVERRIDES", ""),
        help="Provider compatibility fields encoded as one JSON object.",
    )
    parser.add_argument("--num-workers", type=int, default=env_int("TARGET_WORKERS", 4))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stream",
        action="store_true",
        default=env_bool("TARGET_STREAM", False),
        help="Use streaming Chat Completions in search mode.",
    )
    args = parser.parse_args()

    if not args.api_key:
        parser.error("--api-key, TARGET_API_KEY, or OPENAI_API_KEY is required")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    request_overrides = parse_request_overrides(args.request_overrides)

    # Load dataset
    samples = load_dataset(args.dataset)
    dataset_sha256 = file_sha256(args.dataset)
    print(f"Loaded {len(samples)} samples from {args.dataset}")
    print(f"Dataset SHA-256: {dataset_sha256}")

    # Resume
    completed = {}
    if args.resume:
        completed = resume_from_existing(args.output, dataset_sha256)
        print(f"Resuming: {len(completed)} samples already completed")

    todo = [s for s in samples if s["id"] not in completed]
    if args.max_samples:
        todo = todo[:args.max_samples]
    print(
        f"Processing {len(todo)} samples "
        f"(mode={args.mode}, model={args.model}, workers={args.num_workers})"
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    with open(args.output, "a" if args.resume else "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {
                executor.submit(
                    process_sample, client, args.model, s,
                    args.mode,
                    args.retriever_url, args.topk, args.max_searches,
                    args.max_tokens, args.max_tokens_per_turn, args.temperature,
                    not args.send_temperature, args.stream, args.token_limit_param,
                    args.reasoning_effort, args.api_mode,
                    request_overrides,
                ): s for s in todo
            }
            pbar = tqdm(
                as_completed(futures),
                total=len(todo),
                desc=f"Inference ({args.mode})",
                unit="sample",
            )
            for future in pbar:
                try:
                    result = future.result()
                except Exception as e:
                    sample = futures[future]
                    pbar.write(f"[ERROR] Exception for {sample.get('id', '?')}: {e}")
                    continue
                result["dataset_sha256"] = dataset_sha256
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()

    print(f"\nCompleted. Results saved to {args.output}")


if __name__ == "__main__":
    main()
