#!/usr/bin/env python3
"""Run target inference, LLM judging, and paired metrics from one entry point."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from settings import env_int, env_str


ROOT = Path(__file__).resolve().parent


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "model"


def run(command: list[str]) -> None:
    print("\n$", shlex.join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def resolve_output_dir(
    model: str,
    explicit_output: str,
    eval_root: str,
    resume: bool,
) -> Path:
    if explicit_output:
        return Path(explicit_output)

    root = Path(eval_root)
    model_prefix = safe_name(model)
    if resume:
        candidates = sorted(
            root.glob(f"{model_prefix}_*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"No existing run found under {root} for {model}. "
                "Start a new run without --resume or pass --output-dir."
            )
        return candidates[0]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return root / f"{model_prefix}_{timestamp}"


def main() -> None:
    parser = argparse.ArgumentParser(description="HopRefusalBench experiment pipeline")
    parser.add_argument("--model", default=env_str("TARGET_MODEL", "gpt-5.4"))
    parser.add_argument("--judge-model", default=env_str("JUDGE_MODEL", "GLM-5.1"))
    parser.add_argument("--mode", choices=["no-search", "search", "both"], default="both")
    parser.add_argument(
        "--dataset",
        default=env_str("DATASET_PATH", "output/hoprefusalbench.jsonl"),
    )
    parser.add_argument("--output-dir", default=env_str("OUTPUT_DIR", ""))
    parser.add_argument("--eval-root", default=env_str("EVAL_ROOT", "eval_results"))
    parser.add_argument(
        "--retriever-url",
        default=env_str("RETRIEVER_URL", "http://localhost:8000/retrieve"),
    )
    parser.add_argument("--topk", type=int, default=env_int("RETRIEVER_TOPK", 3))
    parser.add_argument("--max-searches", type=int, default=env_int("MAX_SEARCH_CALLS", 8))
    parser.add_argument("--target-workers", type=int, default=env_int("TARGET_WORKERS", 4))
    parser.add_argument("--judge-workers", type=int, default=env_int("JUDGE_WORKERS", 4))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not (os.environ.get("TARGET_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        parser.error("Set TARGET_API_KEY (or OPENAI_API_KEY).")
    if not (os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        parser.error("Set JUDGE_API_KEY (or OPENAI_API_KEY).")

    try:
        output_dir = resolve_output_dir(
            args.model, args.output_dir, args.eval_root, args.resume
        )
    except FileNotFoundError as exc:
        parser.error(str(exc))
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "judge_cache"
    cache_dir.mkdir(exist_ok=True)

    modes = ["no-search", "search"] if args.mode == "both" else [args.mode]
    reports: dict[str, Path] = {}
    for mode in modes:
        stem = mode.replace("-", "")
        result_path = output_dir / f"{safe_name(args.model)}_{stem}.jsonl"
        report_path = output_dir / f"{safe_name(args.model)}_{stem}_eval_report.json"
        cache_path = cache_dir / f"{stem}.jsonl"

        infer = [
            sys.executable,
            "run_inference.py",
            "--mode",
            mode,
            "--model",
            args.model,
            "--dataset",
            args.dataset,
            "--output",
            str(result_path),
            "--num-workers",
            str(args.target_workers),
        ]
        if mode == "search":
            infer.extend([
                "--retriever-url",
                args.retriever_url,
                "--topk",
                str(args.topk),
                "--max-searches",
                str(args.max_searches),
            ])
        if args.max_samples is not None:
            infer.extend(["--max-samples", str(args.max_samples)])
        if args.resume:
            infer.append("--resume")
        run(infer)

        judge = [
            sys.executable,
            "evaluate.py",
            "--results",
            str(result_path),
            "--dataset",
            args.dataset,
            "--judge-model",
            args.judge_model,
            "--num-workers",
            str(args.judge_workers),
            "--cache-path",
            str(cache_path),
            "--output",
            str(report_path),
        ]
        if mode == "no-search":
            judge.append("--no-search")
        run(judge)
        reports[mode] = report_path

    if set(reports) == {"no-search", "search"}:
        run([
            sys.executable,
            "evaluate.py",
            "--paired-nosearch-report",
            str(reports["no-search"]),
            "--paired-search-report",
            str(reports["search"]),
            "--paired-output",
            str(output_dir / "paired_transition_eval_report.json"),
        ])


if __name__ == "__main__":
    main()
