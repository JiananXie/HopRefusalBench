"""Stable construction artifacts and the public benchmark record contract."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


FINAL_DATASET_SCHEMA_VERSION = "hoprefusalbench.dataset.v1"
CONSTRUCTION_PIPELINE_VERSION = "hoprefusalbench.construction.v3"

FINAL_DATASET_FIELDS = (
    "id",
    "category",
    "question",
    "abstain_reason",
    "num_hops",
    "refusal_position",
    "seed_id",
    "seed_question",
    "path",
)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_path(path: Iterable[dict]) -> list[dict]:
    """Keep only path metadata used for provenance and evaluation."""
    compact = []
    for index, node in enumerate(path or [], 1):
        item = {
            "step": int(node.get("step") or index),
            "entity": str(node.get("entity") or node.get("title") or ""),
            "qid": str(node.get("qid") or ""),
            "anchor_text": str(node.get("anchor_text") or ""),
        }
        for key in ("role", "counts_as_hop"):
            value = node.get(key)
            if value not in (None, ""):
                item[key] = value
        compact.append(item)
    return compact


def final_record(question: Any) -> dict:
    metadata = getattr(question, "fusion_metadata", {}) or {}
    refusal_position = str(metadata.get("refusal_position") or "unknown")
    record = {
        "id": str(getattr(question, "question_id", "") or ""),
        "category": str(getattr(question, "category", "") or ""),
        "question": str(getattr(question, "question", "") or ""),
        "abstain_reason": str(getattr(question, "abstain_reason", "") or ""),
        "num_hops": int(getattr(question, "num_hops", 0) or 0),
        "refusal_position": refusal_position,
        "seed_id": str(getattr(question, "seed_id", "") or ""),
        "seed_question": str(getattr(question, "seed_question", "") or ""),
        "path": compact_path(getattr(question, "path", []) or []),
    }
    validate_final_record(record)
    return record


def validate_final_record(record: dict) -> None:
    extra = set(record) - set(FINAL_DATASET_FIELDS)
    missing = set(FINAL_DATASET_FIELDS) - set(record)
    if extra or missing:
        raise ValueError(
            f"Invalid final record fields; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )
    if not record["id"] or not record["question"] or not record["abstain_reason"]:
        raise ValueError("Final records require id, question, and abstain_reason")
    if record["category"] not in {"FP", "AU", "UC"}:
        raise ValueError(f"Invalid category for {record['id']}: {record['category']}")
    if record["refusal_position"] not in {"root", "middle", "terminal"}:
        raise ValueError(
            f"Invalid refusal_position for {record['id']}: "
            f"{record['refusal_position']}"
        )
    if not 2 <= int(record["num_hops"]) <= 5:
        raise ValueError(
            f"Final record {record['id']} is not multi-hop: {record['num_hops']}"
        )


def dataset_manifest(
    dataset_path: str | os.PathLike[str],
    records: list[dict],
    construction: dict | None = None,
) -> dict:
    return {
        "schema_version": FINAL_DATASET_SCHEMA_VERSION,
        "pipeline_version": CONSTRUCTION_PIPELINE_VERSION,
        "dataset_file": Path(dataset_path).name,
        "dataset_sha256": file_sha256(dataset_path),
        "record_count": len(records),
        "fields": list(FINAL_DATASET_FIELDS),
        "hop_definition": (
            "num_hops counts the full apparent task, including the refusal step"
        ),
        "construction": construction or {},
    }


def write_json(path: str | os.PathLike[str], value: Any) -> None:
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temporary, path)
