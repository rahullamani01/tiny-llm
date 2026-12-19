"""Experimental conversation-separated, overlapping SFT chunk policy.

This module is not wired into production training.
"""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from chat.template import CHAT_SPECIAL_TOKENS, IGNORE_INDEX, build_sft_example
from tokenizer import ByteTokenizer
from training.sft import load_conversations


@dataclass
class Chunk:
    inputs: list
    targets: list
    input_start: int
    target_start: int
    target_end: int  # exclusive index in the original conversation


def conversation_chunks(ids, labels, block_size, stride):
    """Yield chunks with preceding context and exactly-once target assignment.

    Indices refer to a single conversation. Prefix targets and prompt labels are
    masked; target intervals partition positions 1..len(ids)-1. Chunks without
    supervised targets are skipped. No padding or cross-conversation packing.
    """
    if block_size < 1 or not 1 <= stride <= block_size:
        raise ValueError("require block_size >= 1 and 1 <= stride <= block_size")
    if len(ids) != len(labels):
        raise ValueError("ids and labels must have the same length")
    if labels and labels[0] != IGNORE_INDEX:
        raise ValueError("first token cannot be predicted without previous context")
    for target_start in range(1, len(ids), stride):
        target_end = min(target_start + stride, len(ids))
        input_start = max(0, target_end - 1 - block_size)
        inputs = list(ids[input_start:target_end - 1])
        targets = [
            labels[pos] if pos >= target_start else IGNORE_INDEX
            for pos in range(input_start + 1, target_end)
        ]
        if any(target != IGNORE_INDEX for target in targets):
            yield Chunk(inputs, targets, input_start, target_start, target_end)


def summarize(conversations, block_size=128, stride=64):
    """Summarize coverage without storing or publishing conversation content."""
    if block_size < 1 or not 1 <= stride <= block_size:
        raise ValueError("require block_size >= 1 and 1 <= stride <= block_size")
    tok = ByteTokenizer(CHAT_SPECIAL_TOKENS)
    summary = {
        "conversations": len(conversations), "conversations_without_targets": 0,
        "conversations_with_truncated_context": 0, "chunks": 0,
        "input_tokens_including_overlap": 0, "supervised_targets": 0,
        "max_chunks_per_conversation": 0,
    }
    for conv in conversations:
        ids, labels = build_sft_example(
            conv["messages"], tok, system=conv.get("system")
        )
        chunks = list(conversation_chunks(ids, labels, block_size, stride))
        expected = sum(label != IGNORE_INDEX for label in labels[1:])
        scored = sum(sum(target != IGNORE_INDEX for target in c.targets) for c in chunks)
        if scored != expected:
            raise ValueError("supervised target coverage mismatch")
        summary["conversations_without_targets"] += int(not scored)
        summary["conversations_with_truncated_context"] += int(
            any(c.input_start > 0 for c in chunks)
        )
        summary["chunks"] += len(chunks)
        summary["input_tokens_including_overlap"] += sum(len(c.inputs) for c in chunks)
        summary["supervised_targets"] += scored
        summary["max_chunks_per_conversation"] = max(
            summary["max_chunks_per_conversation"], len(chunks)
        )
    return summary


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="conversation JSONL")
    p.add_argument("--output", required=True, help="new report path")
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--stride", type=int, default=64)
    args = p.parse_args()
    path = Path(args.output)
    if path.exists():
        p.error("output already exists")
    try:
        conversations = load_conversations(args.data)
        stats = summarize(conversations, args.block_size, args.stride)
        report = {
            "data_sha256": file_hash(args.data),
            "tokenizer": "utf8_byte", "block_size": args.block_size,
            "stride": args.stride, "summary": stats,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()
