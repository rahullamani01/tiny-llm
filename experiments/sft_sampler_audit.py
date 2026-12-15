"""Measure actual random-window exposure on the four-example SFT task."""
import argparse
import json
from pathlib import Path

import torch

from chat.template import CHAT_SPECIAL_TOKENS, build_sft_example
from experiments.chat_overfit import SYSTEM, TRAIN
from tokenizer import ByteTokenizer
from training.sft import IGNORE_INDEX, get_sft_batch


def example_spans():
    """Build the same concatenated token/label stream as the SFT pipeline."""
    tok = ByteTokenizer(CHAT_SPECIAL_TOKENS)
    ids, labels, spans = [], [], []
    for prompt, answer in TRAIN:
        conv_ids, conv_labels = build_sft_example(
            [{"role": "user", "content": prompt},
             {"role": "assistant", "content": answer}], tok, system=SYSTEM
        )
        offset = len(ids)
        user = offset + conv_ids.index(tok.special_id("<|user|>"))
        assistant = offset + conv_ids.index(tok.special_id("<|assistant|>"))
        end = offset + len(conv_ids) - 1
        spans.append({"prompt": prompt, "start": offset, "user": user,
                      "first_answer": assistant + 1, "end": end})
        ids.extend(conv_ids)
        labels.extend(conv_labels)
    return torch.tensor(ids), torch.tensor(labels), spans


def audit(windows=20000, batch_size=4, block_size=64, seed=0):
    if min(windows, batch_size, block_size) < 1:
        raise ValueError("windows, batch_size and block_size must be positive")
    ids, labels, spans = example_spans()
    if len(ids) <= block_size:
        raise ValueError("block size must be shorter than the token stream")
    # Replacing token IDs with positions does not affect get_sft_batch's
    # sampling: it makes the returned first input reveal the actual start.
    positions = torch.arange(len(ids))
    generator = torch.Generator().manual_seed(seed)
    stats = [
        {"prompt": s["prompt"], "first_answer_windows": 0,
         "first_answer_with_full_user": 0, "end_token_windows": 0,
         "supervised_token_occurrences": 0}
        for s in spans
    ]
    fallback = cross_boundary = total = 0
    while total < windows:
        size = min(batch_size, windows - total)
        # Clone state to inspect the initial draws without consuming the real
        # generator; fallback decisions are based on the original targets.
        probe = torch.Generator()
        probe.set_state(generator.get_state())
        initial = torch.randint(len(ids) - block_size, (size,), generator=probe)
        fallback += sum(
            not bool((labels[start + 1:start + block_size + 1] != IGNORE_INDEX).any())
            for start in initial.tolist()
        )
        x, _ = get_sft_batch(positions, labels, block_size, size, "cpu", generator=generator)
        for start in x[:, 0].tolist():
            target_end = start + block_size
            if any(start < s["start"] <= target_end for s in spans[1:]):
                cross_boundary += 1
            for s, row in zip(spans, stats):
                first = s["first_answer"]
                if start < first <= target_end:
                    row["first_answer_windows"] += 1
                    if start <= s["user"]:
                        row["first_answer_with_full_user"] += 1
                if start < s["end"] <= target_end:
                    row["end_token_windows"] += 1
                lo, hi = max(start + 1, first), min(target_end, s["end"])
                if lo <= hi:
                    row["supervised_token_occurrences"] += hi - lo + 1
        total += size
    return {
        "windows": windows, "batch_size": batch_size, "block_size": block_size,
        "seed": seed, "token_stream_length": len(ids), "fallback_windows": fallback,
        "cross_conversation_windows": cross_boundary, "examples": stats,
        "torch_version": str(torch.__version__),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="new JSON report; never overwritten")
    p.add_argument("--windows", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    path = Path(args.output)
    if path.exists():
        p.error("output already exists")
    try:
        report = audit(args.windows, args.batch_size, args.block_size, args.seed)
    except ValueError as e:
        p.error(str(e))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
