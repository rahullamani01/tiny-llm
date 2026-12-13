"""Run the four-example memorization task through the normal SFT CLI."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from chat.template import CHAT_SPECIAL_TOKENS, END
from checkpoint import load_checkpoint
from experiments.chat_overfit import HELD_OUT, SYSTEM, TRAIN, generate_reply
from inference.generate import load_model
from tokenizer import ByteTokenizer
from training.sft import encode_conversations
from utils import get_device

VALIDATION = [("Say purple.", "purple"), ("Repeat red.", "red")]


def conversations(examples):
    return [{"system": SYSTEM, "messages": [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer},
    ]} for prompt, answer in examples]


def write_jsonl(path, examples):
    with path.open("x", encoding="utf-8") as f:
        for item in conversations(examples):
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def first_token_window_coverage(examples, block_size=64):
    """Count uniform candidate windows containing each answer's first target.

    These are possible initial starts, not the actual fallback-adjusted sampler
    distribution. Full user context means the user role and its entire content
    are present before the answer.
    """
    tok = ByteTokenizer(CHAT_SPECIAL_TOKENS)
    convs = conversations(examples)
    ids, _ = encode_conversations(convs, tok)
    user_id = tok.special_id("<|user|>")
    assistant_id = tok.special_id("<|assistant|>")
    users = [i for i, token in enumerate(ids.tolist()) if token == user_id]
    assistants = [i for i, token in enumerate(ids.tolist()) if token == assistant_id]
    results = []
    for (prompt, _), user_pos, assistant_pos in zip(examples, users, assistants):
        starts = [start for start in range(len(ids) - block_size)
                  if start <= assistant_pos < start + block_size]
        full = sum(start <= user_pos for start in starts)
        results.append({"prompt": prompt, "candidate_windows": len(starts),
                        "windows_with_full_user": full})
    return results


def run(output_dir, device="cpu", steps=400, seed=0, eval_interval=100):
    if steps < 1 or eval_interval < 1:
        raise ValueError("steps and eval_interval must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    train_path, val_path = output_dir / "train.jsonl", output_dir / "val.jsonl"
    ckpt = output_dir / "chat.pt"
    write_jsonl(train_path, TRAIN)
    write_jsonl(val_path, VALIDATION)
    command = [
        sys.executable, "-m", "training.sft", "--data", str(train_path),
        "--val-data", str(val_path), "--out", str(ckpt), "--tokenizer", "byte",
        "--block-size", "64", "--n-embd", "64", "--n-head", "4", "--n-layer", "2",
        "--dropout", "0", "--batch-size", "4", "--lr", "0.003",
        "--lr-schedule", "none", "--warmup-steps", "0", "--weight-decay", "0.01",
        "--grad-clip", "0", "--max-steps", str(steps), "--eval-interval",
        str(eval_interval), "--eval-iters", "10", "--seed", str(seed),
        "--eval-seed", "0", "--device", str(device), "--no-plot",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    (output_dir / "training.log").write_text(completed.stdout, encoding="utf-8")
    checkpoint = load_checkpoint(ckpt)
    resolved_device = get_device(str(device))
    model, tok = load_model(ckpt, resolved_device)
    train = []
    for prompt, expected in TRAIN:
        result = generate_reply(model, tok, prompt, resolved_device)
        train.append({"prompt": prompt, "expected": expected, **result,
                      "exact": result["text"] == expected and result["stop"] == END})
    val = [{"prompt": prompt, "expected": answer,
            **generate_reply(model, tok, prompt, resolved_device)}
           for prompt, answer in VALIDATION]
    return {
        "purpose": "normal SFT memorization diagnostic, not a generalization benchmark",
        "train_examples_sha256": hashlib.sha256(
            json.dumps(TRAIN, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "held_out_prompts_match_previous": [p for p, _ in VALIDATION] == HELD_OUT,
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "checkpoint_step": checkpoint["step"],
        "torch_version": str(torch.__version__),
        "model_config": checkpoint["config"],
        "train_config": checkpoint["train_config"],
        "sampled_loss_history": checkpoint["history"],
        "first_answer_token_window_coverage": first_token_window_coverage(TRAIN),
        "train_replies": train,
        "exact_train": sum(item["exact"] for item in train),
        "held_out_replies": val,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True, help="new run directory; never overwritten")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.steps < 1 or args.eval_interval < 1:
        p.error("steps and eval-interval must be positive")
    report = run(args.output_dir, args.device, args.steps, args.seed, args.eval_interval)
    path = Path(args.output_dir) / "report.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"exact training replies: {report['exact_train']}/4; wrote {path}")


if __name__ == "__main__":
    main()
