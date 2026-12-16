"""Compare random windows and full-conversation batches on a tiny task."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from chat.template import CHAT_SPECIAL_TOKENS
from experiments.chat_overfit import TRAIN, evaluate, make_batch
from experiments.sft_sampler_audit import example_spans
from model.model import TinyGPT
from tokenizer import ByteTokenizer
from training.sft import get_sft_batch
from utils import get_device, set_seed


def train_one(method, seed, steps, batch_size, device):
    """Train one model; full-conversation batching is experimental only."""
    if method not in ("window", "conversation"):
        raise ValueError("unknown batching method")
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch size must be positive")
    set_seed(seed)
    device = get_device(str(device))
    tok = ByteTokenizer(CHAT_SPECIAL_TOKENS)
    model = TinyGPT(tok.vocab_size, block_size=64, n_embd=64, n_head=4,
                    n_layer=2, dropout=0.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    full_x, full_y = make_batch(tok, device)
    ids, labels, spans = example_spans()
    data_rng = torch.Generator().manual_seed(seed + 1000)
    first = evaluate(model, tok, full_x, full_y, device)
    exposure = [{"prompt": s["prompt"], "first_answer": 0, "full_user": 0,
                 "end_token": 0} for s in spans]
    input_slots = target_tokens = 0
    for _ in range(steps):
        model.train()
        if method == "window":
            # Replay sampling with a cloned generator and positional IDs to
            # measure starts, without changing the actual training draws.
            probe = torch.Generator()
            probe.set_state(data_rng.get_state())
            indexed, _ = get_sft_batch(torch.arange(len(ids)), labels, 64, batch_size,
                                       "cpu", generator=probe)
            x, y = get_sft_batch(ids, labels, 64, batch_size, device, generator=data_rng)
            for start in indexed[:, 0].tolist():
                for span, row in zip(spans, exposure):
                    if start < span["first_answer"] <= start + 64:
                        row["first_answer"] += 1
                        row["full_user"] += int(start <= span["user"])
                    row["end_token"] += int(start < span["end"] <= start + 64)
        else:
            rows = torch.randint(len(TRAIN), (batch_size,), generator=data_rng)
            x, y = full_x[rows.to(device)], full_y[rows.to(device)]
            for index in rows.tolist():
                exposure[index]["first_answer"] += 1
                exposure[index]["full_user"] += 1
                exposure[index]["end_token"] += 1
        input_slots += x.numel()
        target_tokens += int((y != -100).sum().item())
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
    return {
        "method": method, "seed": seed, "steps": steps,
        "initial": first, "final": evaluate(model, tok, full_x, full_y, device),
        "input_slots_including_padding": input_slots,
        "supervised_target_occurrences": target_tokens,
        "exposure": exposure,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="new JSON report")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    path = Path(args.output)
    if path.exists():
        p.error("output already exists")
    if args.steps < 1 or args.batch_size < 1 or any(s < 0 or s >= 2**63 - 1000 for s in args.seeds):
        p.error("steps and batch size must be positive; seeds must be nonnegative and bounded")
    device = get_device(args.device)
    report = {
        "purpose": "synthetic memorization experiment; production SFT is unchanged",
        "device": str(device), "torch_version": str(torch.__version__),
        "train_examples_sha256": hashlib.sha256(
            json.dumps(TRAIN, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "config": {"steps": args.steps, "batch_size": args.batch_size,
                   "block_size": 64, "n_embd": 64, "n_head": 4, "n_layer": 2,
                   "dropout": 0.0, "optimizer": "AdamW", "lr": 0.003,
                   "weight_decay": 0.01, "data_seed_offset": 1000},
        "runs": [],
    }
    for seed in args.seeds:
        for method in ("window", "conversation"):
            print(f"seed {seed}, {method}...", flush=True)
            result = train_one(method, seed, args.steps, args.batch_size, device)
            report["runs"].append(result)
            print(f"  exact train replies: {result['final']['exact_train']}/4", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
