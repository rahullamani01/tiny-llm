"""Check whether a tiny model can memorize four short chat examples."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch

from chat.template import CHAT_SPECIAL_TOKENS, END, PAD, build_sft_example, render_ids, normalize_messages
from model.model import TinyGPT
from tokenizer import ByteTokenizer, incremental_decoder
from utils import get_device, set_seed

SYSTEM = "Answer briefly."
TRAIN = [
    ("Say red.", "red"),
    ("Say blue.", "blue"),
    ("Say green.", "green"),
    ("Say yellow.", "yellow"),
]
HELD_OUT = ["Say purple.", "Repeat red."]


def make_batch(tok, device):
    """Pad full conversations; supervise assistant content and end only."""
    examples = [
        build_sft_example([{"role": "user", "content": prompt},
                           {"role": "assistant", "content": answer}], tok, system=SYSTEM)
        for prompt, answer in TRAIN
    ]
    width = max(len(ids) - 1 for ids, _ in examples)
    x = torch.full((len(examples), width), tok.special_id(PAD), dtype=torch.long)
    y = torch.full((len(examples), width), -100, dtype=torch.long)
    for row, (ids, labels) in enumerate(examples):
        x[row, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[row, :len(labels) - 1] = torch.tensor(labels[1:])
    return x.to(device), y.to(device)


def generate_reply(model, tok, prompt, device, max_tokens=16):
    ids = render_ids(normalize_messages([{"role": "user", "content": prompt}],
                                         system=SYSTEM), tok, add_generation_prompt=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    decoder = incremental_decoder(tok)
    pieces, stop = [], "token_limit"
    for out in model.generate_stream(x, max_tokens, temperature=0):
        token = out[0, -1].item()
        if tok.is_special_id(token):
            stop = END if token == tok.special_id(END) else "other_special"
            break
        pieces.append(decoder.push(token))
    pieces.append(decoder.finish())
    return {"text": "".join(pieces), "stop": stop}


def evaluate(model, tok, x, y, device):
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _, loss = model(x, y)
            train = []
            for prompt, expected in TRAIN:
                result = generate_reply(model, tok, prompt, device)
                train.append({"prompt": prompt, "expected": expected, **result,
                              "exact": result["text"] == expected and result["stop"] == END})
            held_out = [{"prompt": p, **generate_reply(model, tok, p, device)}
                        for p in HELD_OUT]
            return {"loss": loss.item(), "exact_train": sum(r["exact"] for r in train),
                    "train": train, "held_out": held_out}
    finally:
        model.train(was_training)


def run(steps=400, eval_interval=100, seed=0, device="cpu"):
    if steps < 1 or eval_interval < 1:
        raise ValueError("steps and eval_interval must be positive")
    device = get_device(str(device))
    set_seed(seed)
    tok = ByteTokenizer(CHAT_SPECIAL_TOKENS)
    model = TinyGPT(tok.vocab_size, block_size=64, n_embd=64, n_head=4,
                    n_layer=2, dropout=0.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    x, y = make_batch(tok, device)
    history = [{"step": 0, **evaluate(model, tok, x, y, device)}]
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        if step % eval_interval == 0 or step == steps:
            history.append({"step": step, **evaluate(model, tok, x, y, device)})
            print(f"step {step}: loss {history[-1]['loss']:.4f}, "
                  f"exact training replies {history[-1]['exact_train']}/4", flush=True)
    return {
        "purpose": "training-set memorization diagnostic; not a generalization benchmark",
        "config": {"steps": steps, "eval_interval": eval_interval, "seed": seed,
                   "device": str(device), "block_size": 64, "n_embd": 64,
                   "n_head": 4, "n_layer": 2, "dropout": 0.0, "lr": 0.003,
                   "optimizer": "AdamW", "weight_decay": 0.01},
        "training_examples_sha256": hashlib.sha256(
            json.dumps(TRAIN, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "system": SYSTEM, "torch_version": str(torch.__version__),
        "python_version": platform.python_version(), "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="new JSON report; never overwritten")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        parser.error("output already exists")
    if args.steps < 1 or args.eval_interval < 1:
        parser.error("steps and eval-interval must be positive")
    report = run(args.steps, args.eval_interval, args.seed, args.device)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
