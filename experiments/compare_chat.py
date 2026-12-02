"""Compare a base and SFT checkpoint on a fixed set of prompts."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from chat.template import CHAT_SPECIAL_TOKENS, normalize_messages, render_ids
from inference.chat import DEFAULT_SYSTEM
from inference.generate import load_model
from tokenizer import incremental_decoder
from utils import get_device, set_seed


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete(model, tok, prompt, max_tokens, chat=False, system=DEFAULT_SYSTEM,
             temperature=0, top_k=None, repetition_penalty=1.0, seed=None):
    """Return continuation and stopping reason, excluding the prompt."""
    if not prompt or max_tokens < 1:
        raise ValueError("prompt must be nonempty and max_tokens must be positive")
    if chat:
        missing = [token for token in CHAT_SPECIAL_TOKENS if token not in tok.special_tokens]
        if missing:
            raise ValueError("chat checkpoint is missing chat special tokens")
        ids = render_ids(normalize_messages([{"role": "user", "content": prompt}],
                                            system=system), tok, add_generation_prompt=True)
    else:
        ids = tok.encode(prompt + "\n\n")
    if len(ids) > model.block_size:
        raise ValueError("prompt exceeds model context; shorten it or choose a larger model")
    idx = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    pieces = []
    decoder = incremental_decoder(tok)
    stop = "token_limit"
    model.eval()
    if seed is not None:
        set_seed(seed)
    for out in model.generate_stream(idx, max_tokens, temperature=temperature,
                                     top_k=top_k, repetition_penalty=repetition_penalty):
        token = out[0, -1].item()
        if tok.is_special_id(token):
            stop = "special_token"
            break
        pieces.append(decoder.push(token))
    pieces.append(decoder.finish())
    return {"text": "".join(pieces), "stop": stop}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--chat", required=True)
    p.add_argument("--prompts", default="experiments/chat_prompts.json")
    p.add_argument("--output", required=True, help="new JSON file, never overwritten")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0, help="0 means greedy")
    p.add_argument("--top-k", type=int, default=0, help="0 disables top-k sampling")
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = p.parse_args()
    if args.tokens < 1:
        p.error("--tokens must be positive")
    if (not math.isfinite(args.temperature) or args.temperature < 0
            or args.top_k < 0 or not math.isfinite(args.repetition_penalty)
            or args.repetition_penalty <= 0):
        p.error("temperature must be finite and nonnegative, top-k nonnegative, "
                "and repetition penalty finite and positive")
    if Path(args.output).exists():
        p.error("output already exists")
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts:
        p.error("prompts must be a nonempty JSON array")
    if not 0 <= args.seed <= 2**63 - len(prompts):
        p.error("seed must be nonnegative and leave room for prompt offsets")
    device = get_device(args.device)
    base, base_tok = load_model(args.base, device)
    chat, chat_tok = load_model(args.chat, device)
    results = []
    for index, item in enumerate(prompts):
        prompt = item["prompt"]
        options = dict(temperature=args.temperature, top_k=args.top_k or None,
                       repetition_penalty=args.repetition_penalty, seed=args.seed + index)
        results.append({
            "category": item["category"], "prompt": prompt,
            "seed": args.seed + index,
            "base": complete(base, base_tok, prompt, args.tokens, **options),
            "chat": complete(chat, chat_tok, prompt, args.tokens, chat=True, **options),
        })
    report = {
        "base_sha256": file_hash(args.base), "chat_sha256": file_hash(args.chat),
        "prompts_sha256": file_hash(args.prompts), "device": str(device),
        "torch_version": torch.__version__, "max_new_tokens": args.tokens,
        "decoding": "greedy" if args.temperature == 0 else "sampled",
        "temperature": args.temperature, "top_k": args.top_k or None,
        "repetition_penalty": args.repetition_penalty, "seed": args.seed,
        "chat_system": DEFAULT_SYSTEM, "results": results,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
