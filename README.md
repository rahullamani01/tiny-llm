# tiny-llm

[![tests](https://github.com/rahullamani01/tiny-llm/actions/workflows/tests.yml/badge.svg)](https://github.com/rahullamani01/tiny-llm/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rahullamani01/tiny-llm/blob/main/notebooks/train_chat_colab.ipynb)

A tiny GPT built from scratch in PyTorch to learn how LLMs work: tokenizer,
embeddings, causal self-attention, transformer blocks, training, and sampling —
all in readable modules with tests.

## Results

Reference run: char tokenizer, 4 layers, 128-dim, 4 heads, context 64, 5000
steps on the 1.1 MB tiny-Shakespeare corpus (CPU/MPS friendly, ~0.82M params).

| train loss | val loss | val perplexity | parameters |
|---|---|---|---|
| 1.41 | 1.60 | 4.96 | 816,705 |

![training loss curve](assets/loss_curve.png)

Sample (temperature 0.8, top-k 40, seed 0):

```text
ROMEO:
Well, shall me in so any pity in cussion.

SICINIUS:
Ha!

YORK:
...
```

The point is the implementation, not the sample quality: every component is
small enough to read end to end and is covered by the test suite.

For a learning-oriented plan and suggested first experiments, see
[docs/learning-roadmap.md](docs/learning-roadmap.md).
For a reproducible small character-vs-BPE baseline, see
[docs/experiments/tokenizer-baseline.md](docs/experiments/tokenizer-baseline.md).
The [longer comparison](docs/experiments/tokenizer-long.md) adds learning curves,
multiple seeds and an estimated bits-per-byte metric.
See the [corrected chat-training experiment](docs/experiments/chat-phase.md)
for a candid first base-vs-SFT prompt inspection.
The [byte-model generation inspection](docs/experiments/byte-chat-generation.md)
compares greedy and seeded sampled replies.
The [longer byte-model run](docs/experiments/longer-byte-training.md) compares
held-out loss and generated samples after additional training.
The [chat memorization diagnostic](docs/experiments/chat-overfit.md) checks
whether a tiny model can learn a handful of deliberately repeated examples.
The [normal SFT follow-up](docs/experiments/normal-sft-overfit.md) runs the
same task through the actual random-window training pipeline.
The [sampler audit](docs/experiments/sft-sampler-audit.md) measures window
exposure on that synthetic task.
The [batching comparison](docs/experiments/sft-batching-comparison.md) tests a
conversation-aware alternative on the same tiny task.
The [long-conversation chunk prototype](docs/experiments/conversation-chunks.md)
explores context and target coverage without changing production SFT.

## Roadmap
- [x] Character tokenizer
- [x] BPE tokenizer (optional)
- [x] Bigram baseline
- [x] Embeddings + position information
- [x] Self-attention
- [x] Multi-head attention
- [x] Transformer block
- [x] Stacked blocks -> Tiny GPT
- [x] Training
- [x] Text generation (temperature, top-k, top-p, repetition penalty, streaming)
- [x] Chat SFT: special tokens, masked loss, JSONL data and streaming chat CLI
- [x] Web chat demo: FastAPI SSE streaming API and a browser UI
- [x] One-command training recipe and Colab notebook for a real chat checkpoint
- [x] Optional KV caching for generation
- [x] Optional rotary position embeddings (RoPE)
- [x] Cosine LR schedule, warmup, gradient clipping
- [x] Gradient accumulation and AdamW weight decay
- [x] Resumable training, best-checkpoint tracking and early stopping
- [x] Evaluation (loss and perplexity)
- [x] Optional weight tying
- [x] Continuous integration

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/download.py
python -m training.train
```

## Training

Default run (5000 steps, cosine schedule with 100-step warmup, gradient clipping):
```bash
python -m training.train
```

Useful options:
```bash
# smaller/faster run
python -m training.train --max-steps 2000 --batch-size 16 --lr 5e-4

# share the token embedding and output projection
python -m training.train --tie-weights

# train with rotary position embeddings (from scratch)
python -m training.train --pos-embedding rope --out checkpoints/tinygpt-rope.pt

# disable the LR schedule or force a device
python -m training.train --lr-schedule none --device cpu

# simulate a larger batch on a small GPU (8 x 4 = 32 sequences per update)
python -m training.train --batch-size 8 --grad-accum-steps 4

# change AdamW weight decay (default 0.01; 0 disables it)
python -m training.train --weight-decay 0.05

# stop after 3 evaluations without validation improvement
python -m training.train --patience 3

# extend a finished run
python -m training.train --resume --max-steps 8000
```

`--grad-accum-steps` averages gradients over several micro-batches before one
optimizer update, so the effective batch is `batch-size * grad-accum-steps`.
The math is equivalent to one larger batch and the memory cost stays that of a
single micro-batch.

Checkpoints are written next to `--out` (default `checkpoints/tinygpt.pt`):
- `tinygpt.pt` — latest model plus optimizer/step/history, used by `--resume`
- `best.pt` — best validation loss seen so far
- `history.json` — loss history used for the training curve

Checkpoint writes replace the previous file only after the new write succeeds.
Only load checkpoints you trust: PyTorch checkpoint loading can execute code.

### BPE tokenizer

The default tokenizer is character-level. A BPE vocabulary is optional and
usually gives ~2x shorter sequences on Shakespeare:

```bash
# learn 512 tokens (65 characters + 447 merges)
python -m tokenizer.train_bpe --vocab-size 512 --out checkpoints/bpe.json

# train with it
python -m training.train --tokenizer bpe --vocab-file checkpoints/bpe.json \
    --out checkpoints/tinygpt-bpe.pt

# resume with the same vocabulary
python -m training.train --resume --tokenizer bpe --vocab-file checkpoints/bpe.json \
    --out checkpoints/tinygpt-bpe.pt --max-steps 8000
```

If `--vocab-file` does not exist, training learns one from the corpus and saves
it next to `--out`. `--bpe-max-chars` controls how much text is used to learn
merges (default 100k). Checkpoints store the tokenizer state, so generation and
evaluation load the right one automatically.

Resuming requires the same data/vocabulary and architecture; pass `--tie-weights`
again if the original run used it, and pass the same `--tokenizer`/`--vocab-file`
for BPE runs. The LR schedule is recalculated from `--max-steps`, so extending a
run starts a fresh decay from the current step.

### UTF-8 byte tokenizer

Use `--tokenizer byte` with `training.train` or `training.sft` to encode text as
UTF-8 bytes with a fixed vocabulary of 256 tokens. Unlike the character and
character-based BPE tokenizers, it can encode unseen Unicode characters without
learning them from the validation set. Chat special tokens are added separately.
This is **not byte-level BPE**: byte sequences are often longer, so the same
context length covers less text. Invalid UTF-8 generated by a model is decoded
with replacement characters. Existing checkpoints keep their own tokenizer.

```bash
python -m training.train --tokenizer byte --out checkpoints/tinygpt-byte.pt
python -m training.sft --data data/chat_example.jsonl --tokenizer byte \
    --out checkpoints/tinygpt-byte-chat.pt
```

See [docs/experiments/byte-tokenizer.md](docs/experiments/byte-tokenizer.md) for
the initial full-holdout smoke run.

## Chat (SFT)

Fine-tune a model on JSONL conversations and talk to it in the terminal:

```bash
# train from scratch on the tiny example data (pipeline smoke test)
python -m training.sft --data data/chat_example.jsonl \
    --tokenizer bpe --vocab-size 512 --out checkpoints/tinygpt-chat.pt

# or start from an existing Base checkpoint; pass the Base architecture, and
# chat special tokens plus resized embedding/output rows are added automatically
python -m training.sft --data data/chat_example.jsonl \
    --init-from checkpoints/tinygpt-bpe.pt \
    --block-size 64 --n-embd 128 --n-head 4 --n-layer 4 \
    --out checkpoints/tinygpt-chat.pt

python -m inference.chat --ckpt checkpoints/tinygpt-chat.pt
```

Each JSONL line is one conversation:

```json
{"system": "You are a helpful assistant.",
 "messages": [{"role": "user", "content": "Hi"},
              {"role": "assistant", "content": "Hello! How can I help?"}]}
```

The template is `<|system|>…<|end|>`, `<|user|>…<|end|>`,
`<|assistant|>…<|end|>`. During SFT every token is an input, but only assistant
content and the closing `<|end|>` token are trained; system/user text is masked
with `-100`. The chat CLI keeps multi-turn history, trims old turns to the
context window, streams replies, and supports `/system`, `/reset`, `/temp`,
`/topk`, `/topp`, `/penalty`, and `/tokens`.

SFT now predicts the next token correctly; older SFT checkpoints used an
incorrect same-token objective and should be retrained, not resumed.

`data/chat_example.jsonl` only has 10 conversations, so it proves the plumbing
rather than producing a useful assistant. If a split is shorter than
`--block-size`, SFT automatically uses smaller windows for batching. For a model that can actually chat,
scale to 10–30M parameters, use a 256–512 token context, and train on a real
instruction dataset such as TinyStories-Instruct plus a small PersonaChat/Dolly
subset. See [docs/chat.md](docs/chat.md) for the full workflow, dataset and
scaling notes.

### Train a real checkpoint

The example JSONL only tests the pipeline. To train something worth serving:

```bash
./scripts/train_chat.sh                  # ~14M params, GPU recommended
PROFILE=tiny ./scripts/train_chat.sh     # ~2–3M params, CPU-friendly
```

The script downloads Alpaca, converts it to chat JSONL + plain text, pretrains a
Base model, runs assistant-only SFT, and prints the chat/serve commands. Outputs
land in `checkpoints/chat/` (`base.pt`, `chat.pt`, `chat-best.pt`, `bpe.json`).
Everything is configurable with environment variables:

```bash
DATA_SOURCE=dolly DATA_LIMIT=15000 BASE_STEPS=2500 SFT_STEPS=2000 \
    PROFILE=small DEVICE=cuda ./scripts/train_chat.sh
```

Or open [`notebooks/train_chat_colab.ipynb`](notebooks/train_chat_colab.ipynb)
in Colab and run it on a free GPU. See
[docs/train_chat.md](docs/train_chat.md) for data formats, profiles, expected
quality and troubleshooting.

## Web demo

The same SFT checkpoint can be served over HTTP with a small browser UI:

```bash
pip install fastapi uvicorn
python -m server.app --ckpt checkpoints/tinygpt-chat.pt
# open http://127.0.0.1:8000
```

What it does:

- `POST /api/chat` streams tokens as Server-Sent Events (`data: {"token": ...}`)
  and ends with `data: {"done": true, "content": "..."}`.
- `GET /api/health` reports parameter count, context size and vocabulary.
- The UI has multi-turn history, a stop button, a settings drawer (system
  prompt, temperature, top-k, max tokens, KV cache) and saves settings locally.
- Generation is serialized with a lock because there is one shared model
  instance.
- `server/chat.py` holds the validation and streaming core without importing
  FastAPI, so it is testable on its own.

Flags: `--host`, `--port`, `--system`, `--device`, `--no-kv-cache`.

Honest note: the UI is polished, but the model behind it is still the 10-file
toy SFT run unless you train on real instruction data. The demo shows the full
serving path — prompt rendering, SSE streaming, stop/abort, sampling controls —
not a ChatGPT-quality assistant.

## Evaluate
```bash
python -m inference.evaluate
python -m inference.evaluate --split train --iters 200
python -m inference.evaluate --ckpt checkpoints/best.pt --batch-size 16
```

This prints cross-entropy loss and perplexity on the chosen split.

For a chat checkpoint and held-out conversation JSONL, evaluate every assistant
target with:

```bash
python -m inference.evaluate_chat --ckpt checkpoints/chat/chat-best.pt \
    --data data/cache/chat-val.jsonl --output checkpoints/chat/validation-report.json
```

See [docs/experiments/full-chat-evaluation.md](docs/experiments/full-chat-evaluation.md)
for the scoring method and its limitations.

## Generate text

One-shot generation (defaults: `temperature=0.8`, `top-k=40`):
```bash
python -m inference.generate --prompt $'ROMEO:\n' --tokens 300
```

Sampling knobs:
```bash
# use a BPE checkpoint
python -m inference.generate --ckpt checkpoints/tinygpt-bpe.pt --prompt $'ROMEO:\n'

# nucleus sampling instead of top-k
python -m inference.generate --prompt $'ROMEO:\n' --top-p 0.9 --top-k 0

# greedy / deterministic
python -m inference.generate --prompt $'ROMEO:\n' --temperature 0

# discourage repeats and make runs reproducible
python -m inference.generate --prompt $'ROMEO:\n' --repetition-penalty 1.1 --seed 0

# print each token as soon as it is sampled
python -m inference.generate --prompt $'ROMEO:\n' --stream

# reuse attention keys/values between decoding steps
python -m inference.generate --prompt $'ROMEO:\n' --kv-cache
```

Interactive streaming REPL — type a prompt, the model continues the running
context. Use `/help` to change the sampling settings live, `/reset` to start
over, and `/quit` to exit:
```bash
python -m inference.repl
```

### KV caching (optional)

By default each decoding step recomputes the whole context. `--kv-cache` stores
each layer's keys and values and forwards only the newest token:

```bash
python -m inference.generate --prompt $'ROMEO:\n' --tokens 200 --kv-cache
python -m inference.generate --prompt $'ROMEO:\n' --stream --kv-cache
python -m inference.repl --kv-cache
```

In Python, use `model.generate(idx, 200, use_cache=True)` or inspect the cache
directly with `logits, loss, past = model(idx, use_cache=True)`.

Each layer caches keys/values shaped `[batch, heads, cached_tokens, head_size]`.
Because the model uses learned absolute positions, attention masks by the
absolute query position. When the context window slides, the cache is rebuilt
from the retained tokens, so cached and uncached output stay identical even
beyond `block_size`; the speedup applies while the sequence fits in the window.

Benchmark both paths on the same workload:

```bash
python -m experiments.kv_cache_benchmark --prompt-tokens 128 --tokens 128
```

See [docs/kv_cache.md](docs/kv_cache.md) for the forward-path diagram, tensor
shapes, mask derivation, context-window policy, measured numbers and the
cache-memory formula.

### Position embeddings: learned vs RoPE

Models use learned absolute positions by default. Add `--pos-embedding rope` to
rotate each head's queries and keys instead, which removes the position table
and makes attention depend on relative distance:

```bash
python -m training.train --pos-embedding rope --out checkpoints/tinygpt-rope.pt
python -m inference.generate --ckpt checkpoints/tinygpt-rope.pt --kv-cache
```

The choice is saved in the checkpoint, so inference and evaluation pick the
right scheme automatically. RoPE models must be trained from scratch; resuming
with a different `--pos-embedding` is rejected, and existing learned-position
checkpoints keep working unchanged. RoPE requires an even head size and works
with KV caching because cached keys are stored already rotated.

See [docs/rope.md](docs/rope.md) for the rotation math, relative-position
property, cache interaction, and tests.

## Tests
```bash
python -m tests.run_all
```

The same suite runs in GitHub Actions on every push and pull request.

## Project layout
```
data/         training text, chat examples, instruction-data conversion
chat/         chat template, special tokens, SFT label construction
tokenizer/    char + BPE tokenizers, special tokens, vocabulary state
model/        embeddings, attention, RoPE, transformer, model, sampling
training/     dataset batching, schedules, evaluation, training + SFT loops
inference/    text generation, streaming, chat CLI, REPL, evaluation
server/       FastAPI chat app and streaming event core
web/          static chat UI (HTML, CSS, JS)
scripts/      one-command chat training recipe
notebooks/    Colab notebook for GPU training and serving
experiments/  attention visualization, temperature test, KV-cache benchmark
docs/         KV-cache, RoPE and chat/SFT design notes
checkpoints/  saved weights (git-ignored)
utils.py      device selection and seeding
checkpoint.py checkpoint save/load
```
