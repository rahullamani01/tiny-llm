# Longer byte-model training experiment

## Question

Does a longer run improve full-holdout prediction loss and fixed-prompt replies
for the existing tiny byte model? This is a single exploratory run, not a
controlled scaling study.

## Setup

We used the same 2,700 training conversations and 300-conversation held-out
set as the [100-step byte smoke run](byte-tokenizer.md), on Apple M5 / MPS with
PyTorch 2.14.1 and seed 0. Architecture and batch: 2 layers, 128 dimensions,
4 heads, 128-byte context, batch 8. This run trained **1,000 base steps and
1,000 SFT steps** from scratch, with 100 warmup steps for each stage. The short
run used 100 steps per stage and 10 warmup steps.

The training configurations, histories, dataset hashes and checkpoint hashes
are in [byte-long-training.json](byte-long-training.json). The weights and data
are local and git-ignored. Source code for training was commit `07ec6c1`.
Training-time SFT evaluation now uses fixed sampling seeds, unlike the short
run, so those sampled histories should not be compared directly.
The saved SFT `train_config.tokenizer` says `bpe` because that was the CLI
default, but this run inherited its actual **byte** tokenizer from the base
checkpoint; the checkpoint's tokenizer state verifies it. New runs record the
actual tokenizer type separately from the requested CLI option.

## Full holdout

The same [full-conversation evaluator](full-chat-evaluation.md) scored both
checkpoints on the exact same held-out file and 79,404 assistant target tokens:

| Run | Base + SFT steps | Loss, nats/token | Per-token perplexity |
|---|---:|---:|---:|
| Earlier smoke | 100 + 100 | 2.5877 | 13.30 |
| Longer | 1,000 + 1,000 | 1.9708 | 7.18 |

The longer run's [full report](byte-long-holdout.json) identifies the inputs
by SHA-256. These are teacher-forced byte-token losses including assistant end
tokens, not measures of factual correctness or conversational quality. The
training schedules and evaluation-sampling behavior also differ between runs;
this is not a clean causal attribution to step count alone.

## Generated replies

We used the same five handcrafted prompts, 96-token limit and seeds as the
[previous inspection](byte-chat-generation.md). The
[greedy outputs](byte-long-greedy.json) repeatedly generate “the”; the
[sampled outputs](byte-long-sampled.json) are more varied but mostly
nonsensical. All 20 base/chat completions across both decoding settings reached
the token limit. None of the five sampled chat replies meaningfully answered
its prompt on inspection.

The full-holdout loss improved, but this small prompt check does not show useful
chat behavior. Five prompts, one seed and one small dataset are insufficient to
generalize; prompts may overlap semantically with training. More compute or
longer training alone is not proven to be the solution.

## Reproduce

Prepare the same data as described in [chat-phase.md](chat-phase.md), verify
its hashes against the training report, and use fresh output paths:

```bash
python -m training.train --data data/cache/phase-chat-base.txt \
  --out checkpoints/phase-byte-long/base.pt --tokenizer byte \
  --block-size 128 --n-embd 128 --n-head 4 --n-layer 2 --batch-size 8 \
  --max-steps 1000 --warmup-steps 100 --eval-interval 250 --eval-iters 10 \
  --seed 0 --device mps --sample-tokens 0 --no-plot

python -m training.sft --data data/cache/phase-chat-train.jsonl \
  --val-data data/cache/phase-chat-val.jsonl --init-from checkpoints/phase-byte-long/base.pt \
  --out checkpoints/phase-byte-long/chat.pt --block-size 128 --n-embd 128 \
  --n-head 4 --n-layer 2 --batch-size 8 --max-steps 1000 --warmup-steps 100 \
  --eval-interval 250 --eval-iters 10 --eval-seed 0 --seed 0 --device mps --no-plot

python -m inference.evaluate_chat --ckpt checkpoints/phase-byte-long/chat-best.pt \
  --data data/cache/phase-chat-val.jsonl --device mps \
  --output checkpoints/phase-byte-long/full-eval.json

python -m experiments.compare_chat --base checkpoints/phase-byte-long/base.pt \
  --chat checkpoints/phase-byte-long/chat-best.pt --device mps --tokens 96 \
  --temperature 0 --seed 42 --output checkpoints/phase-byte-long/greedy.json

python -m experiments.compare_chat --base checkpoints/phase-byte-long/base.pt \
  --chat checkpoints/phase-byte-long/chat-best.pt --device mps --tokens 96 \
  --temperature 0.8 --top-k 40 --repetition-penalty 1.1 --seed 42 \
  --output checkpoints/phase-byte-long/sampled.json
```

The two generation settings were run concurrently with full-holdout
evaluation; no runtime or speed comparison is reported.
