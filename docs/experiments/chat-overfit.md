# Tiny chat memorization diagnostic

## Question

Can a randomly initialized tiny GPT learn four short prompt/answer pairs using
the existing chat template and shifted assistant-only loss? This checks a
narrow training and generation path. It is deliberately trained and evaluated
on the **same four examples**, so it is not a validation or capability test.

## Setup

The [script](../../experiments/chat_overfit.py) trains from scratch on four
synthetic prompts: “Say red/blue/green/yellow.” The answers are the respective
color words. It uses a byte tokenizer, a 2-layer 64-dimensional model, context
64, 4 heads, dropout 0, AdamW with learning rate 0.003, and a full batch of all
four padded conversations. The system message is “Answer briefly.” Evaluation
greedily generates up to 16 tokens. Exact match requires both the correct
answer and the `<|end|>` token.

Unlike normal `training.sft`, this diagnostic uses complete padded examples,
not random windows, and it does not load a checkpoint. Success therefore does
not validate every part of the normal SFT pipeline. The two unseen prompts
are exploratory observations, not a representative held-out evaluation.

## First run

On Apple M5 / MPS with PyTorch 2.14.1, seed 0:

| Step | Training loss | Exact training replies |
|---:|---:|---:|
| 0 | 5.5782 | 0/4 |
| 100 | 0.0102 | 4/4 |
| 200 | 0.0041 | 4/4 |
| 300 | 0.0023 | 4/4 |
| 400 | 0.0015 | 4/4 |

At step 400 the model returned `yellow` to both unseen prompts, “Say purple.”
and “Repeat red.” It memorized the examples but did not follow these two
unseen instructions. This result does not identify why the earlier larger-data
model failed or prove anything about generalization beyond these observations.
The complete outputs are in [chat-overfit-m5.json](chat-overfit-m5.json).

## Reproduce

```bash
python -m experiments.chat_overfit --device auto --steps 400 \
  --eval-interval 100 --seed 0 --output checkpoints/chat-overfit.json
```

Use a fresh output filename. The script writes metrics and replies, not model
weights. Random seeds do not guarantee identical results on every device or
PyTorch version.
