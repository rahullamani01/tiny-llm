# Experimental conversation-aware chunk policy

This is a **prototype**, not a new production SFT mode. It explores how to split
long conversations without joining unrelated conversations or scoring overlap
targets multiple times.

## Policy

1. Encode each conversation separately using the existing chat template.
2. Partition target positions (starting at position 1) into intervals of at
   most `stride` tokens.
3. For each interval, include preceding input context up to `block_size`. Mask
   prefix targets, as well as system, user and role labels. Assistant content
   and end tokens in the assigned interval remain supervised.
4. Skip intervals with no supervised targets. Never cross a conversation
   boundary. The helper yields variable-length lists; it does not batch, pad,
   train, or select among chunks.

Thus, over a complete pass, every supervised target is assigned exactly once
and no target at position 0 can be predicted. Context may be truncated at the
left. With `stride == block_size`, the first target in a full later interval
has only one preceding input token; using a smaller stride gives more overlap
but repeats more input computation. Neither setting guarantees the full user
prompt remains visible. The exact policy is tested on short, long, Unicode and
multi-turn examples, including end tokens.

## Local dataset coverage

Using the 2,700-conversation training file from
[chat-phase.md](chat-phase.md), a UTF-8 byte tokenizer and block size 128:

| Stride | Chunks | Input token slots (overlap included) | Supervised targets | Conversations with at least one truncated-context chunk |
|---:|---:|---:|---:|---:|
| 64 | 13,912 | 1,776,504 | 721,513 | 2,520 |
| 128 | 8,626 | 1,100,600 | 721,513 | 2,520 |

These are coverage counts, not timings, FLOPs, or model-quality results.
“Truncated context” means that at least one supervised chunk starts after the
beginning of its conversation; it does not measure whether a particular user
prompt was missing. Input slots exclude batch padding. The dataset and weights
remain local; reports contain only aggregate statistics and a data hash.

Reports: [stride 64](conversation-chunks-train.json),
[stride 128](conversation-chunks-train-stride128.json).

## Reproduce

```bash
python -m experiments.conversation_chunks --data data/cache/phase-chat-train.jsonl \
  --block-size 128 --stride 64 --output checkpoints/chunk-coverage.json
```

Use a fresh output path. This audit uses byte tokenization and per-conversation
system fields; it does not use an external tokenizer or fallback system prompt.

## Before integrating with SFT

Define chunk-sampling weights for long conversations, padding and batch
construction, evaluation and resume semantics, and how to handle conversations
with no assistant targets. Then compare training and held-out behavior against
the existing sampler under measured resource budgets. Coverage alone does not
show that the policy improves model quality.
