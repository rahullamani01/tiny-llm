# Random windows vs conversation batches

## Question

On the four-example synthetic chat task, does sampling complete conversations
help a tiny GPT memorize its training replies compared with the current
random-window sampler?

The [sampler audit](sft-sampler-audit.md) found uneven exposure and windows
crossing conversation boundaries on this task. This experiment tests an
alternative **without changing production SFT**.

## Method

- Same four training examples and two exploratory unseen prompts as the
  [memorization diagnostic](chat-overfit.md).
- Two-layer, 64-dimensional byte model, block size 64, 4 heads, dropout 0.
- 400 AdamW updates at learning rate 0.003, weight decay 0.01, batch size 4.
- For each seed, both models start from the same seeded initialization.
  Separate local RNGs sample either actual `get_sft_batch` random windows or
  four complete, independently sampled conversations padded within the batch.
- Each complete conversation fits within the model context in this toy task.
  The experimental approach does not define a policy for longer conversations.
- Training exact match requires the correct reply **and** the end token.
  Evaluation uses greedy generation and the full-conversation training loss.

## Results

Apple M5 / MPS, PyTorch 2.14.1. Full replies, exposure counts, losses and
configuration are in
[sft-batching-comparison-m5.json](sft-batching-comparison-m5.json).

| Seed | Random-window exact train | Conversation-batch exact train |
|---:|---:|---:|
| 0 | 3/4 | 4/4 |
| 1 | 3/4 | 4/4 |
| 2 | 2/4 | 4/4 |

For seed 0, the yellow end token occurred in 23 random-window training rows
versus 395 conversation-batch rows. Counts are actual training exposures; a
random window can contain targets from multiple conversations.

The conversation-batch models still produced incorrect or incomplete replies
to the two exploratory unseen prompts. This is memorization of four examples,
not evidence of generalization or better broad chat quality.

## Important limitations

The methods have equal update counts and batch sizes, **not equal compute,
input slots, or supervised-token budgets**. Each random window has 64 input
slots; padded complete conversations use 37. For seed 0 the runs processed
102,400 versus 59,200 input slots and approximately 14,949 versus 8,753
supervised target occurrences. Input slots include padding and are not a
measurement of FLOPs or runtime. The sampler, boundaries, padding and exposure
all change together, so the result does not identify a single cause.

Only three seeds and four short synthetic examples were tested. Seeds do not
guarantee identical results across hardware or PyTorch versions. A practical
next step is to design and test a safe long-conversation policy, then compare
with matched resource budgets and a genuinely held-out dataset.

## Reproduce

```bash
python -m experiments.compare_sft_batches --device auto --steps 400 \
  --batch-size 4 --seeds 0 1 2 --output checkpoints/sft-batch-comparison.json
```

Use a new output path. This experiment saves metrics and replies, not model
weights. It is a diagnostic, not a production training mode.
