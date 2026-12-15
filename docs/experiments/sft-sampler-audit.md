# SFT random-window sampler audit

## Question

What does the **actual** `get_sft_batch` sampler expose on the four-example
task from [normal-sft-overfit.md](normal-sft-overfit.md)? The previous report
counted possible initial windows, not actual sampled windows. This diagnostic
calls the real sampler with the same encoded labels and uses synthetic position
IDs to recover each sampled start. It does not train or change the sampler.

## Setup and results

With the four conversations in their original order, a 140-token concatenated
stream, block size 64, batch size 4, seed 0 and PyTorch 2.14.1 on CPU, we
sampled 20,000 windows:

| Training prompt | Windows predicting first answer byte | Of those, full user prompt present | Windows predicting end token |
|---|---:|---:|---:|
| Say red. | 7,332 | 4,710 | 8,119 |
| Say blue. | 16,073 | 13,138 | 16,859 |
| Say green. | 11,614 | 11,614 | 10,260 |
| Say yellow. | 1,836 | 1,836 | 262 |

Counts overlap: one window can contain supervised targets from multiple
conversations. The report also counts supervised target occurrences (answer
bytes plus end token), not unique examples.

All 20,000 windows crossed a conversation boundary, defined here as the
input/target span containing tokens on both sides of a boundary. Zero initial
windows needed the sampler's “no supervised token” fallback. The yellow end
token was exposed in about 1.3% of these sampled windows. This asymmetry is
specific to this short dataset, ordering and context size; it should not be
assumed for other datasets. It is a plausible explanation to test, **not proof**
that the sampler caused the earlier generation failures.

Full counts and settings: [sft-sampler-audit.json](sft-sampler-audit.json).

## Reproduce

```bash
python -m experiments.sft_sampler_audit --windows 20000 --batch-size 4 \
  --block-size 64 --seed 0 --output checkpoints/sampler-audit.json
```

Use a new output filename. A local generator keeps the audit independent of
the global training RNG. Initial fallback decisions are inspected using a
cloned generator; final window starts come from the real sampler output.
Exact samples may vary across PyTorch versions. This synthetic task is not
a model-quality benchmark.

## Next question

Test a conversation-aware batching alternative against this sampler on the
same task and seeds, measuring exposure, generated replies, and costs. Do not
replace the production path based on this audit alone.
