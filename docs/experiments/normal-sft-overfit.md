# Four-example task through normal SFT

## Question and method

Can the normal `training.sft` CLI memorize the four synthetic examples used
in the [full-conversation diagnostic](chat-overfit.md)? The new
`experiments.normal_sft_overfit` script writes those same examples as JSONL,
uses the normal random-window sampler, trains from scratch, reloads the **latest
checkpoint**, and checks greedy replies. It also supplies two separate
validation conversations for the prior unseen prompts. Their expected answers
are used only for validation loss, not updates.

Both diagnostics use byte tokens, a 2-layer, 64-dimensional model, context 64,
4 heads, dropout 0, AdamW at learning rate 0.003, seed 0, and 400 updates.
The full-conversation diagnostic uses a padded batch containing all four
examples every update; the normal pipeline samples four random windows from
concatenated conversations. Other training/evaluation details differ too.
This is not an isolated causal comparison of just one variable.

## Result

The recorded run on Apple M5 / MPS, PyTorch 2.14.1, produced:

| Measurement | Full-conversation diagnostic | Normal SFT |
|---|---:|---:|
| Exact training replies at step 400 | 4/4 | 2/4 |
| Example failure | none on training examples | “green” → “greeeeeen”; “yellow” → “red” |

The normal SFT sampled training loss fell from 5.5742 to 0.1163, while its
sampled validation loss rose from 5.5755 to 7.3053. Since the validation set
has only two examples and the model is intentionally overfitting, these values
are not estimates of broad chat quality. The *latest* checkpoint at step 400
was inspected for memorization; the validation-selected best checkpoint was
at step 0 and is not the checkpoint used for the reply results.

The held-out replies were “blue” for “Say purple.” and “red” for “Repeat
red.” The first is wrong; the second matches its expected answer. Two prompts
are far too few to conclude generalization.

## Window coverage observation

The concatenated training stream has 140 tokens and context size 64. For
each answer, the script counts **possible initial uniformly sampled windows**
that predict its first byte. It also counts those windows containing its user
role and full user content:

| Training prompt | Candidate windows | With full user prompt |
|---|---:|---:|
| Say red. | 28 | 18 |
| Say blue. | 61 | 50 |
| Say green. | 44 | 44 |
| Say yellow. | 7 | 7 |

This reveals uneven potential exposure and some windows missing the full
prompt. These are not measured training frequencies: fallback sampling for
windows without supervised targets changes the distribution, and coverage of
the first answer byte alone does not capture every training signal. It is a
plausible issue to investigate, not proof of the cause of the reply failures.

Two earlier runs with the same seed and settings on this machine also achieved
2/4 exact replies, but their loss values and one incorrect string varied.
Seeding does not guarantee exact MPS reproducibility.

Full checkpoint metadata, sampled histories, coverage counts and replies are
in [normal-sft-overfit-m5.json](normal-sft-overfit-m5.json). Checkpoints and
generated data remain local and git-ignored.

## Reproduce

From the repository root, use a **new** output directory:

```bash
python -m experiments.normal_sft_overfit \
  --output-dir checkpoints/normal-sft-overfit-new --device auto \
  --steps 400 --eval-interval 100 --seed 0
```

The directory contains the synthetic JSONL, training log, checkpoints and
`report.json`. It is never overwritten. A useful follow-up is to measure
actual sampled-window frequencies and test a conversation-aware batching
approach before changing the main training path.
