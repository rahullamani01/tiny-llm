"""Checks for the controlled chat memorization experiment."""
import math

import torch

from chat.template import CHAT_SPECIAL_TOKENS, END
from experiments.chat_overfit import TRAIN, make_batch, run
from tokenizer import ByteTokenizer


def test_overfit_batch_shifts_targets_and_masks_padding():
    tok = ByteTokenizer(CHAT_SPECIAL_TOKENS)
    x, y = make_batch(tok, "cpu")
    assert x.shape == y.shape
    for row, (_, answer) in enumerate(TRAIN):
        targets = y[row][y[row] != -100].tolist()
        assert targets == tok.encode(answer) + [tok.special_id(END)]
        mask = (y[row, :-1] != -100) & (y[row, :-1] != tok.special_id(END))
        assert torch.equal(y[row, :-1][mask], x[row, 1:][mask])


def test_overfit_short_run_is_finite_and_reproducible():
    first = run(steps=1, eval_interval=1, seed=1, device="cpu")
    second = run(steps=1, eval_interval=1, seed=1, device="cpu")
    assert len(first["history"]) == 2
    assert math.isfinite(first["history"][-1]["loss"])
    assert first["history"] == second["history"]
    assert len(first["history"][-1]["held_out"]) == 2
