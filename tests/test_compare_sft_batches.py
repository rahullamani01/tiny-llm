"""Checks for the experimental batching comparison."""
import math

from experiments.compare_sft_batches import train_one


def test_batch_comparison_starts_from_same_model():
    window = train_one("window", seed=9, steps=1, batch_size=4, device="cpu")
    conversation = train_one("conversation", seed=9, steps=1, batch_size=4, device="cpu")
    assert window["initial"] == conversation["initial"]
    assert math.isfinite(window["final"]["loss"])
    assert math.isfinite(conversation["final"]["loss"])
    assert window["input_slots_including_padding"] == 4 * 64
    assert conversation["input_slots_including_padding"] == 4 * 37
    assert sum(e["first_answer"] for e in conversation["exposure"]) == 4
    assert sum(e["end_token"] for e in conversation["exposure"]) == 4
    assert all(e["first_answer"] == e["full_user"] == e["end_token"]
               for e in conversation["exposure"])


def test_batch_comparison_rejects_invalid_arguments():
    for method, steps, size in (("bad", 1, 4), ("window", 0, 4), ("conversation", 1, 0)):
        try:
            train_one(method, seed=0, steps=steps, batch_size=size, device="cpu")
        except ValueError:
            pass
        else:
            raise AssertionError("invalid arguments accepted")
