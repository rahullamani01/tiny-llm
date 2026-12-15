"""Tests for the sampler exposure diagnostic."""
import torch

from chat.template import CHAT_SPECIAL_TOKENS
from experiments.chat_overfit import TRAIN
from experiments.normal_sft_overfit import conversations
from experiments.sft_sampler_audit import audit, example_spans
from tokenizer import ByteTokenizer
from training.sft import encode_conversations


def test_audit_stream_matches_normal_sft_encoding():
    ids, labels, spans = example_spans()
    expected_ids, expected_labels = encode_conversations(
        conversations(TRAIN), ByteTokenizer(CHAT_SPECIAL_TOKENS)
    )
    assert torch.equal(ids, expected_ids)
    assert torch.equal(labels, expected_labels)
    assert len(spans) == len(TRAIN)
    assert all(labels[s["first_answer"]] != -100 and labels[s["end"]] != -100 for s in spans)


def test_audit_repeatability_and_counts():
    before = torch.random.get_rng_state().clone()
    result = audit(windows=100, batch_size=4, block_size=64, seed=4)
    assert result == audit(windows=100, batch_size=4, block_size=64, seed=4)
    assert torch.equal(before, torch.random.get_rng_state())
    assert result["fallback_windows"] == 0
    assert result["cross_conversation_windows"] == 100
    for example in result["examples"]:
        assert example["first_answer_with_full_user"] <= example["first_answer_windows"] <= 100
        assert example["end_token_windows"] <= 100


def test_audit_rejects_invalid_sizes():
    for kwargs in ({"windows": 0}, {"batch_size": 0}, {"block_size": 140}):
        try:
            audit(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid arguments accepted: {kwargs}")
