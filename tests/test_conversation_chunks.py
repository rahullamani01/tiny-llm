"""Coverage and boundary tests for experimental SFT chunking."""
from experiments.conversation_chunks import conversation_chunks, summarize
from chat.template import CHAT_SPECIAL_TOKENS, build_sft_example
from tokenizer import ByteTokenizer


def test_chunks_score_each_supervised_token_exactly_once():
    for length in range(2, 26):
        for block in (1, 2, 4, 8):
            for stride in range(1, block + 1):
                ids = list(range(length))
                labels = [-100] + [i if i % 3 else -100 for i in range(1, length)]
                chunks = list(conversation_chunks(ids, labels, block, stride))
                seen = []
                for c in chunks:
                    assert 0 < len(c.inputs) <= block
                    assert len(c.inputs) == len(c.targets)
                    assert c.inputs == ids[c.input_start:c.input_start + len(c.inputs)]
                    for offset, target in enumerate(c.targets):
                        pos = c.input_start + offset + 1
                        if target != -100:
                            assert c.target_start <= pos < c.target_end
                            assert target == labels[pos]
                            seen.append(pos)
                assert sorted(seen) == [i for i in range(1, length) if labels[i] != -100]


def test_chunks_preserve_context_and_do_not_cross_conversations():
    ids = list(range(20))
    labels = [-100] + list(range(1, 20))
    chunks = list(conversation_chunks(ids, labels, block_size=8, stride=4))
    assert chunks[1].input_start == 0
    assert chunks[1].targets[:4] == [-100] * 4
    assert chunks[-1].input_start > 0
    convs = [
        {"messages": [{"role": "user", "content": "hello"},
                      {"role": "assistant", "content": "é" * 30}]},
        {"messages": [{"role": "user", "content": "different"},
                      {"role": "assistant", "content": "ok"}]},
    ]
    stats = summarize(convs, block_size=8, stride=4)
    assert stats["conversations"] == 2
    assert stats["supervised_targets"] == len(("é" * 30).encode()) + 1 + 2 + 1
    assert stats["conversations_with_truncated_context"] == 2


def test_chunks_reject_invalid_configuration():
    for ids, labels, block, stride in (
        ([0, 1], [-100], 4, 2),
        ([0, 1], [-100, 1], 0, 1),
        ([0, 1], [-100, 1], 4, 5),
        ([0, 1], [0, 1], 4, 2),
    ):
        try:
            list(conversation_chunks(ids, labels, block, stride))
        except ValueError:
            pass
        else:
            raise AssertionError("invalid configuration accepted")


def test_chunks_cover_multiturn_assistant_end_tokens():
    tok = ByteTokenizer(CHAT_SPECIAL_TOKENS)
    ids, labels = build_sft_example([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "😀"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "content": "ok"},
    ], tok, system="Be brief.")
    targets = [target for chunk in conversation_chunks(ids, labels, 9, 4)
               for target in chunk.targets if target != -100]
    expected = tok.encode("😀") + [tok.special_id("<|end|>")] + tok.encode("ok") + [tok.special_id("<|end|>")]
    assert targets == expected
