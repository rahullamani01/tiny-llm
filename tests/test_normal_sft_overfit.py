"""Coverage and end-to-end checks for the real SFT diagnostic."""
import tempfile
from pathlib import Path

from experiments.chat_overfit import TRAIN
from experiments.normal_sft_overfit import first_token_window_coverage, run


def test_window_coverage_counts_candidates():
    counts = first_token_window_coverage(TRAIN)
    assert len(counts) == 4
    assert counts[0]["windows_with_full_user"] == 18
    assert counts[-1]["candidate_windows"] == 7
    assert all(0 <= c["windows_with_full_user"] <= c["candidate_windows"] for c in counts)


def test_normal_sft_diagnostic_runs_and_protects_existing_directory():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run"
        result = run(path, device="cpu", steps=1, seed=0, eval_interval=1)
        assert result["checkpoint_step"] == 1
        assert result["held_out_prompts_match_previous"]
        assert len(result["train_replies"]) == 4
        assert len(result["held_out_replies"]) == 2
        assert (path / "training.log").exists()
        try:
            run(path, device="cpu", steps=1)
        except FileExistsError:
            pass
        else:
            raise AssertionError("existing run directory was overwritten")
