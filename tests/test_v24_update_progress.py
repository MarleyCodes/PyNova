"""Offline v0.24 RL update progress display tests; no GPU/model imports."""
from io import StringIO

import pytest

from training.update_progress import GradientProgress, format_duration


def test_format_duration_hours_minutes_seconds():
    assert format_duration(0) == "00:00:00"
    assert format_duration(61.99) == "00:01:01"
    assert format_duration(3661.9) == "01:01:01"
    assert format_duration(-5) == "00:00:00"


def test_progress_counts_all_trajectories_and_calculates_eta():
    output = StringIO()
    ticks = iter([100., 110., 120., 140.])
    progress = GradientProgress(3, stream=output, clock=lambda: next(ticks),
                                bar_width=6)
    progress.advance(task_id="elementwise_sin_023")
    progress.advance(task_id="reduction_min_009")
    progress.advance(task_id="tensor_roll_columns_004")
    progress.phase("optimizer step completed")

    lines = output.getvalue().splitlines()
    assert "0/3" in lines[0]
    assert "[##----] 1/3 (33.3%)" in lines[1]
    assert "elapsed=00:00:10" in lines[1]
    assert "ETA=00:00:20" in lines[1]
    assert "[####--] 2/3 (66.7%)" in lines[2]
    assert "ETA=00:00:10" in lines[2]
    assert "[######] 3/3 (100.0%)" in lines[3]
    assert "ETA=00:00:00" in lines[3]
    assert "tensor_roll_columns_004" in lines[3]
    assert "optimizer step completed" in lines[4]


def test_progress_refuses_exceeding_declared_total():
    progress = GradientProgress(1, stream=StringIO(), clock=lambda: 0.)
    progress.advance(task_id="reduction_min_009")
    with pytest.raises(ValueError, match="beyond"):
        progress.advance(task_id="reduction_min_009")


@pytest.mark.parametrize("count", [0, -1, 1.2, True])
def test_progress_rejects_invalid_counts(count):
    with pytest.raises(ValueError):
        GradientProgress(count, stream=StringIO())


def test_tty_refreshes_in_place_but_finishes_with_newline():
    class TtyOutput(StringIO):
        def isatty(self):
            return True

    output = TtyOutput()
    ticks = iter([1., 2., 3.])
    progress = GradientProgress(2, stream=output, clock=lambda: next(ticks))
    progress.advance(task_id="a")
    progress.advance(task_id="b")
    assert "\r" in output.getvalue()
    assert output.getvalue().endswith("\n")


def test_source_uses_one_advance_per_successful_backward():
    from pathlib import Path

    source = Path(__file__).resolve().parents[1].joinpath(
        "training/multitask_rl_static.py").read_text()
    assert source.count('progress.advance(task_id=sample["task_id"])') == 1
    assert source.index('loss.backward()') < source.index(
        'progress.advance(task_id=sample["task_id"])')
    assert source.index('progress.advance(task_id=sample["task_id"])') < source.index(
        'optimizer.step()')
