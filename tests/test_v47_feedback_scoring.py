"""Scorer tests are CPU-only; none authenticates GPU receipts or executes code."""
import math
import pytest

from training.v47_feedback_scoring import FeedbackError, score_workload_feedback


WORKLOAD = [
    dict(n=257, stride=1, dtype="float32", weight=1),
    dict(n=1048576, stride=1, dtype="float32", weight=1),
]


def row(n, run, candidate, reference, *, correct=True, stride=1, dtype="float32"):
    return dict(n=n, stride=stride, dtype=dtype, run_id=run,
                candidate_us=candidate, torch_compile_us=reference,
                correct=correct)


def test_empty_observations_abstain_without_training_eligibility():
    x = score_workload_feedback([], WORKLOAD)
    assert x["status"] == "insufficient_independent_coverage"
    assert x["execution_rl_reward"] is None
    assert x["training_eligible"] is False


def test_score_is_explicitly_size_conditioned_not_frequency_weighted():
    rows = [
        row(257, "a", 2, 1), row(257, "b", 2, 1),
        row(1048576, "a", 1, 2), row(1048576, "b", 1, 2)
    ]
    baseline = score_workload_feedback(rows, WORKLOAD)
    assert baseline["status"] == "diagnostic_only"
    assert baseline["training_eligible"] is False
    assert baseline["execution_rl_reward"] is None
    assert math.isclose(baseline["workload_log_speedup"], 0.0, abs_tol=1e-12)
    assert math.isclose(baseline["workload_geometric_speedup"], 1.0)
    # 1000 correlated repeats on one run MUST NOT overwhelm the other profile.
    spam = [row(257, "a", 2, 1) for _ in range(1000)]
    repeated = score_workload_feedback(rows + spam, WORKLOAD)
    assert math.isclose(repeated["workload_log_speedup"], 0.0, abs_tol=1e-12)
    assert repeated["profile_scores"][0]["independent_runs"] == 2


def test_performance_never_excuses_correctness_failure():
    rows = [
        row(257, "a", 0.001, 1000), row(257, "b", 0.001, 1000),
        row(1048576, "a", 0.001, 1000), row(1048576, "b", 0.001, 1000),
        # An exploratory BF16 large-value failure outside the benchmark suite
        row(4097, "independent-c", None, None, correct=False,
            stride=3, dtype="bfloat16")
    ]
    result = score_workload_feedback(rows, WORKLOAD)
    assert result["status"] == "correctness_failed"
    assert result["workload_log_speedup"] is None
    assert result["execution_rl_reward"] is None
    assert result["training_eligible"] is False
    assert result["failing_cases"][0]["dtype"] == "bfloat16"


def test_one_run_with_many_samples_does_not_satisfy_replication():
    rows = [row(257, "same", 2, 1) for _ in range(100)]
    rows += [row(1048576, "same", 1, 2) for _ in range(100)]
    outcome = score_workload_feedback(rows, WORKLOAD)
    assert outcome["status"] == "insufficient_independent_coverage"


def test_weights_explicit_and_logspeedup_clipped():
    required = [
        dict(n=257, stride=1, dtype="float32", weight=3),
        dict(n=1048576, stride=1, dtype="float32", weight=1),
    ]
    rows = [row(257, "a", 1, 100), row(257, "b", 1, 100),
            row(1048576, "a", 100, 1), row(1048576, "b", 100, 1)]
    score = score_workload_feedback(rows, required, clip_ratio=4)
    expected = (3 / 4) * math.log(4) - (1 / 4) * math.log(4)
    assert math.isclose(score["workload_log_speedup"], expected)
    assert score["training_eligible"] is False


@pytest.mark.parametrize("workload, message", [
    ([], "At least one"),
    ([dict(n=10, stride=1, dtype="float32", weight=0)], "weights"),
    ([dict(n=-1, stride=1, dtype="float32", weight=1)], "Profile n"),
    ([dict(n=10, stride=1, dtype="float32", weight=1)] * 2, "Duplicate"),
])
def test_invalid_required_workload_rejected(workload, message):
    with pytest.raises(FeedbackError, match=message):
        score_workload_feedback([], workload)


def test_invalid_timing_and_missing_correctness_rejected():
    single = [dict(n=257, stride=1, dtype="float32", weight=1)]
    with pytest.raises(FeedbackError, match="finite positive"):
        score_workload_feedback([row(257, "a", float("nan"), 1)], single)
    bad = row(257, "a", 1, 2)
    del bad["correct"]
    with pytest.raises(FeedbackError, match="strict correctness"):
        score_workload_feedback([bad], single)


def test_extra_unmeasured_failing_shape_blocks_even_if_profile_coverage_complete():
    examples = [row(257, "a", 1, 2), row(257, "b", 1, 2),
                row(1048576, "a", 1, 2), row(1048576, "b", 1, 2)]
    original = score_workload_feedback(examples, WORKLOAD)
    assert original["status"] == "diagnostic_only"
    fail = row(1023, "failed-run", 0, 0, correct=False, dtype="float16", stride=2)
    x = score_workload_feedback(examples + [fail], WORKLOAD)
    assert x["status"] == "correctness_failed"
    assert x["training_eligible"] is False
