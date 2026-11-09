"""v0.30 exploratory paired-ratio diagnostics; CPU data only, no Docker."""
from unittest.mock import patch

import pytest

from autokernel.paired_diagnostics import (
    diagnose_shape, diagnose_session, report, _ratio_rounds,
    SELF_CONTROL_MAX_RATIO_ERROR,
)
from autokernel.paired_stats import InvalidMeasurements, ROUNDS


def _rounds(parent, child):
    assert len(parent) == len(child) == ROUNDS
    rows = []
    for i, (p, c) in enumerate(zip(parent, child)):
        order = (["parent", "child", "child", "parent"] if i % 2 == 0
                 else ["child", "parent", "parent", "child"])
        rows.append({"order": order,
                     "timings_us": [p if label == "parent" else c
                                    for label in order]})
    return rows


# Direct, exact round medians from the first same-source v0.29 control.
# Its old 16M absolute-range gate PASSED despite late parent/child
# discrepancies of more than 5%. This is a fixed regression fixture,
# not data for fitting or retrospectively changing the scoring policy.
P16 = [169.619, 166.946, 166.849, 168.876, 168.598,
       166.918, 158.412, 146.629, 157.363]
C16 = [166.288, 166.617, 167.102, 172.452, 167.019,
       167.466, 166.538, 168.381, 169.467]
P1M = [5.271, 7.500, 7.338, 2.853, 3.216, 3.302, 3.393, 3.366, 3.460]
C1M = [3.507, 7.652, 7.177, 3.995, 3.230, 3.266, 3.278, 3.160, 3.596]


def test_same_source_16m_legacy_gate_pass_does_not_hide_relative_instability():
    bench = {
        "input_shape": [16_000_000], "input_size": 16_000_000,
        "paired_rounds": _rounds(P16, C16),
    }
    output = diagnose_shape(bench, identical_source=True)
    assert output["legacy_absolute_noise_gate_passed"] is True
    assert output["legacy_pass_but_relative_self_control_failed"] is True
    assert output["exploratory_self_comparison_warning"] is True
    assert 8 in output["self_comparison_rounds_outside_5pct"]
    assert output["paired_ratio_min"] == pytest.approx(0.870817, abs=0.002)
    assert output["paired_ratio_max"] > 1.01
    assert output["exploratory_relative_spread_warning"] is True


def test_same_source_1m_extreme_paired_ratio_divergence_is_reported():
    bench = {"input_shape": [1_000_000], "input_size": 1_000_000,
             "paired_rounds": _rounds(P1M, C1M)}
    output = diagnose_shape(bench, identical_source=True)
    assert output["paired_ratio_min"] < 0.72
    assert output["paired_ratio_max"] > 1.50
    assert output["self_comparison_max_ratio_error_pct"] > 49
    assert output["exploratory_relative_spread_warning"] is True
    assert len(output["self_comparison_rounds_outside_5pct"]) >= 3


def test_identical_stable_control_is_not_flagged():
    base = [10.0 * (1 + 0.001 * i) for i in range(ROUNDS)]
    result = diagnose_shape(
        {"input_shape": [1024], "input_size": 1024,
         "paired_rounds": _rounds(base, base)},
        identical_source=True,
    )
    assert result["legacy_absolute_noise_gate_passed"] is True
    assert result["exploratory_relative_spread_warning"] is False
    assert result["exploratory_self_comparison_warning"] is False
    assert result["self_comparison_rounds_outside_5pct"] == []
    assert result["paired_median_speedup"] == 1.0


def test_unrelated_candidates_do_not_get_null_comparison_flags():
    a = [10.0] * ROUNDS
    b = [8.0] * ROUNDS
    result = diagnose_shape(
        {"input_shape": [1024], "input_size": 1024,
         "paired_rounds": _rounds(a, b)},
        identical_source=False,
    )
    assert result["paired_median_speedup"] == pytest.approx(1.25)
    assert result["exploratory_relative_spread_warning"] is False
    assert result["exploratory_self_comparison_warning"] is None
    assert "self_comparison_rounds_outside_5pct" not in result


def test_round_validator_reuses_counterbalance_and_positive_checks():
    rounds = _rounds([10] * ROUNDS, [10] * ROUNDS)
    rounds[0]["order"] = ["parent", "parent", "child", "child"]
    with pytest.raises(InvalidMeasurements):
        _ratio_rounds(rounds)
    rounds = _rounds([10] * ROUNDS, [10] * ROUNDS)
    rounds[0]["timings_us"][0] = float("nan")
    with pytest.raises(InvalidMeasurements):
        _ratio_rounds(rounds)


def test_empty_or_bad_rounds_rejected():
    with pytest.raises(InvalidMeasurements):
        _ratio_rounds([])
    with pytest.raises(InvalidMeasurements):
        _ratio_rounds([{"order": [], "timings_us": []}] * ROUNDS)


def test_report_is_read_only_and_does_not_change_preregistered_v29_labels():
    baseline = {"run_dir": type("MockPath", (), {"name": "run-baseline"})(),
                "sha256": "a" * 64}
    manifest = {"version": "trusted_template_paired_study_v1",
                "task_id": "elementwise_abs_015", "baseline_run_id": "run-baseline"}
    with (patch("autokernel.paired_diagnostics._checked_manifest",
                return_value=(manifest, baseline, [])),
          patch("autokernel.paired_diagnostics._sessions", return_value=[])):
        out = report("unused")
    assert out["existing_control_sessions"] == 0
    assert out["rules_updated_for_existing_study"] is False
    assert out["optimization_verified"] is False
    assert out["training_eligible"] is False
    assert out["new_gpu_execution"] is False
    assert out["exploratory_thresholds"]["identical_source_max_absolute_ratio_error"] == SELF_CONTROL_MAX_RATIO_ERROR
