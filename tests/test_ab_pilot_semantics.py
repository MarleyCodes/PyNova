"""Trusted-reference and fixture-only CPU preflight, no generated responses."""
from pathlib import Path
import json
import pytest
import torch

from autokernel.ab_pilot_semantics import (
    load_spec, make_inputs, constructor_arguments, trusted_instance
)

SPEC_PATH = (Path(__file__).resolve().parents[1] /
             "docs/research/ab-pilot-v1/frozen-contracts-v1.json")
SPECS = load_spec(SPEC_PATH)
TASKS = {task["task_id"]: task for task in SPECS["tasks"]}


def test_frozen_contract_identity_and_fixtures():
    assert SPECS["freeze_stage"] == (
        "derived_from_references_before_review_of_any_A_or_B_source")
    assert SPECS["experiment_selection_sha256"] == (
        "7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9")
    assert SPECS["benchmark_enabled"] is False
    assert SPECS["training_eligible"] is False
    assert len(TASKS) == 4
    assert len({case["case_id"] for t in TASKS.values()
                for case in t["cases"]}) == 48
    assert all(len(t["cases"]) == 12 for t in TASKS.values())
    assert all(t["reference_sha256"] for t in TASKS.values())


@pytest.mark.parametrize("task_id",sorted(TASKS))
def test_all_twelve_fixture_shapes_and_data_are_deterministic(task_id):
    for case in TASKS[task_id]["cases"]:
        first = make_inputs(torch, task_id, case)
        second = make_inputs(torch, task_id, case)
        assert len(first) == len(second)
        assert all(torch.equal(x,y) for x,y in zip(first,second))
        assert all(x.dtype == getattr(torch,case["dtype"]) for x in first)
        assert all(torch.isfinite(x).all() for x in first)
        if task_id == "drkernel:5026":
            assert list(first[0].shape) == [case["x_length"]]
            assert list(first[1].shape) == [case["y_length"]]
        else:
            assert list(first[0].shape) == case["shape"]
        assert all(x.stride() == y.stride() for x,y in zip(first,second))
        if case["layout"] == "stride2_last" and first[0].shape[-1] > 1:
            assert first[0].stride()[-1] == 2
        if case["layout"] == "stride2" and first[0].numel() > 1:
            assert first[0].stride()[0] == 2
        if case["layout"] in ("transpose_first_last","transpose_last_two"):
            assert not first[0].is_contiguous()


def test_meshgrid_oracle_matches_upstream_torch_ops():
    for case in TASKS["drkernel:5026"]["cases"]:
        model = trusted_instance(torch,"drkernel:5026",case)
        x,y = make_inputs(torch,"drkernel:5026",case)
        expected = torch.max(*torch.meshgrid(x,y,indexing="ij"))
        result = model(x,y)
        assert result.shape == expected.shape
        assert torch.equal(result,expected)


def test_triu_transpose_oracle_matches_upstream_torch_ops():
    for case in TASKS["drkernel:2605"]["cases"]:
        model = trusted_instance(torch,"drkernel:2605",case)
        (x,) = make_inputs(torch,"drkernel:2605",case)
        expected = torch.transpose(torch.triu(x),0,1)
        result = model(x)
        assert list(result.shape) == [x.shape[1],x.shape[0],x.shape[2]]
        assert torch.equal(result,expected)


def test_stateful_instance_norm_mish_preserves_train_and_eval_semantics():
    for case in TASKS["drkernel:1202"]["cases"]:
        if case["dtype"] != "float32":
            continue
        model = trusted_instance(torch,"drkernel:1202",case)
        (x,) = make_inputs(torch,"drkernel:1202",case)
        duplicate = torch.nn.Sequential(
            torch.nn.InstanceNorm3d(
                case["shape"][1],eps=case["eps"],momentum=case["momentum"],
                affine=case["affine"],track_running_stats=case["track_running_stats"]),
            torch.nn.Mish())
        # Match reference initialization; both models now use the same
        # state on the same deterministic input and configured mode.
        duplicate[0].load_state_dict(model.instance_norm.state_dict())
        duplicate.train(case["mode"]=="train")
        result = model(x)
        expected = duplicate(x)
        torch.testing.assert_close(result,expected,atol=1e-6,rtol=1e-6)
        for name, state in model.instance_norm.state_dict().items():
            torch.testing.assert_close(state,duplicate[0].state_dict()[name],
                                       atol=1e-6,rtol=1e-6)


def test_linear_remainder_relu_has_divisor_sign_and_state():
    for case in TASKS["drkernel:7202"]["cases"]:
        if case["dtype"] != "float32":
            continue
        model = trusted_instance(torch,"drkernel:7202",case)
        (x,) = make_inputs(torch,"drkernel:7202",case)
        manual = torch.nn.functional.linear(x,model.linear.weight,model.linear.bias)
        expected = (torch.relu(torch.remainder(manual,case["divisor"]))
                    + model.bias)
        actual = model(x)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        assert list(actual.shape) == list(x.shape[:-1])+[case["out_features"]]
    x = torch.tensor([-3.0, -2.0, -1.0, 1.0])
    assert torch.equal(torch.remainder(x,2),torch.tensor([1.,0.,1.,1.]))


def test_frozen_spec_fail_closed_for_missing_and_modified_task(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError):
        load_spec(missing)
    altered = json.loads(SPEC_PATH.read_text())
    altered["tasks"].pop()
    target = tmp_path / "altered.json"
    target.write_text(json.dumps(altered))
    with pytest.raises(ValueError):
        load_spec(target)
