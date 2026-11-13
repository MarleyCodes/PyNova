"""CPU-only top-k Softplus evaluator calibration; candidate source is never imported."""
import copy
import hashlib
import json
import math

import pytest

from autokernel.native_contracts import TASKS, compare, contract, digest
from autokernel.native_runner import approve, execute, audit, PREFIX
from training.pynova_verification_queue import select, stage, write_queue

TASK = "drkernel_5520_topk_softplus"
SOURCE = "class ModelNew:\n    def __init__(self, k_value):\n        self.k_value = k_value\n    def forward(self, x):\n        return x\n"
IMAGE = "sha256:" + "a" * 64


def dummy_receipt():
    rows = []
    for c in contract(TASK)["cases"]:
        k = c["k"]
        values = [1.0 - (j % k)*0.01 for j in range(c["output_n"])]
        shape = c["shape"]
        stride = ([c["stride"], shape[0]*c["stride"]]
                  if c["layout"] == "transpose"
                  else [shape[1]*c["stride"], c["stride"]])
        rows.append(dict(shape=c["output_shape"], dtype="torch." + c["dtype"],
                         stride=stride, input_unchanged=True, state_unchanged=True,
                         values=values))
    return dict(status="ok", cases=rows, timings={})


def test_topk_contract_has_real_semantics_and_diverse_cases():
    assert TASK in TASKS
    spec = contract(TASK)
    assert spec["task_group"] == "drkernel:5520"
    assert len(spec["cases"]) == 36
    assert {c["dtype"] for c in spec["cases"]} == {"float32", "float16", "bfloat16"}
    assert {c["k"] for c in spec["cases"]} >= {1, 5, 8, 16}
    assert all(1 <= c["k"] <= c["shape"][1] for c in spec["cases"])
    assert all(c["n"] == c["shape"][0]*c["shape"][1] for c in spec["cases"])
    assert all(c["output_shape"] == [c["shape"][0], c["k"]] for c in spec["cases"])
    assert any(c["shape"][0] == 0 for c in spec["cases"])
    assert any(c["stride"] == 2 for c in spec["cases"])
    assert any(c["layout"] == "transpose" for c in spec["cases"])
    assert any(c["pattern"] == "near_ties" for c in spec["cases"])
    assert spec["benchmark"]["method"] == "cuda_graph"
    assert spec["benchmark"]["calls_per_replay"] == 32
    assert len(spec["benchmark"]["matrix_cases"]) == 4


def test_topk_honest_host_receipts_pass_and_empty_batches():
    spec = contract(TASK)
    good = dummy_receipt()
    assert compare(good, copy.deepcopy(good), spec)
    assert good["cases"][0]["values"] == []
    assert good["cases"][0]["shape"] == [0, 5]


@pytest.mark.parametrize("mutation", [
    "wrong_shape", "wrong_dtype", "wrong_input_stride",
    "input_mutated", "state_mutated", "truncated_values", "extra_values",
    "wrong_topk_values", "wrong_topk_order", "nonfinite_nan", "nonfinite_inf",
    "negative_softplus", "case_deleted", "case_appended",
    "wrong_status", "missing_case", "bool_values", "mismatched_empty"
])
def test_topk_host_rejects_adversarial_receipts(mutation):
    spec = contract(TASK)
    original = dummy_receipt()
    bad = copy.deepcopy(original)
    target = bad["cases"][3]  # (2,32), k=5, float32, noncontiguous
    if mutation == "wrong_shape":
        target["shape"] = [2, 6]
    elif mutation == "wrong_dtype":
        target["dtype"] = "torch.float16"
    elif mutation == "wrong_input_stride":
        target["stride"] = [32, 1]
    elif mutation == "input_mutated":
        target["input_unchanged"] = False
    elif mutation == "state_mutated":
        target["state_unchanged"] = False
    elif mutation == "truncated_values":
        target["values"].pop()
    elif mutation == "extra_values":
        target["values"].append(0.1)
    elif mutation == "wrong_topk_values":
        target["values"][0] = 0.8
    elif mutation == "wrong_topk_order":
        target["values"][1] = 2.0
    elif mutation == "nonfinite_nan":
        target["values"][0] = float("nan")
    elif mutation == "nonfinite_inf":
        target["values"][0] = float("inf")
    elif mutation == "negative_softplus":
        target["values"][0] = -1.0
    elif mutation == "case_deleted":
        bad["cases"].pop()
    elif mutation == "case_appended":
        bad["cases"].append(copy.deepcopy(target))
    elif mutation == "wrong_status":
        bad["status"] = "execution_failed"
    elif mutation == "missing_case":
        bad.pop("cases")
    elif mutation == "bool_values":
        target["values"][0] = True
    elif mutation == "mismatched_empty":
        bad["cases"][0]["values"] = [0.0]
    assert not compare(bad, original, spec), mutation


def test_topk_host_cannot_accept_forged_reference_output_shape():
    spec = contract(TASK)
    claimed = dummy_receipt()
    claimed["cases"][3]["shape"] = [2, 6]
    assert not compare(claimed, claimed, spec)


def test_topk_reference_semantics_cpu_and_k_boundary():
    torch = pytest.importorskip("torch")
    from autokernel._native_worker import reference_class
    reference = reference_class(torch, TASK)
    x = torch.tensor([[3., 1., 2., -1., 0.], [-5., -3., -4., -1., -2.]])
    for k in (1, 3, 5):
        model = reference(k)
        got = model(x)
        expected_values = torch.tensor([[3., 2., 1., 0., -1.],
                                        [-1., -2., -3., -4., -5.]])[:, :k]
        expected = torch.log1p(torch.exp(expected_values))
        torch.testing.assert_close(got, expected)
        assert list(got.shape) == [2, k]
        assert model.k_value == k


def test_topk_reference_avoids_overflow_for_large_positive_inputs_cpu():
    torch = pytest.importorskip("torch")
    from autokernel._native_worker import reference_class
    model = reference_class(torch, TASK)(5)
    x = torch.tensor([[40., 30., 25., 22., 21., -100.]])
    torch.testing.assert_close(model(x), x[:, :5], atol=0, rtol=0)


def test_topk_noncontiguous_input_layouts_cpu():
    torch = pytest.importorskip("torch")
    from autokernel._native_worker import reshape_input
    spec = contract(TASK)
    for case in spec["cases"]:
        shape = case["shape"]
        n = case["n"]
        storage = torch.arange(n * case["stride"], dtype=torch.float32)
        x = storage[::case["stride"]]
        y = reshape_input(x, case)
        assert list(y.shape) == shape
        if n:
            if case["layout"] == "transpose" and shape[0] > 1:
                assert y.stride()[0] == case["stride"]
                assert not y.is_contiguous()
            if case["stride"] == 2:
                assert y.stride()[-1] == 2 or case["layout"] == "transpose"


def test_topk_benchmark_contract_gates_shape_and_selection():
    b = contract(TASK)["benchmark"]
    assert b["sizes"] == [x["n"] for x in b["matrix_cases"]]
    assert len(set(b["sizes"])) == len(b["sizes"])
    assert all(x["n"] == x["shape"][0]*x["shape"][1] for x in b["matrix_cases"])
    assert all(1 <= x["k"] <= x["shape"][1] for x in b["matrix_cases"])
    assert b["rtol"] <= 2e-5 and b["atol"] <= 2e-5


def test_topk_staging_from_real_import_sha_group(tmp_path):
    group = "bc" * 32
    source = ("import torch\nclass Model(torch.nn.Module):\n"
              " def __init__(self, k_value):\n  super().__init__()\n  self.k_value=k_value\n"
              " def forward(self,x):\n  return torch.nn.functional.softplus("
              "torch.topk(x,self.k_value,dim=1).values)\n")
    task = dict(canonical_parent_id="drkernel:5520", task_group_id=group,
                split="train", python_reference_text=source)
    candidate = dict(candidate_id="drkernel:5520:turn2", parent_task_id="drkernel:5520",
                     task_group_id=group, split="train", extracted_code=SOURCE,
                     code_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
                     feedback_after=dict(correctness=True, speedup=9.98),
                     training_eligible=False)
    tasks = tmp_path / "tasks.jsonl"
    cands = tmp_path / "candidates.jsonl"
    tasks.write_text(json.dumps(task) + "\n")
    cands.write_text(json.dumps(candidate) + "\n")
    review, counts = select(tasks, cands, limit=1)
    assert counts["selected"] == 1
    assert review[0]["trusted_contract"] == TASK
    assert review[0]["parent_task_id"] == "drkernel:5520"
    queue = tmp_path / "review.jsonl"
    write_queue(review, queue)
    out = tmp_path / "staging"
    proof = stage(queue, cands, "drkernel:5520:turn2", out)
    assert proof["approved"] is False
    assert proof["task"] == TASK
    assert (out / "candidate.py").read_text() == SOURCE
    assert not (out / "native_approval.json").exists()


@pytest.mark.parametrize("mutation", [
    "wrong_shape", "wrong_dtype", "wrong_input_stride", "input_mutated",
    "state_mutated", "truncated_values", "extra_values", "wrong_topk_values",
    "wrong_topk_order", "negative_softplus", "case_deleted", "case_appended",
    "bool_values", "mismatched_empty", "wrong_status"
])
def test_full_audited_pipeline_rejects_adversarial_candidate_receipts(tmp_path, mutation):
    # Tests actual controller result + immutable raw-log audit, no Docker/GPU.
    (tmp_path / "candidate.py").write_text(SOURCE)
    approve(tmp_path, TASK, IMAGE, digest(SOURCE.encode()), True)

    def fake_runner(cmd, name, timeout):
        value = dummy_receipt()
        if "AK_MODE=candidate" in cmd:
            target = value["cases"][3]
            if mutation == "wrong_shape":
                target["shape"] = [2, 6]
            elif mutation == "wrong_dtype":
                target["dtype"] = "torch.float16"
            elif mutation == "wrong_input_stride":
                target["stride"] = [32, 1]
            elif mutation == "input_mutated":
                target["input_unchanged"] = False
            elif mutation == "state_mutated":
                target["state_unchanged"] = False
            elif mutation == "truncated_values":
                target["values"].pop()
            elif mutation == "extra_values":
                target["values"].append(0.1)
            elif mutation == "wrong_topk_values":
                target["values"][0] = 0.8
            elif mutation == "wrong_topk_order":
                target["values"][1] = 2.0
            elif mutation == "negative_softplus":
                target["values"][0] = -1
            elif mutation == "case_deleted":
                value["cases"].pop()
            elif mutation == "case_appended":
                value["cases"].append(copy.deepcopy(target))
            elif mutation == "bool_values":
                target["values"][0] = True
            elif mutation == "mismatched_empty":
                value["cases"][0]["values"] = [0.0]
            elif mutation == "wrong_status":
                value["status"] = "execution_failed"
        return 0, PREFIX + json.dumps(value) + "\n", False, False

    result = execute(tmp_path, True, benchmark=False, runner=fake_runner)
    assert result["status"] in {"correctness_failed", "candidate_execution_failed"}
    assert result["correctness"] is False
    assert result["performance"] is None
    assert result["training_eligible"] is False
    assert audit(tmp_path, require_success=False) == result
