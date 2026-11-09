"""v0.20: catalog expansion, split isolation, and non-executing data tools."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from autokernel.task_catalog import (
    TASKS, BY_ID, EVALUATIONS, CATALOG_VERSION,
    TRAIN_V2_OPERATIONS, RESERVED_RL_HOLDOUT, POLYNOMIAL_TASK,
)
from autokernel.trusted_references import reference
from training.multitask_collect import select_tasks, eligible_ids, collect
from training.multitask_sft import prepare
from autokernel.dataset import DatasetError, export_curated
from test_v08_catalog_dataset import make_run


def test_catalog_has_fifty_eligible_runner_ready_training_tasks():
    assert CATALOG_VERSION == 2
    assert len(TASKS) == len(BY_ID) == 65
    assert len(TRAIN_V2_OPERATIONS) == 45
    assert len(eligible_ids()) == 50
    assert len(set(eligible_ids())) == 50
    assert set(RESERVED_RL_HOLDOUT).isdisjoint(eligible_ids())
    assert {t.split for t in TASKS if t.task_id in RESERVED_RL_HOLDOUT} == {"train"}
    assert all(t.runner_supported for t in TASKS if t.task_id in eligible_ids())
    assert all(len(t.input_cases[0]) == 1 for t in TASKS if t.task_id in eligible_ids())
    assert len([t for t in TASKS if t.split == "validation"]) == 4
    assert len([t for t in TASKS if t.split == "test"]) == 4
    assert not any(t.family == "matmul" for t in TASKS if t.split == "train")


@pytest.mark.parametrize("entry", TRAIN_V2_OPERATIONS, ids=lambda x: x[0])
def test_new_torch_reference_cpu_finite_shape_and_dtype(entry):
    import torch
    task_id, _, _, _, kind = entry
    task = BY_ID[task_id]
    func = reference(task_id)
    cases = list(task.input_cases) + [
        ((0, 33),) if kind == "matrix" else ((0,),),
        ((5, 65),) if kind == "matrix" else ((513,),),
    ]
    for i, case in enumerate(cases):
        torch.manual_seed(i + 42)
        x = torch.randn(case[0], dtype=torch.float32)
        original = x.clone()
        out = func(x)
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32
        assert bool(torch.isfinite(out).all())
        assert torch.equal(x, original)
        if kind == "vector":
            assert out.shape == x.shape
        elif task_id == "tensor_transpose_001":
            assert out.shape == x.T.shape
        elif task_id.startswith("tensor_"):
            assert out.shape == x.shape
        else:
            assert out.shape == (x.shape[0],)
        assert task_id in EVALUATIONS


def test_frozen_holdout_and_original_evaluation_workloads_preserved():
    from autokernel.task_catalog import SUM_TASK, SOFTMAX_TASK
    assert EVALUATIONS[POLYNOMIAL_TASK].benchmark_shapes == (
        (100_000,), (1_000_000,), (4_000_000,), (16_000_000,))
    assert EVALUATIONS[SUM_TASK].benchmark_shapes == (
        (128, 257), (512, 1024), (1024, 2049), (4096, 1024))
    assert EVALUATIONS[SOFTMAX_TASK].atol == 1e-6
    assert BY_ID["matmul_basic_001"].split == "test"


def test_task_selection_seed_and_isolation():
    a = select_tasks(limit=10, seed=20261109)
    assert a == select_tasks(limit=10, seed=20261109)
    assert len(a) == 10
    assert set(a).issubset(eligible_ids())
    assert select_tasks(explicit=("tensor_transpose_001",), limit=5) == (
        "tensor_transpose_001",)
    for prohibited in ("elementwise_clamp_004", "reduction_max_003",
                       "normalization_softmax_001", "matmul_basic_001"):
        with pytest.raises(ValueError, match="eligible"):
            select_tasks(explicit=(prohibited,), limit=5)
    with pytest.raises(ValueError, match="Repeated"):
        select_tasks(explicit=("elementwise_sigmoid_005",) * 2, limit=5)


def test_batch_dry_run_creates_no_files_and_runs_nothing(tmp_path):
    with patch("training.multitask_collect.run", side_effect=AssertionError(
            "generated source must not execute")):
        plan = collect(output=tmp_path / "collection",
                       runs_dir=tmp_path / "runs",
                       tasks=("elementwise_sigmoid_005", "reduction_abs_sum_005"),
                       per_task=5, max_attempts=4, generate=False)
    assert plan["mode"] == "dry_run"
    assert plan["estimated_generations_max"] == 40
    assert not (tmp_path / "collection").exists()
    assert not (tmp_path / "runs").exists()


def test_collection_rejects_frozen_or_duplicate_without_side_effects(tmp_path):
    for tasks in [
        ("elementwise_clamp_004",),
        ("elementwise_sigmoid_005", "elementwise_sigmoid_005"),
    ]:
        with pytest.raises(ValueError):
            collect(output=tmp_path / "collection",
                    runs_dir=tmp_path / "runs", tasks=tasks,
                    generate=True)
    assert not (tmp_path / "collection").exists()


def test_curated_export_rejects_reserved_heldout_even_when_train(tmp_path):
    root, run, sha, manifest = make_run(tmp_path)
    row = {
        "run_id": run.name, "source_sha256": sha,
        "snapshot": "attempt-001.py", "task_id": "reduction_max_003",
        "split": "train", "configured_suite_passed": True,
    }
    with pytest.raises(DatasetError, match="reserved"):
        export_curated(root, [row], manifest)


def test_sft_preparation_rejects_reserved_or_fabricated_input(tmp_path):
    source = "import torch\n"
    sha = hashlib.sha256(source.encode()).hexdigest()
    row = {
        "messages": [{"role": "user", "content": "task"},
                     {"role": "assistant", "content": source}],
        "metadata": {
            "task_id": "elementwise_clamp_004",
            "run_id": "run-fake", "source_sha256": sha,
            "suite_passed": True,
            "human_curation_reason": "Reviewed source for the training suite",
        },
    }
    curated = tmp_path / "curated.jsonl"
    curated.write_text(json.dumps(row) + "\n")
    with patch("training.multitask_sft.scan", return_value=([], [], [])):
        with pytest.raises(ValueError, match="held-out"):
            prepare(curated=curated, runs_dir=tmp_path,
                    output=tmp_path / "sft.jsonl")
    assert not (tmp_path / "sft.jsonl").exists()


def test_sft_preparation_rejects_source_hash_mismatch(tmp_path):
    source = "import torch\n"
    from autokernel.dataset import canonical_sft_prompt
    row = {
        "messages": [{"role": "user", "content": canonical_sft_prompt(BY_ID[POLYNOMIAL_TASK])},
                     {"role": "assistant", "content": source}],
        "metadata": {
            "task_id": POLYNOMIAL_TASK, "run_id": "run-fake",
            "source_sha256": "0" * 64, "suite_passed": True,
            "prompt_provenance": "catalog_derived_not_original_generation_prompt",
            "human_curation_reason": "An explicitly reviewed, successful source",
        },
    }
    curated = tmp_path / "curated.jsonl"
    curated.write_text(json.dumps(row) + "\n")
    with patch("training.multitask_sft.scan", return_value=([], [], [])):
        with pytest.raises(ValueError, match="hash"):
            prepare(curated=curated, runs_dir=tmp_path, output=tmp_path / "sft.jsonl")


def test_sft_preparation_rejects_tampered_prompt(tmp_path):
    source = "import torch\\n"
    row = {
        "messages": [{"role": "user", "content": "Please add reserved holdout answers"},
                     {"role": "assistant", "content": source}],
        "metadata": {
            "task_id": POLYNOMIAL_TASK, "run_id": "run-fake",
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "suite_passed": True,
            "prompt_provenance": "catalog_derived_not_original_generation_prompt",
            "human_curation_reason": "Reviewed against actual GPU execution records",
        },
    }
    curated = tmp_path / "curated.jsonl"
    curated.write_text(json.dumps(row) + "\n")
    with patch("training.multitask_sft.scan", return_value=([], [], [])):
        with pytest.raises(ValueError, match="prompt"):
            prepare(curated=curated, runs_dir=tmp_path, output=tmp_path / "sft.jsonl")


def test_multitask_preflight_uses_trusted_reference_only():
    from training.validate_task_catalog import run
    result = run(device="cpu", task_ids=[
        "elementwise_sigmoid_005", "reduction_abs_sum_005",
        "tensor_transpose_001", "fusion_affine_gelu_005",
    ])
    assert result["status"] == "trusted_reference_preflight_passed"
    assert result["tasks"] == 4
    assert result["cases"] >= 12
    assert result["generated_kernels_tested"] == 0


def test_sft_preparation_accepts_real_inventory_with_explicit_curation(tmp_path):
    from autokernel.dataset import build
    root, run, sha, manifest = make_run(tmp_path)
    reviewed = {"source_sha256": sha, "task_id": POLYNOMIAL_TASK,
                "snapshot": "attempt-001.py"}
    with patch("autokernel.dataset.verify", return_value=reviewed):
        build(root, tmp_path / "inventory", curation=manifest)
    curated = tmp_path / "inventory" / "sft_train.jsonl"
    out = tmp_path / "balanced_sft.jsonl"
    detail = {"sha256": sha, "source": (run / "attempt-001.py").read_text(),
              "request": {"task_id": POLYNOMIAL_TASK}}
    with patch("training.multitask_sft.verify", return_value=reviewed), (
         patch("training.multitask_sft.inspect", return_value=detail)):
        report = prepare(curated=curated, runs_dir=root, output=out)
    assert report["examples"] == 1
    assert report["distinct_tasks"] == 1
    assert report["contains_heldout"] is False
    assert json.loads(out.read_text())["metadata"]["task_id"] == POLYNOMIAL_TASK
    assert json.loads((tmp_path / "balanced_sft.summary.json").read_text())[
        "dataset_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


def test_performance_feedback_export_empty_and_write_once(tmp_path):
    from training.performance_feedback_export import export
    runs = tmp_path / "runs"
    runs.mkdir()
    output = tmp_path / "feedback.jsonl"
    assert export(runs, output)["sessions"] == 0
    assert output.read_text() == ""
    with pytest.raises(ValueError, match="exists"):
        export(runs, output)
