"""Host-only CUDA-graph benchmark calibration for top-k; never imports candidate code."""
import copy
import json

import pytest

from autokernel.native_contracts import contract, compare, digest
from autokernel.native_runner import PREFIX, approve, audit, execute, performance, harness_hash
from autokernel.native_large_audit import MAX_NATIVE_RESULT_BYTES, audit_large

TASK = "drkernel_5520_topk_softplus"
CODE = ("class ModelNew:\n"
        "    def __init__(self, k_value): self.k_value = k_value\n"
        "    def forward(self, x): return x\n")
IMAGE = "sha256:" + "a" * 64


def worker_receipt(mode="candidate", bench=True):
    spec = contract(TASK)
    cases = []
    for case in spec["cases"]:
        k = case["k"]
        values = [3.0 - (j % k) / 100 for j in range(case["output_n"])]
        shape = case["shape"]
        stride = ([case["stride"], shape[0]*case["stride"]]
                  if case["layout"] == "transpose"
                  else [shape[1]*case["stride"], case["stride"]])
        cases.append(dict(shape=case["output_shape"], dtype="torch." + case["dtype"],
                          stride=stride, input_unchanged=True, state_unchanged=True,
                          values=values))
    row = dict(status="ok", cases=cases, timings={})
    if bench:
        row["benchmark_checks"] = []
        for case in spec["benchmark"]["matrix_cases"]:
            n, shape, k = case["n"], case["shape"], case["k"]
            out_n = shape[0] * k
            values = [3.0 - (j % k)/100 for j in range(out_n)]
            row["benchmark_checks"].append(dict(n=n, input_shape=shape,
                shape=[shape[0], k], k=k, dtype="torch.float32", values=values,
                input_unchanged=True, state_unchanged=True))
            def timing(value):
                return dict(method="cuda_graph", calls_per_replay=32,
                            samples_ms=[value]*20, median_ms=value)
            row["timings"][str(n)] = (
                {"candidate": timing(0.0025)}
                if mode == "candidate" else
                {"library": timing(0.006), "torch_compile": timing(0.003)})
    return row


def test_benchmark_comparison_honors_full_output():
    spec = contract(TASK)
    ref = worker_receipt("reference")
    candidate = worker_receipt("candidate")
    assert compare(candidate, ref, spec)
    changed = copy.deepcopy(candidate)
    changed["benchmark_checks"][-1]["values"][-1] += 0.03
    assert not compare(changed, ref, spec)


@pytest.mark.parametrize("mutate", [
    "input_shape", "output_shape", "k", "dtype", "missing", "short",
    "nonfinite", "non_numeric", "bool", "wrong_value", "unsorted",
    "negative", "input_mutated", "state_mutated", "size", "reorder"
])
def test_benchmark_rejects_tampered_receipts(mutate):
    spec = contract(TASK)
    baseline = worker_receipt("reference")
    bad = copy.deepcopy(worker_receipt("candidate"))
    row = bad["benchmark_checks"][-1]
    if mutate == "input_shape":
        row["input_shape"] = [2048, 2047]
    elif mutate == "output_shape":
        row["shape"] = [2048, 6]
    elif mutate == "k":
        row["k"] = 6
    elif mutate == "dtype":
        row["dtype"] = "torch.float16"
    elif mutate == "missing":
        bad.pop("benchmark_checks")
    elif mutate == "short":
        row["values"].pop()
    elif mutate == "nonfinite":
        row["values"][0] = float("inf")
    elif mutate == "non_numeric":
        row["values"][0] = "3.0"
    elif mutate == "bool":
        row["values"][0] = True
    elif mutate == "wrong_value":
        row["values"][-1] += 0.1
    elif mutate == "unsorted":
        row["values"][1] = 4.0
    elif mutate == "negative":
        row["values"][0] = -1.0
    elif mutate == "input_mutated":
        row["input_unchanged"] = False
    elif mutate == "state_mutated":
        row["state_unchanged"] = False
    elif mutate == "size":
        row["n"] += 1
    elif mutate == "reorder":
        bad["benchmark_checks"].reverse()
    assert not compare(bad, baseline, spec), mutate


def test_performance_preserves_matrix_shapes_and_never_promotes():
    spec = contract(TASK)
    rounds = [dict(candidate=worker_receipt("candidate"),
                   reference=worker_receipt("reference")) for _ in range(3)]
    perf = performance(rounds, spec)
    assert perf["training_eligible"] is False
    assert perf["large_size_10pct_speedup_consistent"] is True
    assert all(abs(row["speedup_vs_compile"] - 1.2) < 1e-9
               for row in perf["by_size"].values())
    assert perf["by_size"]["524288"]["input_shape"] == [512, 1024]
    assert perf["by_size"]["524288"]["k"] == 16
    assert "amortized" in perf["claim"]


@pytest.mark.parametrize("corruption", ["timing_method", "timing_replay_count",
                                        "timing_missing", "timing_nonfinite"])
def test_performance_rejects_timing_corruption(corruption):
    spec = contract(TASK)
    rounds = [dict(candidate=worker_receipt("candidate"),
                   reference=worker_receipt("reference")) for _ in range(3)]
    values = rounds[1]["candidate"]["timings"]["524288"]["candidate"]
    if corruption == "timing_method":
        values["method"] = "events"
    elif corruption == "timing_replay_count":
        values["calls_per_replay"] = 1
    elif corruption == "timing_missing":
        values["samples_ms"] = []
    elif corruption == "timing_nonfinite":
        values["samples_ms"][0] = float("nan")
    with pytest.raises(ValueError, match="(?i)benchmark|timing"):
        performance(rounds, spec)


def test_full_pipeline_recomputes_topk_benchmark_from_raw_logs(tmp_path):
    (tmp_path / "candidate.py").write_text(CODE)
    approve(tmp_path, TASK, IMAGE, digest(CODE.encode()), True)
    def fake_runner(cmd, name, timeout):
        mode = "candidate" if "AK_MODE=candidate" in cmd else "reference"
        bench = "AK_BENCHMARK=1" in cmd
        row = worker_receipt(mode, bench)
        return 0, PREFIX + json.dumps(row) + "\n", False, False
    result = execute(tmp_path, True, benchmark=True, runner=fake_runner)
    assert result["status"] == "correctness_passed"
    assert result["correctness"] is True
    assert result["training_eligible"] is False
    pinned_harness_hash = harness_hash()
    result_file = tmp_path / "native_result.json"
    # Regression: a syntactically valid multi-round evidence file >4 MiB is
    # still audited against immutable raw logs, not rejected before comparison.
    old_limit = 4 * 1024 * 1024
    with result_file.open("a", encoding="utf-8") as fh:
        fh.write(" " * max(0, old_limit + 1024 - result_file.stat().st_size))
    assert result_file.stat().st_size > old_limit
    # The old evaluator must still reject this file under its own 4 MiB cap;
    # the companion must be able to audit without changing harness identity.
    with pytest.raises(ValueError, match="oversized"):
        audit(tmp_path)
    assert audit_large(tmp_path) == result
    assert harness_hash() == pinned_harness_hash
    tampered = json.loads(result_file.read_text())
    tampered["performance"]["by_size"]["524288"]["speedup_vs_compile"] = 999.
    result_file.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="Timing evidence mismatch"):
        audit_large(tmp_path)

    # The larger cap is still a *hard* safety bound, checked before reading.
    with result_file.open("ab") as fh:
        fh.truncate(MAX_NATIVE_RESULT_BYTES + 1)
    with pytest.raises(ValueError, match="oversized"):
        audit_large(tmp_path)
    assert harness_hash() == pinned_harness_hash
