"""v0.7 tests: all GPU/runner calls mocked; never executes generated code."""

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from autokernel.__main__ import run
from autokernel.approval import ApprovalError, approve, revoke
from autokernel.container_runner import RunnerError
from autokernel.paired_runner import (
    _paired_command, _parse_paired_result, execute_pair, BENCH_SIZES,
)
from autokernel.paired_stats import InvalidMeasurements, ROUNDS, summarise_rounds

SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(x + i, mask=i < n, other=0.)
    tl.store(y + i, z * z + 2 * z + 1, mask=i < n)

def candidate(x):
    out = torch.empty_like(x)
    if x.numel():
        kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), 1024)
    return out
"""
SOURCE_CHILD = SOURCE + "\n# comment change only\n"
IMAGE_ID = "sha256:" + "e" * 64


def make_rounds(parent=10.0, child=8.0, noise=False):
    rows = []
    for i in range(ROUNDS):
        order = (["parent", "child", "child", "parent"] if i % 2 == 0
                 else ["child", "parent", "parent", "child"])
        p = parent * (1 + i * .001)
        c = child * (1 + i * .001)
        if noise:
            p *= (2 if i % 3 == 0 else 1)
        rows.append({"order": order, "timings_us": [p if k == "parent" else c for k in order]})
    return rows


def mock_result(parent_hash, child_hash, status="evaluated", noisy=False):
    obj = {
        "schema_version": 1,
        "task_id": "elementwise_polynomial_001",
        "parent_sha256": parent_hash,
        "child_sha256": child_hash,
        "status": status,
        "correctness": {"passed": True, "tests_passed": {"parent": 10, "child": 10}},
        "benchmarks": [
            {"input_size": n, "paired_rounds": make_rounds(noise=noisy)} for n in BENCH_SIZES
        ],
        "gpu": "Mock RTX", "pytorch": "mock", "triton": "mock",
    }
    if status == "correctness_failed":
        obj["correctness"] = {"passed": False, "tests_passed": {"parent": 10, "child": 3},
                              "failed_candidate": "child", "failed_case": "random_17", "error": "incorrect"}
        obj["benchmarks"] = []
    return obj


class StatisticsTests(unittest.TestCase):
    def test_real_gain_provisional_never_verified(self):
        stats = summarise_rounds(make_rounds(parent=10, child=8))
        self.assertEqual(stats["outcome"], "provisionally_faster")
        self.assertAlmostEqual(stats["paired_speedup_parent_over_child"], 1.25)
        self.assertTrue(stats["independent_replication_required"])

    def test_identical_kernels_inconclusive(self):
        stats = summarise_rounds(make_rounds(parent=10, child=10))
        self.assertEqual(stats["outcome"], "inconclusive")
        self.assertAlmostEqual(stats["paired_speedup_parent_over_child"], 1.0)

    def test_noisy_timings_do_not_claim_improvement(self):
        stats = summarise_rounds(make_rounds(parent=10, child=8, noise=True))
        self.assertEqual(stats["outcome"], "noisy_inconclusive")
        self.assertFalse(stats["noise_gate_passed"])

    def test_regression_is_detected(self):
        stats = summarise_rounds(make_rounds(parent=8, child=10))
        self.assertEqual(stats["outcome"], "provisionally_slower")

    def test_rejects_bad_sequence(self):
        rows = make_rounds()
        rows[0]["order"] = ["parent", "parent", "child", "child"]
        with self.assertRaises(InvalidMeasurements):
            summarise_rounds(rows)

    def test_rejects_nonfinite_and_bool_samples(self):
        for item in (float("nan"), 0, -1, True, float("inf")):
            with self.subTest(item=item):
                rows = make_rounds()
                rows[0]["timings_us"][0] = item
                with self.assertRaises(InvalidMeasurements):
                    summarise_rounds(rows)


class PairRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        runs = self.base / "runs"
        def create(source):
            before = set(runs.iterdir()) if runs.exists() else set()
            args = SimpleNamespace(runs_dir=runs, model="test", timeout=1,
                                   seed=None, max_attempts=1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run(args, Mock(return_value=source)), 0)
            fresh = set(runs.iterdir()) - before
            self.assertEqual(len(fresh), 1)
            return fresh.pop(), hashlib.sha256(source.encode()).hexdigest()
        self.parent, self.ph = create(SOURCE)
        self.child, self.ch = create(SOURCE_CHILD)

    def approve_all(self):
        approve(self.parent, expected_sha256=self.ph, reviewed=True)
        approve(self.child, expected_sha256=self.ch, reviewed=True)

    def execute(self, runner=None, **kw):
        if runner is None:
            data = mock_result(self.ph, self.ch)
            runner = Mock(return_value=(0, "AUTOKERNEL_PAIR_JSON=" + json.dumps(data), False, False))
        return execute_pair(
            self.parent, self.child, parent_sha256=self.ph, child_sha256=self.ch,
            acknowledged=True, timeout=30, image_lookup=lambda: IMAGE_ID,
            runner=runner, **kw)

    def test_both_need_review(self):
        approve(self.parent, expected_sha256=self.ph, reviewed=True)
        runner = Mock()
        with self.assertRaises(ApprovalError):
            self.execute(runner=runner)
        runner.assert_not_called()

    def test_new_acknowledgement_required(self):
        self.approve_all()
        with self.assertRaisesRegex(RunnerError, "acknowledge"):
            execute_pair(self.parent, self.child, parent_sha256=self.ph,
                         child_sha256=self.ch, acknowledged=False,
                         image_lookup=lambda: IMAGE_ID, runner=Mock())

    def test_revoked_approval_refused(self):
        self.approve_all()
        revoke(self.parent)
        with self.assertRaises(ApprovalError):
            self.execute(runner=Mock())

    def test_wrong_digest_refused(self):
        self.approve_all()
        with self.assertRaisesRegex(RunnerError, "sha256"):
            execute_pair(self.parent, self.child, parent_sha256=self.ph,
                         child_sha256="0" * 64, acknowledged=True,
                         image_lookup=lambda: IMAGE_ID, runner=Mock())

    def test_changed_child_refused(self):
        self.approve_all()
        (self.child / "attempt-001.py").write_text(SOURCE_CHILD + "# other")
        with self.assertRaises(ApprovalError):
            self.execute(runner=Mock())

    def test_lineage_mismatch_refused(self):
        self.approve_all()
        (self.child / "lineage.json").write_text(json.dumps({
            "record_type": "optimization_lineage", "parent_run_id": "wrong-run",
            "parent_sha256": self.ph, "task_id": "elementwise_polynomial_001",
        }))
        with self.assertRaisesRegex(RunnerError, "lineage"):
            self.execute(runner=Mock())

    def test_correct_lineage_accepted(self):
        self.approve_all()
        (self.child / "lineage.json").write_text(json.dumps({
            "record_type": "optimization_lineage", "parent_run_id": self.parent.name,
            "parent_sha256": self.ph, "task_id": "elementwise_polynomial_001",
        }))
        self.assertEqual(self.execute()["status"], "evaluated")

    def test_inconsistent_exit_code_rejected(self):
        self.approve_all()
        data = mock_result(self.ph, self.ch)
        record = self.execute(runner=lambda *args: (
            1, "AUTOKERNEL_PAIR_JSON=" + json.dumps(data), False, False))
        self.assertEqual(record["status"], "execution_failed")
        self.assertIn("exit code", record["failure"])

    def test_restricted_command_has_both_readonly_mounts(self):
        with TemporaryDirectory() as t:
            p = Path(t)
            cmd = _paired_command(p / "parent.py", p / "child.py", p / "worker.py",
                                  IMAGE_ID, "ak-pair-" + "a" * 16, self.ph, self.ch)
        text = " ".join(cmd)
        self.assertIn("--network none", text)
        self.assertIn("--read-only", text)
        self.assertIn("--cap-drop ALL", text)
        self.assertIn("--security-opt no-new-privileges:true", text)
        self.assertIn("parent.py,readonly", text)
        self.assertIn("child.py,readonly", text)
        self.assertNotIn("docker.sock", text)
        self.assertEqual(cmd[-4:], [IMAGE_ID, "-I", "-B", "/work/paired_worker.py"])

    def test_success_has_raw_data_and_conservative_flags(self):
        self.approve_all()
        rec = self.execute()
        self.assertEqual(rec["status"], "evaluated")
        self.assertEqual(rec["comparison"][2]["outcome"], "provisionally_faster")
        self.assertFalse(rec["training_eligible"])
        self.assertFalse(rec["optimization_verified"])
        self.assertEqual(len(rec["benchmarks"][2]["paired_rounds"]), 9)
        log = json.loads((self.child / "experiment_records.jsonl").read_text().splitlines()[-1])
        self.assertEqual(log["record_type"], "paired_container_candidate_evaluation")
        self.assertIn("independent repeat", (self.child / log["feedback_file"]).read_text())

    def test_result_wrong_hash_rejected(self):
        data = mock_result(self.ph, "0" * 64)
        with self.assertRaisesRegex(RunnerError, "identity"):
            _parse_paired_result("AUTOKERNEL_PAIR_JSON=" + json.dumps(data), self.ph, self.ch)

    def test_result_wrong_round_rejected(self):
        data = mock_result(self.ph, self.ch)
        data["benchmarks"][0]["paired_rounds"][0]["order"] = ["child"] * 4
        with self.assertRaisesRegex(RunnerError, "benchmark data"):
            _parse_paired_result("AUTOKERNEL_PAIR_JSON=" + json.dumps(data), self.ph, self.ch)

    def test_timeout_recorded_without_claiming_improvement(self):
        self.approve_all()
        rec = self.execute(runner=lambda *args: (-9, "", True, False))
        self.assertEqual(rec["status"], "execution_failed")
        self.assertEqual(rec["failure"], "timeout")
        self.assertFalse(rec["comparison"])
        self.assertFalse(rec["training_eligible"])

    def test_correctness_failure_no_benchmark(self):
        self.approve_all()
        data = mock_result(self.ph, self.ch, status="correctness_failed")
        rec = self.execute(runner=lambda *args: (0, "AUTOKERNEL_PAIR_JSON=" + json.dumps(data), False, False))
        self.assertEqual(rec["status"], "correctness_failed")
        self.assertEqual(rec["benchmarks"], [])
        self.assertEqual(rec["correctness"]["failed_candidate"], "child")

    def test_worker_failure_not_training_eligible(self):
        self.approve_all()
        data = mock_result(self.ph, self.ch)
        data.update(status="worker_failed", correctness={"passed": False}, benchmarks=[], error="cuda error")
        rec = self.execute(runner=lambda *args: (1, "AUTOKERNEL_PAIR_JSON=" + json.dumps(data), False, False))
        self.assertEqual(rec["status"], "worker_failed")
        self.assertFalse(rec["optimization_verified"])

    def test_reject_two_results(self):
        data = mock_result(self.ph, self.ch)
        output = ("AUTOKERNEL_PAIR_JSON=" + json.dumps(data) + "\n") * 2
        with self.assertRaisesRegex(RunnerError, "exactly one"):
            _parse_paired_result(output, self.ph, self.ch)


if __name__ == "__main__":
    unittest.main()


class MultitaskPairTests(unittest.TestCase):
    def test_row_tasks_require_matching_identity_shape_and_version(self):
        from autokernel.task_catalog import EVALUATIONS, SUM_TASK, SOFTMAX_TASK, EVALUATION_VERSION
        for task_id in (SUM_TASK, SOFTMAX_TASK):
            with self.subTest(task=task_id):
                payload = mock_result("a" * 64, "b" * 64)
                payload.update(task_id=task_id, evaluation_version=EVALUATION_VERSION)
                payload["benchmarks"] = [
                    {"input_size": math.prod(shape), "input_shape": list(shape),
                     "dtype": "float32", "paired_rounds": make_rounds()}
                    for shape in EVALUATIONS[task_id].benchmark_shapes
                ]
                def parse(task=task_id):
                    return _parse_paired_result("AUTOKERNEL_PAIR_JSON=" + json.dumps(payload),
                                                "a" * 64, "b" * 64, task)
                self.assertEqual(parse()["status"], "evaluated")
                with self.assertRaisesRegex(RunnerError, "identity"):
                    parse(SOFTMAX_TASK if task_id == SUM_TASK else SUM_TASK)
                shape = payload["benchmarks"][0]["input_shape"]
                payload["benchmarks"][0]["input_shape"] = list(reversed(shape))
                with self.assertRaisesRegex(RunnerError, "size"):
                    parse()
                payload["benchmarks"][0]["input_shape"] = shape
                del payload["evaluation_version"]
                with self.assertRaisesRegex(RunnerError, "version"):
                    parse()
