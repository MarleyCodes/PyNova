"""No Docker or generated candidate is executed by these tests."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from autokernel.__main__ import run
from autokernel.approval import ApprovalError, approve, revoke
from autokernel.dataset import build
from autokernel.iterate import prepare
from autokernel.task_catalog import EVALUATIONS, EVALUATION_VERSION, SOFTMAX_TASK, SUM_TASK
from autokernel.container_runner import (
    _command, _parse_worker_result, _verify_and_stage, execute_reviewed,
    RunnerError, IMAGE,
)
SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + i, mask=i < n)
    tl.store(y + i, values * values + 2 * values + 1, mask=i < n)

def candidate(x):
    y = torch.empty_like(x)
    kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)
    return y
"""

IMAGE_ID = "sha256:" + "f" * 64


class ContainerRunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        args = SimpleNamespace(runs_dir=self.root / "runs", model="test", timeout=1,
                               seed=None, max_attempts=1)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run(args, Mock(return_value=SOURCE)), 0)
        self.run_dir, = args.runs_dir.iterdir()
        self.digest = hashlib.sha256(SOURCE.encode()).hexdigest()

    def _approve(self):
        approve(self.run_dir, expected_sha256=self.digest, reviewed=True)

    def test_no_execution_without_review(self):
        runner = Mock()
        with self.assertRaises(ApprovalError):
            execute_reviewed(self.run_dir, sha256=self.digest, timeout=10, acknowledged=True,
                             image_lookup=lambda: IMAGE_ID, runner=runner)
        runner.assert_not_called()

    def test_no_execution_without_new_acknowledgment(self):
        self._approve()
        runner = Mock()
        with self.assertRaisesRegex(RunnerError, "acknowledge"):
            execute_reviewed(self.run_dir, sha256=self.digest, timeout=10, acknowledged=False,
                             image_lookup=lambda: IMAGE_ID, runner=runner)
        runner.assert_not_called()

    def test_refuses_wrong_digest(self):
        self._approve()
        with self.assertRaisesRegex(RunnerError, "sha256"):
            execute_reviewed(self.run_dir, sha256="0" * 64, timeout=10, acknowledged=True,
                             image_lookup=lambda: IMAGE_ID, runner=Mock())

    def test_rejects_tampered_snapshot(self):
        self._approve()
        (self.run_dir / "attempt-001.py").write_text(SOURCE + "# modified")
        runner = Mock()
        with self.assertRaises(ApprovalError):
            execute_reviewed(self.run_dir, sha256=self.digest, timeout=10, acknowledged=True,
                             image_lookup=lambda: IMAGE_ID, runner=runner)
        runner.assert_not_called()

    def test_revoked_review_cannot_execute(self):
        self._approve()
        revoke(self.run_dir)
        with self.assertRaisesRegex(ApprovalError, "revoked"):
            execute_reviewed(self.run_dir, sha256=self.digest, timeout=10, acknowledged=True,
                             image_lookup=lambda: IMAGE_ID, runner=Mock())

    def test_command_never_mounts_project_or_docker_socket(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            argv = _command(p / "candidate.py", p / "worker.py", IMAGE_ID,
                            "ak-eval-" + "f" * 16, self.digest)
        text = " ".join(argv)
        self.assertIn("--network none", text)
        self.assertIn("--read-only", text)
        self.assertIn("--cap-drop ALL", text)
        self.assertIn("--security-opt no-new-privileges:true", text)
        self.assertNotIn("docker.sock", text)
        self.assertNotIn("--privileged", text)
        self.assertIn("--gpus all", text)
        self.assertEqual(argv[-4:], [IMAGE_ID, "-I", "-B", "/work/worker.py"])

    def test_staging_copies_exact_reviewed_bytes(self):
        self._approve()
        with TemporaryDirectory() as tmp:
            details, path = _verify_and_stage(self.run_dir, self.digest, Path(tmp))
            self.assertEqual(path.read_bytes(), SOURCE.encode())
            self.assertEqual(details["record"]["source_kind"], "model_generated")

    def test_success_record_is_separate_from_trusted_fixture(self):
        self._approve()
        payload = {
            "schema_version": 1, "task_id": "elementwise_polynomial_001",
            "source_sha256": self.digest, "status": "evaluated",
            "correctness": {"passed": True, "tests_passed": 10},
            "benchmarks": [
                {"input_size": i, "raw_timings_us": {"compiled": [2.] * 5, "candidate": [1.] * 5},
                 "median_us": {"compiled": 2., "candidate": 1.}, "speedup_vs_compiled": 2.}
                for i in (100_000, 1_000_000, 4_000_000, 16_000_000)
            ],
            "gpu": "mock GPU", "pytorch": "mock", "triton": "mock",
        }
        worker = Mock(return_value=(0, "AUTOKERNEL_RESULT_JSON=" + json.dumps(payload), False, False))
        record = execute_reviewed(self.run_dir, sha256=self.digest, timeout=20, acknowledged=True,
                                  image_lookup=lambda: IMAGE_ID, runner=worker)
        self.assertEqual(record["status"], "evaluated")
        self.assertTrue(record["candidate_evaluated"])
        self.assertFalse(record["training_eligible"])
        stored = json.loads((self.run_dir / "experiment_records.jsonl").read_text().splitlines()[-1])
        self.assertEqual(stored["source_sha256"], self.digest)
        self.assertEqual(stored["record_type"], "reviewed_container_candidate_evaluation")
        self.assertIn("All configured correctness", (self.run_dir / stored["feedback_file"]).read_text())
        cmd = worker.call_args.args[0]
        self.assertIn(IMAGE_ID, cmd)
        self.assertIn("--network", cmd)

    def test_timeout_is_recorded_as_failure(self):
        self._approve()
        record = execute_reviewed(self.run_dir, sha256=self.digest, timeout=20, acknowledged=True,
                                  image_lookup=lambda: IMAGE_ID,
                                  runner=lambda *args: (-9, "", True, False))
        self.assertEqual(record["status"], "execution_failed")
        self.assertEqual(record["failure"], "timeout")
        self.assertFalse(record["candidate_evaluated"])

    def test_correctness_failure_preserved(self):
        self._approve()
        result = {"task_id": "elementwise_polynomial_001", "source_sha256": self.digest,
                  "status": "correctness_failed", "correctness": {
                      "passed": False, "tests_passed": 2,
                      "failed_case": "random_17", "error": "bad result"}, "benchmarks": []}
        record = execute_reviewed(self.run_dir, sha256=self.digest, timeout=20, acknowledged=True,
                                  image_lookup=lambda: IMAGE_ID, runner=lambda *args: (
                                      0, "AUTOKERNEL_RESULT_JSON=" + json.dumps(result), False, False))
        self.assertEqual(record["status"], "correctness_failed")
        self.assertEqual(record["benchmarks"], [])



    def test_trusted_reference_failure_does_not_blame_candidate(self):
        from autokernel._container_worker import _check_case
        reference = Mock(side_effect=RuntimeError("trusted reference failed"))
        candidate = Mock()
        record = {}
        with self.assertRaisesRegex(RuntimeError, "trusted reference failed"):
            _check_case(None, candidate, reference, object(), "random",
                        SimpleNamespace(atol=1e-5, rtol=1e-5), record, 0)
        candidate.assert_not_called()
        self.assertEqual(record, {})

    def test_candidate_execution_exception_has_distinct_stage(self):
        from autokernel._container_worker import _check_case
        x = Mock()
        x.clone.return_value = x
        candidate = Mock(side_effect=RuntimeError("JIT compile failed"))
        result = {}
        ok = _check_case(None, candidate, lambda x: x, x, "random",
                         SimpleNamespace(atol=1e-5, rtol=1e-5), result, 0)
        self.assertFalse(ok)
        self.assertEqual(result["status"], "correctness_failed")
        self.assertEqual(result["correctness"]["failure_stage"], "candidate_execution")
        self.assertIn("JIT compile failed", result["correctness"]["error"])

    def test_candidate_import_failure_feeds_next_generation(self):
        self._approve()
        payload = {
            "task_id": "elementwise_polynomial_001",
            "source_sha256": self.digest,
            "status": "candidate_load_failed",
            "correctness": {
                "passed": False, "tests_passed": 0,
                "failed_case": "candidate_import",
                "failure_stage": "candidate_import",
                "error": "AttributeError: missing symbol",
            },
            "benchmarks": [],
        }
        record = execute_reviewed(
            self.run_dir, sha256=self.digest, timeout=20, acknowledged=True,
            image_lookup=lambda: IMAGE_ID,
            runner=lambda *args: (0, "AUTOKERNEL_RESULT_JSON=" + json.dumps(payload), False, False),
        )
        self.assertEqual(record["status"], "candidate_load_failed")
        self.assertFalse(record["candidate_evaluated"])
        self.assertTrue(record["evaluation_attempted"])
        self.assertIn("candidate_import", (self.run_dir / record["feedback_file"]).read_text())
        prompt, lineage = prepare(self.run_dir)
        self.assertIn("Candidate import FAILED", prompt)
        self.assertIn("AttributeError: missing symbol", prompt)
        self.assertEqual(lineage["parent_evaluation_status"], "candidate_load_failed")

    def test_import_failure_requires_structured_evidence(self):
        good = {
            "task_id": "elementwise_polynomial_001",
            "source_sha256": self.digest,
            "status": "candidate_load_failed",
            "correctness": {
                "passed": False, "tests_passed": 0,
                "failed_case": "candidate_import",
                "failure_stage": "candidate_import",
                "error": "RuntimeError: bad import",
            },
            "benchmarks": [],
        }
        text = "AUTOKERNEL_RESULT_JSON=" + json.dumps(good)
        self.assertEqual(_parse_worker_result(text, self.digest), good)
        for changes in (
            {"failure_stage": "output_validation"},
            {"tests_passed": 1},
            {"error": ""},
            {"passed": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(RunnerError):
                bad = dict(good, correctness=dict(good["correctness"], **changes))
                _parse_worker_result("AUTOKERNEL_RESULT_JSON=" + json.dumps(bad), self.digest)

    def test_worker_failure_does_not_feed_qwen(self):
        self._approve()
        result = {
            "task_id": "elementwise_polynomial_001",
            "source_sha256": self.digest,
            "status": "worker_failed",
            "correctness": {"passed": False},
            "benchmarks": [],
            "error": "RuntimeError: GPU not found",
        }
        record = execute_reviewed(
            self.run_dir, sha256=self.digest, timeout=20, acknowledged=True,
            image_lookup=lambda: IMAGE_ID,
            runner=lambda *args: (1, "AUTOKERNEL_RESULT_JSON=" + json.dumps(result), False, False),
        )
        self.assertEqual(record["status"], "worker_failed")
        from autokernel.iterate import FeedbackError
        with self.assertRaisesRegex(FeedbackError, "No real"):
            prepare(self.run_dir)

    def test_untrusted_result_cannot_claim_different_hash(self):
        result = {"task_id": "elementwise_polynomial_001", "source_sha256": "0" * 64,
                  "status": "evaluated", "correctness": {"passed": True}, "benchmarks": [1, 2, 3, 4]}
        with self.assertRaisesRegex(RunnerError, "identity"):
            _parse_worker_result("AUTOKERNEL_RESULT_JSON=" + json.dumps(result), self.digest)


    def test_malformed_worker_payload_is_recorded_as_execution_failure(self):
        self._approve()
        for fields in ({"status": []}, {"error": float("nan")}, {"gpu": float("inf")}):
            with self.subTest(fields=fields):
                payload = {
                    "task_id": "elementwise_polynomial_001",
                    "source_sha256": self.digest,
                    "status": "worker_failed",
                    "correctness": {"passed": False},
                    "benchmarks": [],
                    **fields,
                }
                record = execute_reviewed(
                    self.run_dir, sha256=self.digest, timeout=20, acknowledged=True,
                    image_lookup=lambda: IMAGE_ID,
                    runner=lambda *args: (1, "AUTOKERNEL_RESULT_JSON=" + json.dumps(payload), False, False),
                )
                self.assertEqual(record["status"], "execution_failed")
                self.assertFalse(record["candidate_evaluated"])
                stored = json.loads((self.run_dir / "experiment_records.jsonl").read_text().splitlines()[-1])
                self.assertEqual(stored["status"], "execution_failed")

    def _task_run(self, task_id):
        # SOURCE is a static fixture. The mocked runner never imports it.
        args = SimpleNamespace(runs_dir=self.root / "tasks", model="test", timeout=1,
                               seed=None, max_attempts=1, task=task_id)
        request = Mock(return_value=SOURCE)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run(args, request), 0)
        run_dir, = args.runs_dir.iterdir()
        self.assertIn(task_id, request.call_args.args[0])
        self.assertFalse((run_dir / "review_approval.json").exists())
        return run_dir

    def test_reduction_task_flows_through_approval_results_and_feedback(self):
        run_dir = self._task_run(SUM_TASK)
        payload = {
            "task_id": SUM_TASK,
            "source_sha256": self.digest,
            "evaluation_version": EVALUATION_VERSION,
            "status": "evaluated",
            "correctness": {"passed": True, "tests_passed": 10},
            "benchmarks": [
                {"input_size": math.prod(shape), "input_shape": list(shape), "dtype": "float32",
                 "raw_timings_us": {"compiled": [2.] * 5, "candidate": [1.] * 5},
                 "median_us": {"compiled": 2., "candidate": 1.}, "speedup_vs_compiled": 2.}
                for shape in EVALUATIONS[SUM_TASK].benchmark_shapes
            ],
        }
        runner = Mock(return_value=(0, "AUTOKERNEL_RESULT_JSON=" + json.dumps(payload), False, False))
        options = dict(sha256=self.digest, timeout=20, acknowledged=True,
                       image_lookup=lambda: IMAGE_ID, runner=runner)
        with self.assertRaises(ApprovalError):
            execute_reviewed(run_dir, **options)
        runner.assert_not_called()
        review = approve(run_dir, expected_sha256=self.digest, reviewed=True)
        self.assertEqual(review["task_id"], SUM_TASK)

        with self.assertRaisesRegex(RunnerError, "identity"):
            _parse_worker_result(runner.return_value[1], self.digest, SOFTMAX_TASK)
        wrong_shape = dict(payload["benchmarks"][0], input_shape=[257, 128])
        invalid = dict(payload, benchmarks=[wrong_shape, *payload["benchmarks"][1:]])
        with self.assertRaisesRegex(RunnerError, "workload"):
            _parse_worker_result("AUTOKERNEL_RESULT_JSON=" + json.dumps(invalid), self.digest, SUM_TASK)

        record = execute_reviewed(run_dir, **options)
        self.assertEqual(record["status"], "evaluated")
        self.assertEqual(record["task_id"], SUM_TASK)
        self.assertIn(f"AUTOKERNEL_TASK_ID={SUM_TASK}", runner.call_args.args[0])
        prompt, lineage = prepare(run_dir)
        self.assertIn("torch.sum(x, dim=-1)", prompt)
        self.assertIn("(128, 257)", prompt)
        self.assertEqual(lineage["task_id"], SUM_TASK)
        summary = build(run_dir.parent, self.root / "dataset")
        self.assertEqual(summary["correctness_evaluated_count"], 1)
        self.assertEqual(summary["sft_examples_exported"], 0)

    def test_relabeling_a_reviewed_run_requires_new_approval(self):
        run_dir = self._task_run(SOFTMAX_TASK)
        approve(run_dir, expected_sha256=self.digest, reviewed=True)
        for filename in ("evaluation_request.json", "candidates.jsonl"):
            path = run_dir / filename
            data = json.loads(path.read_text())
            data["task_id"] = SUM_TASK
            path.write_text(json.dumps(data) + "\n")

        runner = Mock()
        with self.assertRaisesRegex(ApprovalError, "task_id"):
            execute_reviewed(run_dir, sha256=self.digest, timeout=20, acknowledged=True,
                             image_lookup=lambda: IMAGE_ID, runner=runner)
        runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
