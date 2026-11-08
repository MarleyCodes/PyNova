"""Trusted worker orchestration tests, with all subprocess execution mocked."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from autokernel.trusted_subprocess import TrustedWorkerError, evaluate_trusted_in_subprocess


class WorkerTests(unittest.TestCase):
    def test_only_fixed_worker_can_be_launched(self):
        with TemporaryDirectory() as directory:
            with patch("autokernel.trusted_subprocess.subprocess.run", return_value=SimpleNamespace(
                returncode=0, stdout="TRUSTED_FIXTURE_STATUS=evaluated", stderr="")) as mock_run:
                result = evaluate_trusted_in_subprocess(directory, 30)
            cmd = mock_run.call_args.args[0]
            self.assertIn("-I", cmd)
            self.assertTrue(cmd[2].endswith("_trusted_worker.py"))
            self.assertEqual(len(cmd), 4)
            self.assertNotIn("attempt-", " ".join(cmd))
            self.assertFalse(result["model_candidate_evaluated"])
            self.assertEqual(result["status"], "completed")
            self.assertTrue((Path(directory) / "trusted_worker_status.json").exists())

    def test_timeout_recorded_without_mislabeling_candidate(self):
        with TemporaryDirectory() as directory:
            with patch("autokernel.trusted_subprocess.subprocess.run", side_effect=subprocess.TimeoutExpired(
                ["python"], 2, output=b"partial", stderr=b"timeout")):
                result = evaluate_trusted_in_subprocess(directory, 2)
            self.assertEqual(result["status"], "timeout")
            self.assertFalse(result["model_candidate_evaluated"])
            self.assertIn("partial", (Path(directory) / "trusted_worker_stdout.txt").read_text())

    def test_nonzero_returncode_logged(self):
        with TemporaryDirectory() as directory:
            with patch("autokernel.trusted_subprocess.subprocess.run", return_value=SimpleNamespace(
                returncode=1, stdout="", stderr="gpu error")):
                result = evaluate_trusted_in_subprocess(directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["returncode"], 1)
            self.assertEqual(json.loads((Path(directory) / "trusted_worker_status.json").read_text())["returncode"], 1)

    def test_invalid_timeout_does_not_spawn_process(self):
        with TemporaryDirectory() as directory:
            with patch("autokernel.trusted_subprocess.subprocess.run") as mock_run:
                with self.assertRaises(TrustedWorkerError):
                    evaluate_trusted_in_subprocess(directory, -1)
                mock_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
