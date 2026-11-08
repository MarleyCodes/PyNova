"""Version 0.4 review gate tests: none imports or executes candidate source."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from autokernel.__main__ import run
from autokernel.approval import ApprovalError, approve, inspect, revoke, verify

SOURCE = '''import torch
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
'''


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        args = SimpleNamespace(
            runs_dir=root / "runs", model="test", timeout=1,
            seed=None, max_attempts=1,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run(args, Mock(return_value=SOURCE)), 0)
        self.run_dir, = args.runs_dir.iterdir()
        self.digest = hashlib.sha256(SOURCE.encode()).hexdigest()

    def test_inspect_checks_exact_bytes_and_no_execution(self):
        item = inspect(self.run_dir)
        self.assertEqual(item["sha256"], self.digest)
        self.assertEqual(item["source"], SOURCE)
        self.assertFalse((self.run_dir / "review_approval.json").exists())

    def test_approval_requires_correct_hash_and_explicit_review(self):
        with self.assertRaises(ApprovalError):
            approve(self.run_dir, expected_sha256=self.digest, reviewed=False)
        with self.assertRaises(ApprovalError):
            approve(self.run_dir, expected_sha256="0" * 64, reviewed=True)
        self.assertFalse((self.run_dir / "review_approval.json").exists())
        recorded = approve(self.run_dir, expected_sha256=self.digest, reviewed=True)
        self.assertFalse(recorded["execution_authorized"])
        self.assertFalse(recorded["candidate_executed"])
        self.assertEqual(verify(self.run_dir)["source_sha256"], self.digest)
        self.assertEqual(len((self.run_dir / "approval_events.jsonl").read_text().splitlines()), 1)

    def test_duplicate_approval_rejected(self):
        approve(self.run_dir, expected_sha256=self.digest, reviewed=True)
        with self.assertRaises(ApprovalError):
            approve(self.run_dir, expected_sha256=self.digest, reviewed=True)

    def test_tamper_after_approval_is_rejected(self):
        approve(self.run_dir, expected_sha256=self.digest, reviewed=True)
        (self.run_dir / "attempt-001.py").write_text(SOURCE + "\n# changed\n")
        with self.assertRaisesRegex(ApprovalError, "changed"):
            verify(self.run_dir)

    def test_snapshot_path_traversal_is_rejected(self):
        path = self.run_dir / "evaluation_request.json"
        obj = json.loads(path.read_text())
        obj["snapshot"] = "../outside.py"
        path.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ApprovalError, "snapshot name"):
            inspect(self.run_dir)

    def test_snapshot_symlink_is_rejected(self):
        snapshot = self.run_dir / "attempt-001.py"
        target = self.run_dir / "original.py"
        snapshot.rename(target)
        snapshot.symlink_to(target)
        with self.assertRaisesRegex(ApprovalError, "symlink"):
            inspect(self.run_dir)

    def test_registered_candidate_must_match(self):
        path = self.run_dir / "candidates.jsonl"
        item = json.loads(path.read_text())
        item["source_sha256"] = "0" * 64
        path.write_text(json.dumps(item) + "\n")
        with self.assertRaisesRegex(ApprovalError, "matching"):
            inspect(self.run_dir)

    def test_static_only_source_not_auto_approved(self):
        with self.assertRaises(ApprovalError):
            verify(self.run_dir)

    def test_revocation_invalidates_approval(self):
        approve(self.run_dir, expected_sha256=self.digest, reviewed=True)
        revoked = revoke(self.run_dir)
        self.assertEqual(revoked["source_sha256"], self.digest)
        with self.assertRaisesRegex(ApprovalError, "revoked"):
            verify(self.run_dir)
        with self.assertRaises(ApprovalError):
            approve(self.run_dir, expected_sha256=self.digest, reviewed=True)


if __name__ == "__main__":
    unittest.main()
