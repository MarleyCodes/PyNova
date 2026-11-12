"""CPU-only safety and determinism tests: no candidate import or execution."""
import hashlib
import json
from pathlib import Path

import pytest

from training.pynova_verification_queue import (
    feedback_metrics, select, stage, write_queue,
)

CODE = "class ModelNew:\n    def forward(self, x):\n        return x\n"
SHA = hashlib.sha256(CODE.encode()).hexdigest()


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def task(parent, family, split="train"):
    return dict(canonical_parent_id=parent, split=split, training_family=family)


def candidate(parent, ident, speedup, split="train", code=CODE, feedback=True):
    return dict(parent_task_id=parent, task_group_id=parent, candidate_id=ident,
                split=split, extracted_code=code,
                code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                round=3,
                feedback_after=dict(correctness=True, speedup=speedup) if feedback else None,
                training_eligible=False)


def test_metrics_fail_closed_for_prose_and_falsehoods():
    assert feedback_metrics(dict(correctness=True, speedup=2.1)) == (True, 2.1)
    assert feedback_metrics('correctness: true\nspeedup: 3.25') == (True, "3.25")
    assert feedback_metrics("some speedup was good") == (None, None)
    assert feedback_metrics('Server: {"correctness": true, "speedup": 4.85}') == (True, "4.85")
    assert feedback_metrics(dict(correctness=False, speedup=40)) == (False, 40)


def test_queue_selects_diverse_verified_hashes_and_train_only(tmp_path):
    tasks = jsonl(tmp_path / "tasks.jsonl",
        [task("drkernel:7665", "elementwise"), task("drkernel:44", "reduction"),
         task("drkernel:45", "convolution"), task("drkernel:46", "matrix"),
         task("drkernel:heldout", "elementwise", "test")])
    rows = [
        candidate("drkernel:7665", "ok-elementwise", 4.8),
        candidate("drkernel:44", "ok-reduction", 3.0),
        candidate("drkernel:45", "ok-convolution", 2.0),
        candidate("drkernel:46", "wrong", 50.0),
        candidate("drkernel:heldout", "heldout", 6.0, split="test"),
        candidate("drkernel:44", "unscored", 2.0, feedback=False),
    ]
    tampered = candidate("drkernel:46", "tampered", 3.0)
    tampered["code_sha256"] = "0" * 64
    rows.append(tampered)
    cands = jsonl(tmp_path / "candidates.jsonl", rows)
    a, counts = select(tasks, cands, limit=10)
    b, _ = select(tasks, cands, limit=10)
    assert a == b
    assert {x["family"] for x in a} == {"elementwise", "reduction", "convolution"}
    assert counts["selected"] == 3
    assert counts["invalid_identity_code_or_hash"] == 1
    assert all(x["training_eligible"] is False and x["approved"] is False
               and x["executable"] is False for x in a)
    assert next(x for x in a if x["candidate_id"] == "ok-elementwise")["trusted_contract"] == "drkernel_7665_nanmask"
    path = tmp_path / "queue.jsonl"
    write_queue(a, path)
    with pytest.raises(FileExistsError):
        write_queue(a, path)


def test_stage_is_source_only_exact_hash_and_refuses_unknown_contract(tmp_path):
    tasks = jsonl(tmp_path / "tasks.jsonl",
        [task("drkernel:7665", "elementwise"), task("drkernel:other", "reduction")])
    rows = [candidate("drkernel:7665", "approved-for-review-not-execution", 4.85),
            candidate("drkernel:other", "unsupported", 2.0)]
    cands = jsonl(tmp_path / "candidates.jsonl", rows)
    queue, _ = select(tasks, cands, limit=10)
    q = tmp_path / "queue.jsonl"
    write_queue(queue, q)
    output = tmp_path / "staged"
    with pytest.raises(ValueError, match="trusted reference contract"):
        stage(q, cands, "unsupported", output)
    assert not output.exists()
    record = stage(q, cands, "approved-for-review-not-execution", output)
    assert record["approved"] is False and record["evaluated"] is False
    assert (output / "candidate.py").read_text() == CODE
    assert not (output / "native_approval.json").exists()
    assert not (output / "native_result.json").exists()
    with pytest.raises(ValueError, match="already exists"):
        stage(q, cands, "approved-for-review-not-execution", output)
    changed = candidate("drkernel:7665", "approved-for-review-not-execution", 4.85,
                        code=CODE + "# edit")
    jsonl(cands, [changed])
    with pytest.raises(ValueError, match="changed"):
        stage(q, cands, "approved-for-review-not-execution", tmp_path / "tampered")
