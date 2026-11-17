"""Synthetic, CPU-only regression tests of v52 immutable receipt consistency."""
import hashlib
import json

import pytest

from autokernel.v52_preflight_receipt_audit import audit
from autokernel.v52_trusted_oracle_preflight import (
    PACKET_SHA, SELECTION_SHA, load_contract,
)

CONTRACT = "docs/research/v52/trusted-contracts-draft-v1.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, sort_keys=True, indent=2) + "\n").encode())


def fake_evidence(tmp_path):
    """Entirely invented event hashes: only structure is under test, not GPU."""
    spec, contract_hash = load_contract(CONTRACT)
    folder = tmp_path / "fake_events"
    folder.mkdir()
    events = []
    for task in spec["tasks"]:
        for case in task["cases"]:
            shape = case["shape"]
            stride = [1] * len(shape)
            if case["layout"] == "last_stride2":
                stride[-1] = 2
            events.append({
                "task_id": task["task_id"], "case_id": case["case_id"],
                "status": "trusted_oracle_passed", "dtype": case["dtype"],
                "layout": case["layout"], "shape": shape, "input_stride": stride,
                "input_sha256": "a" * 64,
                "output_sha256": "b" * 64,
                "output_dtype": ("torch.bool" if task["task_id"] == "drkernel:7968"
                                 else "torch." + case["dtype"]),
                "output_shape": shape,
                "output_nan_count": 0, "output_posinf_count": 0,
                "output_neginf_count": 0,
                "input_mutated": False, "candidate_executed": False,
                "benchmark_executed": False, "training_eligible": False,
            })
    manifest = {
        "schema_version": "pynova_v52_oracle_preflight_draft_v1",
        "contract_sha256": contract_hash, "selection_sha256": SELECTION_SHA,
        "source_packet_sha256": PACKET_SHA, "device": "cuda",
        "gpu_name": "NVIDIA GeForce RTX 5080",
        "gpu_compute_capability": [12, 0], "torch_version": "2.7.1+cu128",
        "total_cases": 64, "source_code_executed": False,
        "candidate_executed": False, "benchmark_executed": False,
        "training_eligible": False,
    }
    write_json(folder / "manifest.json", manifest)
    event_raw = "".join(json.dumps(e, sort_keys=True) + "\n" for e in events).encode()
    (folder / "events.jsonl").write_bytes(event_raw)
    summary = {
        "schema_version": "pynova_v52_oracle_preflight_draft_summary_v1",
        "manifest_sha256": sha((folder / "manifest.json").read_bytes()),
        "events_sha256": sha(event_raw), "contract_sha256": contract_hash,
        "total_cases": 64, "trusted_oracle_passed": 64,
        "trusted_oracle_failed": 0, "source_executed": False,
        "candidate_executed": False, "benchmark_executed": False,
        "training_eligible": False, "contract_frozen": False,
        "status": "review_required_not_authorized_for_candidate_execution",
    }
    write_json(folder / "summary.json", summary)
    return folder


def rehash(folder, event_edit=None, manifest_edit=None, summary_edit=None):
    if event_edit:
        events = [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()]
        event_edit(events)
        (folder / "events.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in events))
    if manifest_edit:
        manifest = json.loads((folder / "manifest.json").read_text())
        manifest_edit(manifest)
        write_json(folder / "manifest.json", manifest)
    summary = json.loads((folder / "summary.json").read_text())
    summary["manifest_sha256"] = sha((folder / "manifest.json").read_bytes())
    summary["events_sha256"] = sha((folder / "events.jsonl").read_bytes())
    if summary_edit:
        summary_edit(summary)
    write_json(folder / "summary.json", summary)


def test_valid_synthetic_receipt_is_structurally_consistent(tmp_path):
    root = fake_evidence(tmp_path)
    r = audit(CONTRACT, root, sha((root / "summary.json").read_bytes()))
    assert r["n_events"] == 64
    assert set(r["passed_by_task"]) == {
        "drkernel:6016", "drkernel:8430", "drkernel:7968", "drkernel:270",
    }
    assert set(r["passed_by_task"].values()) == {16}
    assert not r["candidate_execution_authorized"]
    assert not r["numerical_independent_replication"]


def test_receipt_sha_chain_tamper_refused(tmp_path):
    root = fake_evidence(tmp_path)
    with (root / "events.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="digest chain"):
        audit(CONTRACT, root)


def test_operator_summary_sha_mismatch_refused(tmp_path):
    root = fake_evidence(tmp_path)
    with pytest.raises(ValueError, match="Operator-reported summary"):
        audit(CONTRACT, root, "0" * 64)


@pytest.mark.parametrize("field,value", [
    ("task_id", "drkernel:1234"),
    ("output_dtype", "torch.float32"),
    ("status", "candidate_correctness_passed"),
    ("candidate_executed", True),
    ("input_mutated", True),
])
def test_event_forgery_refused_even_if_summary_rehashed(tmp_path, field, value):
    root = fake_evidence(tmp_path)
    def change(events):
        event = next(e for e in events if e["task_id"] == "drkernel:7968")
        event[field] = value
    rehash(root, event_edit=change)
    with pytest.raises(ValueError):
        audit(CONTRACT, root)


def test_missing_duplicate_event_refused(tmp_path):
    root = fake_evidence(tmp_path)
    rehash(root, event_edit=lambda x: x.__setitem__(1, dict(x[0])))
    with pytest.raises(ValueError, match="duplicate"):
        audit(CONTRACT, root)


def test_fake_gpu_platform_refused(tmp_path):
    root = fake_evidence(tmp_path)
    rehash(root, manifest_edit=lambda m: m.update({"device": "cpu"}))
    with pytest.raises(ValueError, match="CUDA"):
        audit(CONTRACT, root)


def test_premature_freeze_refused(tmp_path):
    root = fake_evidence(tmp_path)
    rehash(root, summary_edit=lambda s: s.update({"contract_frozen": True}))
    with pytest.raises(ValueError, match="prematurely frozen"):
        audit(CONTRACT, root)


def test_case_shape_drift_refused(tmp_path):
    root = fake_evidence(tmp_path)
    def change(events):
        events[0]["shape"] = [1, 1]
    rehash(root, event_edit=change)
    with pytest.raises(ValueError, match="fixture identity"):
        audit(CONTRACT, root)
