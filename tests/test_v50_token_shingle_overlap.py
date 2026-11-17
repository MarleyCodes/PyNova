"""CPU-only shingle-screen tests: no generated candidate code is imported."""
import json

import pytest

from training.v50_token_shingle_overlap import scan, sha, shingles, main


LONG = """import torch
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        first = torch.relu(x)
        second = first * 3.25
        third = second + 1.5
        fourth = torch.sigmoid(third)
        fifth = fourth - 2.0
        sixth = torch.cos(fifth)
        seventh = sixth * 0.125
        eighth = torch.tanh(seventh)
        ninth = eighth + third
        tenth = torch.exp(ninth)
        return torch.log1p(tenth)
"""

RENAMED = (LONG.replace("self", "obj").replace(" x):", " values):")
           .replace("(x)", "(values)")
           .replace("first", "stage1").replace("second", "stage2")
           .replace("third", "stage3").replace("fourth", "stage4")
           .replace("fifth", "stage5").replace("sixth", "stage6")
           .replace("seventh", "stage7").replace("eighth", "stage8")
           .replace("ninth", "stage9").replace("tenth", "stage10"))

EDITED = LONG.replace("0.125", "0.25")
OTHER = """import torch
class Model(torch.nn.Module):
    def forward(self, x):
        return torch.sort(x, dim=0).values
"""


def fixture(tmp_path):
    file = tmp_path / "references.jsonl"
    sources = [
        ("drkernel:1", "train", LONG),
        ("drkernel:2", "validation", RENAMED),
        ("drkernel:3", "test", EDITED),
        ("drkernel:4", "train", OTHER),
    ]
    rows = [
        {"upstream_id": uid, "task_group_id": "group:" + uid,
         "split": split, "python_reference_text": src,
         "source_reference_sha256": sha(src.encode())}
        for uid, split, src in sources
    ]
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return file, rows


def synthetic_scan(path, **kwargs):
    return scan(path, expected_sha256=sha(path.read_bytes()), **kwargs)


def test_renamed_and_edited_program_retrieval(tmp_path):
    path, _ = fixture(tmp_path)
    r = synthetic_scan(path, min_similarity=0.65)
    assert r["records"] == 4
    assert r["split_counts"] == {"test": 1, "train": 2, "validation": 1}
    assert not r["generated_code_executed"] and not r["training_eligible"]
    assert r["holdouts_modified"] is False
    pairs = {(x["first_id"], x["second_id"]) for x in r["similar_pairs"]}
    assert ("drkernel:1", "drkernel:2") in pairs
    assert ("drkernel:1", "drkernel:3") in pairs
    assert ("drkernel:2", "drkernel:3") in pairs
    assert ("drkernel:4", "drkernel:2") not in pairs
    assert r["similar_pairs_truncated"] is False


def test_identifier_rename_tolerant_and_literal_changes_visible():
    assert shingles(LONG) == shingles(RENAMED)
    assert shingles(LONG) != shingles(EDITED)
    assert shingles(LONG) != shingles(OTHER)
    assert len(shingles(LONG)) >= 12


def test_strict_threshold_and_truncation(tmp_path):
    path, _ = fixture(tmp_path)
    strict = synthetic_scan(path, min_similarity=1)
    assert any(x["first_id"] == "drkernel:1" and x["second_id"] == "drkernel:2"
               for x in strict["similar_pairs"])
    assert not any(x["second_id"] == "drkernel:3" for x in strict["similar_pairs"])
    capped = synthetic_scan(path, min_similarity=0.65, max_report=1)
    assert capped["similar_pairs_count"] >= 2
    assert len(capped["similar_pairs"]) == 1
    assert capped["similar_pairs_truncated"] is True


def test_original_sha_guard_and_reference_tamper(tmp_path):
    path, rows = fixture(tmp_path)
    original = sha(path.read_bytes())
    rows[0]["python_reference_text"] += "\n# edited"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="corpus SHA-256"):
        scan(path, expected_sha256=original)
    with pytest.raises(ValueError, match="Reference identity"):
        synthetic_scan(path)


def test_invalid_args_and_duplicate_id(tmp_path):
    path, rows = fixture(tmp_path)
    with pytest.raises(ValueError, match="min_similarity"):
        synthetic_scan(path, min_similarity=0)
    with pytest.raises(ValueError, match="max_report"):
        synthetic_scan(path, max_report=-1)
    rows[-1]["upstream_id"] = rows[0]["upstream_id"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="Reference identity"):
        synthetic_scan(path)


def test_short_heldout_reported(tmp_path):
    path, rows = fixture(tmp_path)
    src = "x = 1\n"
    rows[1]["python_reference_text"] = src
    rows[1]["source_reference_sha256"] = sha(src.encode())
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = synthetic_scan(path)
    assert report["n_heldout_short"] >= 1
    assert any(x["task_id"] == "drkernel:2" for x in report["short_heldout_examples"])


def test_existing_output_not_overwritten(tmp_path):
    path, _ = fixture(tmp_path)
    output = tmp_path / "existing.json"
    output.write_text("immutable")
    with pytest.raises(SystemExit):
        main(["--references", str(path), "--output", str(output)])
    assert output.read_text() == "immutable"
