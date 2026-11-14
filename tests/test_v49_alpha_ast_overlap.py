"""Synthetic, CPU-only alpha-identifier overlap diagnostics. No source imports."""
import json
from pathlib import Path

import pytest

from training.v49_alpha_ast_overlap import analyze, alpha_ast_sha, sha, main


def test_rename_invariant_but_semantic_structures_preserved():
    assert alpha_ast_sha("def forward(self, x):\n return x*x + 1") == (
        alpha_ast_sha("def forward(obj, a):\n return a*a + 1"))
    assert alpha_ast_sha("def forward(self, x):\n return x*x + 1") != (
        alpha_ast_sha("def forward(self, x):\n return x*x + 2"))
    assert alpha_ast_sha("def forward(self, x):\n return x*x") != (
        alpha_ast_sha("def forward(self, x):\n return x+x"))
    # x+x and x+y have different identifier-sharing relationships.
    assert alpha_ast_sha("def forward(self, x, y):\n return x+x") != (
        alpha_ast_sha("def forward(self, x, y):\n return x+y"))


def corpus(tmp_path):
    refs = tmp_path / "references.jsonl"
    sources = [
        ("drkernel:100", "train", "def forward(self, x):\n return x*x + 1\n"),
        ("drkernel:200", "validation", "def forward(obj, y):\n return y*y + 1\n"),
        ("drkernel:300", "test", "def forward(self, x):\n return x*x + 2\n"),
        ("drkernel:400", "train", "def forward(self, x):\n return x*x + 1\n"),
    ]
    rows = [dict(upstream_id=uid, split=split,
                 task_group_id=f"g:{uid}", python_reference_text=src,
                 source_reference_sha256=sha(src.encode()))
            for uid, split, src in sources]
    refs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return refs, rows


def test_detect_cross_split_rename_collision_without_training(tmp_path):
    path, _ = corpus(tmp_path)
    report = analyze(path, expected_sha256=sha(path.read_bytes()))
    assert report["n_records"] == 4
    assert report["split_counts"] == {"test": 1, "train": 2, "validation": 1}
    assert report["n_alpha_ast_cross_split_groups"] == 1
    assert report["n_alpha_ast_cross_split_records"] == 3
    assert {x["task_id"] for x in report["review_groups"][0]["records"]} == {
        "drkernel:100", "drkernel:200", "drkernel:400"}
    assert report["training_eligible"] is False
    assert report["holdout_modified"] is False
    assert report["source_code_executed"] is False
    assert report["review_groups_truncated"] is False


def test_source_and_corpus_hash_tamper_refused(tmp_path):
    path, rows = corpus(tmp_path)
    original_sha = sha(path.read_bytes())
    rows[0]["python_reference_text"] += "\n# tamper"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="corpus SHA-256"):
        analyze(path, expected_sha256=original_sha)
    with pytest.raises(ValueError, match="reference identity"):
        analyze(path, expected_sha256=sha(path.read_bytes()))


def test_duplicate_id_and_symlink_refused(tmp_path):
    path, rows = corpus(tmp_path)
    rows[1]["upstream_id"] = rows[0]["upstream_id"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="reference identity"):
        analyze(path, expected_sha256=sha(path.read_bytes()))
    symlink = tmp_path / "alias.jsonl"
    symlink.symlink_to(path)
    with pytest.raises(ValueError, match="symlinked"):
        analyze(symlink, expected_sha256=sha(path.read_bytes()))


def test_parse_errors_marked_not_silently_classified(tmp_path):
    path, rows = corpus(tmp_path)
    source = "def forward(: this is not Python"
    rows[-1]["python_reference_text"] = source
    rows[-1]["source_reference_sha256"] = sha(source.encode())
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = analyze(path, expected_sha256=sha(path.read_bytes()))
    assert report["n_records"] == 4
    assert report["parse_failures"] == [
        {"task_id": "drkernel:400", "split": "train", "error_type": "SyntaxError"}]


def test_default_pins_original_provenance_not_synthetic(tmp_path):
    path, _ = corpus(tmp_path)
    with pytest.raises(ValueError, match="corpus SHA-256"):
        analyze(path)
    output = tmp_path / "diagnostic.json"
    output.write_text("no-overwrite")
    with pytest.raises(SystemExit):
        main(["--references", str(path), "--output", str(output)])
    assert output.read_text() == "no-overwrite"
