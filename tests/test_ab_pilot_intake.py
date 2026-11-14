"""CPU-only adversarial intake tests; no candidate import or execution."""
from pathlib import Path
import hashlib
import json
import random

import pytest

from autokernel.ab_pilot_intake import (
    MODEL, REVISION, GENERATOR_SEED, SELECTION_SEED, PAIRS, inspect,
    modelnew_code, concise, main, sha,
)

GOOD = ("class ModelNew:\n"
        "    def __init__(self, x=5):\n        self.x = x\n"
        "    def forward(self, x):\n        return x + self.x\n")
WRONG = "x = 1\n"


def fixture(tmp_path):
    run = tmp_path / "experiment"
    (run / "responses").mkdir(parents=True)
    manifest = dict(version="v47_generation_ab_v1", model=MODEL,
                    revision=REVISION, pairs=PAIRS, seed=GENERATOR_SEED)
    (run / "manifest.json").write_text(json.dumps(manifest))
    summary = dict(generated=512, planned=512, verified_correctness=False,
                   training_eligible=False)
    (run / "summary.json").write_text(json.dumps(summary))
    selected_by_bin = []
    rng = random.Random(SELECTION_SEED)
    for b in range(4):
        selected_by_bin.append(rng.choice(list(range(b*64, (b+1)*64))))
    source = ("import torch\n"
              "class Model(torch.nn.Module):\n"
              "    def forward(self, x):\n        return x + 5\n"
              "def get_inputs():\n    return [torch.zeros(3)]\n")
    source_sha = sha(source.encode())
    selected = []
    refs = []
    experiment_rows = []
    for i in range(256):
        b = i // 64
        uid = "drkernel:" + str(i)
        selected_pair = i in selected_by_bin
        for arm in ("A", "B"):
            key = f"{i:04d}-{arm}"
            good = not selected_pair or (b, arm) in ((0, "A"), (1, "A"), (1, "B"), (2, "B"))
            response = GOOD if good else WRONG
            state = "structural_pass" if good else "missing_unique_ModelNew"
            record = dict(key=key, arm=arm, bin=b, task_id=uid,
                          reference_sha256=source_sha, status=state,
                          response_sha256=sha(response.encode()),
                          candidate_executed=False, training_eligible=False)
            experiment_rows.append(record)
            (run / "responses" / (key + ".txt")).write_text(response)
        if selected_pair:
            refs.append(dict(upstream_id=uid, split="train", task_group_id="grp_"+uid,
                             python_reference_text=source,
                             source_reference_sha256=source_sha))
    for b, i in enumerate(selected_by_bin):
        A, B = experiment_rows[2*i:2*i+2]
        selected.append(dict(pair_index=i, quartile=b,
                             task_id=A["task_id"], reference_sha256=source_sha,
                             A={k: A[k] for k in ("key", "status", "response_sha256")},
                             B={k: B[k] for k in ("key", "status", "response_sha256")}))
    (run / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in experiment_rows))
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(dict(experiment=str(run), seed=SELECTION_SEED,
        purpose="independent GPU verification feasibility",
        training_eligible=False, pairs=selected)))
    references = tmp_path / "references.jsonl"
    references.write_text("".join(json.dumps(row) + "\n" for row in refs))
    hashes = {filename: sha((run / filename).read_bytes())
              for filename in ("manifest.json", "results.jsonl", "summary.json")}
    return dict(run=run, selection=selection, references=references,
                hashes=hashes, refs_sha=sha(references.read_bytes()))


def checked(paths):
    return inspect(paths["selection"], paths["run"], paths["references"],
                   paths["hashes"], paths["refs_sha"])


def test_successful_four_pair_intake_preserves_both_outcomes(tmp_path):
    paths = fixture(tmp_path)
    r = checked(paths)
    assert r["denominator_generated_arms"] == 8
    assert r["denominator_selected_tasks"] == 4
    assert len(r["records"]) == 4
    assert r["counts"]["delivery_failure"] == 4
    assert r["counts"]["awaiting_manual_source_review"] == 4
    assert r["raw_code_executed"] is False
    assert r["output_for_training"] is False
    assert [x["quartile"] for x in r["records"]] == [0, 1, 2, 3]
    assert all(x["contract_status"] == "awaiting_independent_specification" for x in r["records"])
    assert all(x["contract_sha256"] is None and x["harness_sha256"] is None for x in r["records"])
    assert all(x["reference_source"].startswith("import torch") for x in r["records"])
    assert all(x["arms"]["A"]["training_eligible"] is False for x in r["records"])
    stripped = concise(r)
    assert "raw_text" not in repr(stripped)
    assert "reference_source" not in repr(stripped)


@pytest.mark.parametrize("tamper", [
    "change_selected_id", "change_selection_order", "change_seed",
    "wrong_selection_response_hash", "wrong_selection_status",
    "wrong_generator_reference_hash", "missing_response_file",
    "orphan_response_file", "symlink_response", "wrong_reference_source",
    "wrong_reference_split", "different_arm_source", "response_hash_mismatch",
    "original_result_hash_mismatch", "invalid_generator_pin",
])
def test_adversarial_input_fails_closed(tmp_path, tamper):
    paths = fixture(tmp_path)
    selection = json.loads(paths["selection"].read_text())
    rows = [json.loads(line) for line in (paths["run"] / "results.jsonl").read_text().splitlines()]
    refs = [json.loads(line) for line in paths["references"].read_text().splitlines()]
    if tamper == "change_selected_id":
        selection["pairs"][0]["task_id"] = "drkernel:99999"
    elif tamper == "change_selection_order":
        selection["pairs"].reverse()
    elif tamper == "change_seed":
        selection["seed"] += 1
    elif tamper == "wrong_selection_response_hash":
        selection["pairs"][0]["A"]["response_sha256"] = "0" * 64
    elif tamper == "wrong_selection_status":
        selection["pairs"][0]["A"]["status"] = "token_limit"
    elif tamper == "wrong_generator_reference_hash":
        selection["pairs"][0]["reference_sha256"] = "0" * 64
    elif tamper == "missing_response_file":
        (paths["run"] / "responses" / "0000-A.txt").unlink()
    elif tamper == "orphan_response_file":
        (paths["run"] / "responses" / "orphan.txt").write_text("garbage")
    elif tamper == "symlink_response":
        f = paths["run"] / "responses" / "0000-A.txt"
        f.unlink()
        f.symlink_to(paths["run"] / "manifest.json")
    elif tamper == "wrong_reference_source":
        refs[0]["python_reference_text"] += "\n# tampered"
    elif tamper == "wrong_reference_split":
        refs[0]["split"] = "validation"
    elif tamper == "different_arm_source":
        rows[0]["reference_sha256"] = "f" * 64
    elif tamper == "response_hash_mismatch":
        (paths["run"] / "responses" / "0000-A.txt").write_text("modified")
    elif tamper == "original_result_hash_mismatch":
        (paths["run"] / "results.jsonl").write_text("malformed")
    elif tamper == "invalid_generator_pin":
        manifest = json.loads((paths["run"] / "manifest.json").read_text())
        manifest["revision"] = "wrong"
        (paths["run"] / "manifest.json").write_text(json.dumps(manifest))
        paths["hashes"]["manifest.json"] = sha((paths["run"] / "manifest.json").read_bytes())
    if tamper.startswith("change_") or tamper.startswith("wrong_selection_") or tamper == "wrong_generator_reference_hash":
        paths["selection"].write_text(json.dumps(selection))
    if tamper == "different_arm_source":
        (paths["run"] / "results.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        paths["hashes"]["results.jsonl"] = sha((paths["run"] / "results.jsonl").read_bytes())
    if tamper in ("wrong_reference_source", "wrong_reference_split"):
        paths["references"].write_text(
            "".join(json.dumps(row) + "\n" for row in refs))
        paths["refs_sha"] = sha(paths["references"].read_bytes())
    with pytest.raises((ValueError, FileNotFoundError)):
        checked(paths)


def test_missing_selection_never_creates_or_reselects(tmp_path):
    paths = fixture(tmp_path)
    paths["selection"].unlink()
    with pytest.raises(ValueError, match="Missing"):
        checked(paths)
    assert not paths["selection"].exists()


def test_symmetric_source_extraction_no_repairs():
    raw, label = modelnew_code(GOOD)
    assert raw == GOOD and label == "raw"
    raw, label = modelnew_code("```python\n" + GOOD + "```\n")
    assert raw == GOOD and label == "one_fenced_python_block"
    for invalid in ("", WRONG, "garbage\n!?\n",
                    "```python\n"+GOOD+"```\n```python\n"+GOOD+"```\n"):
        raw, _ = modelnew_code(invalid)
        assert raw is None


def test_token_limit_even_if_parseable_is_delivery_failure(tmp_path):
    paths = fixture(tmp_path)
    selection = json.loads(paths["selection"].read_text())
    first = selection["pairs"][0]
    key = first["A"]["key"]
    rows = [json.loads(line) for line in (paths["run"] / "results.jsonl").read_text().splitlines()]
    for row in rows:
        if row["key"] == key:
            row["status"] = "token_limit"
    first["A"]["status"] = "token_limit"
    paths["selection"].write_text(json.dumps(selection))
    (paths["run"] / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows))
    paths["hashes"]["results.jsonl"] = sha((paths["run"] / "results.jsonl").read_bytes())
    report = checked(paths)
    assert report["records"][0]["arms"]["A"]["delivery"] == "delivery_failure"
    assert report["records"][0]["arms"]["A"]["extracted_source_sha256"] is None


def test_existing_output_is_never_overwritten(tmp_path):
    paths = fixture(tmp_path)
    result = tmp_path / "receipt.json"
    result.write_text("do-not-overwrite")
    with pytest.raises(SystemExit):
        main(["--selection", str(paths["selection"]), "--experiment", str(paths["run"]),
              "--references", str(paths["references"]), "--output", str(result)])
    assert result.read_text() == "do-not-overwrite"
