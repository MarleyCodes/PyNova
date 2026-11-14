"""CPU-only tests for Dataset-owned four-pair export; never execute source."""
import json
import random

import pytest

from training.v47_generation_ab import (
    MARKER, MODEL, REVISION, digest, schedule, summary,
)
from training.v48_frozen_ab_export import prepare, _input_hashes, SELECTION_SEED


def fixture(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    rows = []
    for i in range(16):
        source = (
            "import torch\n"
            "class Model(torch.nn.Module):\n"
            "    def forward(self, x):\n"
            "        return x\n" + ("# inert source\n" * (i + 1))
        )
        rows.append({
            "task_id": f"drkernel:{i}",
            "task_group_id": f"group:{i}",
            "split": "train",
            "prompt": "Optimise while preserving semantics.\n" + MARKER + source,
            "reference_sha256": digest(source.encode()),
            "eligible_for_sft": False,
            "supervised_target_available": False,
            "candidate_code_executed": False,
        })
    data = "".join(json.dumps(x) + "\n" for x in rows).encode()
    (dataset / "drkernel_train_prompts.jsonl").write_bytes(data)
    (dataset / "summary.json").write_text(json.dumps({
        "curated_sft_examples": 0,
        "files_sha256": {"drkernel_train_prompts.jsonl": digest(data)},
        "drkernel": {"eligible_code_input_prompts": len(rows)},
    }))
    run = tmp_path / "run"
    (run / "responses").mkdir(parents=True)
    manifest = {
        "version": "v47_generation_ab_v1",
        "model": MODEL,
        "revision": REVISION,
        "dataset_sha256": digest(data),
        "pairs": 4,
        "seed": 20261114,
        "max_new_tokens": 2048,
        "max_context": 8192,
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    scheduled = schedule(rows, 4, 20261114)
    entries = []
    for task in scheduled:
        # Deliberately inert text, regardless of whether it looks executable.
        response = ("import os\n" + task["key"]).encode()
        (run / "responses" / (task["key"] + ".txt")).write_bytes(response)
        entries.append({
            "key": task["key"], "task_id": task["task_id"],
            "arm": task["arm"], "bin": task["bin"],
            "reference_sha256": task["reference_sha256"],
            "prompt_sha256": digest(task["prompt"].encode()),
            "response_sha256": digest(response),
            "status": "structural_pass", "finish": "eos",
            "prompt_tokens": 60, "generated_tokens": 20,
            "candidate_executed": False, "training_eligible": False,
        })
    (run / "results.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in entries)
    )
    (run / "summary.json").write_text(json.dumps(summary(entries, 8)))
    pairs_by_index = {}
    for task in scheduled:
        index = int(task["key"].split("-")[0])
        pairs_by_index.setdefault(index, {})[task["arm"]] = task
    rng = random.Random(SELECTION_SEED)
    selected = []
    for quartile in range(4):
        index = rng.choice(sorted(
            i for i, pair in pairs_by_index.items() if pair["A"]["bin"] == quartile
        ))
        pair = pairs_by_index[index]
        claims = {}
        for arm in ("A", "B"):
            original = next(x for x in entries if x["key"] == pair[arm]["key"])
            claims[arm] = {k: original[k] for k in
                           ("key", "status", "response_sha256")}
        selected.append({
            "pair_index": index, "quartile": quartile,
            "task_id": pair["A"]["task_id"],
            "reference_sha256": pair["A"]["reference_sha256"],
            "A": claims["A"], "B": claims["B"],
        })
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "experiment": str(run),
        "seed": SELECTION_SEED,
        "purpose": "independent GPU verification feasibility",
        "training_eligible": False,
        "pairs": selected,
    }))
    return run, dataset, selection, entries


def prepared(run, dataset, selection, output):
    # Synthetic 4-pair unit fixture overrides the pinned *real* 256-pair SHA.
    return prepare(run, dataset, selection, output,
                   expected_run_hashes=_input_hashes(run))


def test_export_exact_original_bytes_and_inert_labels(tmp_path):
    run, dataset, selection, entries = fixture(tmp_path)
    dest = tmp_path / "export"
    report = prepared(run, dataset, selection, dest)
    assert report["pairs"] == 4 and report["generations"] == 8
    assert report["training_eligible"] is False
    assert report["final_generalization_evidence"] is False
    exported = [json.loads(x) for x in
                (dest / "selected_generations.jsonl").read_text().splitlines()]
    assert len(exported) == 8
    assert {x["prompt_length_quartile"] for x in exported} == {0, 1, 2, 3}
    for x in exported:
        original = next(r for r in entries if r["key"] == x["original_pair_key"])
        raw = (dest / x["response_file"]).read_bytes()
        assert raw == (run / "responses" / (original["key"] + ".txt")).read_bytes()
        assert digest(raw) == original["response_sha256"]
        assert digest((dest / x["prompt_file"]).read_bytes()) == x["prompt_sha256"]
        assert digest((dest / x["reference_file"]).read_bytes()) == x["reference_sha256"]
        assert x["model_revision"] == REVISION
        assert x["training_eligible"] is False
        assert x["execution_rl_reward"] is None
    with pytest.raises(ValueError, match="NEW directory"):
        prepared(run, dataset, selection, dest)


def test_reject_changed_frozen_selection_hash(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    chosen = json.loads(selection.read_text())
    chosen["seed"] += 1
    selection.write_text(json.dumps(chosen))
    with pytest.raises(ValueError, match="selection seed"):
        prepared(run, dataset, selection, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_reject_missing_or_duplicate_quartile_selection(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    chosen = json.loads(selection.read_text())
    chosen["pairs"][0]["quartile"] = 1
    selection.write_text(json.dumps(chosen))
    with pytest.raises(ValueError, match="distinct pair per quartile"):
        prepared(run, dataset, selection, tmp_path / "export")


def test_reject_changed_original_prompt_sha(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    path = run / "results.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()]
    records[0]["prompt_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(x) + "\n" for x in records))
    with pytest.raises(ValueError, match="schedule/prompt identity"):
        prepared(run, dataset, selection, tmp_path / "export")


def test_reject_tampered_response_even_with_old_selection(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    (run / "responses" / "0000-A.txt").write_text("different")
    with pytest.raises(ValueError, match="Response hash mismatch"):
        prepared(run, dataset, selection, tmp_path / "export")


def test_refuse_export_inside_generation_run(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="outside the frozen run"):
        prepared(run, dataset, selection, run / "export")


def test_missing_dataset_owned_selection_fails_closed(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="Missing or symlinked"):
        prepare(run, dataset, tmp_path / "not_frozen.json", tmp_path / "export")


def test_reject_changed_frozen_pair_index(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    chosen = json.loads(selection.read_text())
    chosen["pairs"][0]["pair_index"] += 1
    selection.write_text(json.dumps(chosen))
    with pytest.raises(ValueError, match="seeded choice"):
        prepared(run, dataset, selection, tmp_path / "export")


def test_reject_changed_claimed_arm_status(tmp_path):
    run, dataset, selection, _ = fixture(tmp_path)
    chosen = json.loads(selection.read_text())
    chosen["pairs"][0]["A"]["status"] = "token_limit"
    selection.write_text(json.dumps(chosen))
    with pytest.raises(ValueError, match="arm identity/status/hash"):
        prepared(run, dataset, selection, tmp_path / "export")
