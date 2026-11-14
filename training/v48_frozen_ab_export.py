"""Read-only, hash-bound export of Dataset-selected frozen Dr. Kernel A/B text.

Consumes a previously frozen Dataset-owned four-pair selection. Never selects
tasks, imports generated Python, calls a model, invokes an evaluator, or
creates a training/reward label. This is development data, NOT a final test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from collections import defaultdict

from training.v47_generation_ab import (
    MARKER, dataset_rows, digest, schedule,
)
from training.v47_generation_ab_analysis import analyze

# Dataset PR #44 owns this original selector and its local selection.json.
# Its manifest has no schema_version key: do not invent or rewrite its freeze.
SELECTION_SCHEMA = "dataset_pr44_seeded_four_pair_selection"
SELECTION_SEED = 2026111401
EXPECTED_INPUT_HASHES = {
    "manifest.json": "d11dabe08e0613b95a2b0f98c3cbbab0d63ccfd62de979ee5bee9c77ac97ebc7",
    "results.jsonl": "e61c79cdb7c4f56f898135ed7bc7b58a99b89cb1f6336afc47fb70351b5e53f6",
    "summary.json": "c66c5d49044784aacfcb278c7b8c6616409a70d08be6ae8a566d0abbd2560281",
}
EXPORT_SCHEMA = "pynova_frozen_ab_inert_export_v1"
INPUT_FILENAMES = ("manifest.json", "results.jsonl", "summary.json")


def _regular(path: Path) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or symlinked source file: " + str(path))
    return path


def _read_json(path: Path):
    return json.loads(_regular(path).read_text(encoding="utf-8"))


def _input_hashes(run: Path):
    return {name: digest(_regular(run / name).read_bytes())
            for name in INPUT_FILENAMES}


def prepare(run: Path, dataset: Path, selection: Path, output: Path, *,
            expected_run_hashes=EXPECTED_INPUT_HASHES):
    """Validate everything before creating a new immutable export directory."""
    run, dataset, selection, output = map(
        Path, (run, dataset, selection, output)
    )
    if (run.is_symlink() or dataset.is_symlink()
            or not run.is_dir() or not dataset.is_dir()):
        raise ValueError("Run and audited dataset must be real directories")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Output must be a NEW directory with an existing parent")
    if output.resolve().is_relative_to(run.resolve()) or output.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Export must be outside the frozen run and dataset")
    # Existing paired analyzer verifies every original response hash, pair
    # identity, summary count and model pin. No generated source is imported.
    analyzed = analyze(run)
    manifest = _read_json(run / "manifest.json")
    source_hashes = _input_hashes(run)
    chosen = _read_json(selection)
    # Dataset PR #44: do not select or generate a manifest here.
    if source_hashes != expected_run_hashes:
        raise ValueError("Frozen run SHA-256 differs from original experiment")
    if (chosen.get("seed") != SELECTION_SEED
            or chosen.get("training_eligible") is not False
            or not isinstance(chosen.get("experiment"), str)
            or Path(chosen["experiment"]) != run):
        raise ValueError("Dataset selection seed, role or run path mismatch")
    selected = chosen.get("pairs")
    if (not isinstance(selected, list) or len(selected) != 4
            or any(not isinstance(x, dict) for x in selected)):
        raise ValueError("Require exactly four existing Dataset-selected task pairs")
    bins = [x.get("quartile") for x in selected]
    ids = [x.get("task_id") for x in selected]
    if (bins != [0, 1, 2, 3]
            or any(not isinstance(x, str) or not x for x in ids)
            or len(set(ids)) != 4):
        raise ValueError("Dataset selection must contain one distinct pair per quartile")
    rows, audited_dataset_sha = dataset_rows(dataset)
    if audited_dataset_sha != manifest.get("dataset_sha256"):
        raise ValueError("Audited dataset differs from frozen generation run")
    if (analyzed.get("completed_pairs") != manifest.get("pairs")
            or analyzed.get("incomplete_pairs") != 0):
        raise ValueError("Original generation run is incomplete")
    planned = schedule(rows, manifest["pairs"], manifest["seed"])
    plan_by_key = {x["key"]: x for x in planned}
    if len(plan_by_key) != len(planned):
        raise ValueError("Duplicate schedule key")
    records = [json.loads(line) for line in
               _regular(run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    by_key = {r["key"]: r for r in records}
    if len(by_key) != len(planned):
        raise ValueError("Generation rows differ from frozen schedule")
    for task in planned:
        r = by_key.get(task["key"])
        if (r is None or r.get("task_id") != task["task_id"]
                or r.get("arm") != task["arm"] or r.get("bin") != task["bin"]
                or r.get("prompt_sha256") != digest(task["prompt"].encode("utf-8"))
                or r.get("reference_sha256") != task["reference_sha256"]):
            raise ValueError("Frozen schedule/prompt identity mismatch")
    grouped = {}
    for task in planned:
        grouped.setdefault(task["task_id"], {})[task["arm"]] = task
    # Reconstruct Dataset's declared seeded choice to verify the freeze,
    # not to create a new selection. Preserve all original response failures.
    by_index = defaultdict(dict)
    for task in planned:
        index = int(task["key"].split("-")[0])
        by_index[index][task["arm"]] = task
    options = defaultdict(list)
    for index, pair in by_index.items():
        if set(pair) != {"A", "B"} or pair["A"]["bin"] != pair["B"]["bin"]:
            raise ValueError("Original schedule contains an incomplete pair")
        options[pair["A"]["bin"]].append(index)
    rng = random.Random(SELECTION_SEED)
    expected_indexes = [rng.choice(sorted(options[b])) for b in range(4)]
    if [x.get("pair_index") for x in selected] != expected_indexes:
        raise ValueError("Frozen selection differs from Dataset's seeded choice")
    for item, index in zip(selected, expected_indexes):
        for arm in ("A", "B"):
            claim = item.get(arm)
            task = by_index[index][arm]
            row = by_key[task["key"]]
            if (not isinstance(claim, dict)
                    or any(claim.get(field) != row.get(field)
                           for field in ("key", "status", "response_sha256"))):
                raise ValueError("Frozen selection arm identity/status/hash mismatch")
            if item["task_id"] != task["task_id"]:
                raise ValueError("Frozen selection task ID mismatch")
    audited_by_id = {x["task_id"]: x for x in rows}
    files = {}
    out_records = []
    for item in selected:
        task_id = item["task_id"]
        original = audited_by_id.get(task_id)
        arms = grouped.get(task_id)
        if (original is None or arms is None or set(arms) != {"A", "B"}
                or original["reference_sha256"] != item.get("reference_sha256")
                or arms["A"]["bin"] != item["quartile"]):
            raise ValueError("Selected task not in original paired run")
        prompt = original["prompt"]
        if prompt.count(MARKER) != 1:
            raise ValueError("Reference delimiter ambiguity")
        reference = prompt.split(MARKER, 1)[1].encode("utf-8")
        if digest(reference) != original["reference_sha256"]:
            raise ValueError("Source reference bytes differ from upstream SHA")
        stem = digest(task_id.encode("utf-8"))[:24]
        reference_path = "references/" + stem + ".txt"
        files[reference_path] = reference
        for arm in ("A", "B"):
            task = arms[arm]
            record = by_key[task["key"]]
            response = _regular(run / "responses" /
                                (task["key"] + ".txt")).read_bytes()
            if digest(response) != record["response_sha256"]:
                raise ValueError("Original response bytes changed")
            prompt_bytes = task["prompt"].encode("utf-8")
            response_path = "responses/" + task["key"] + ".txt"
            prompt_path = "prompts/" + task["key"] + ".txt"
            files[response_path] = response
            files[prompt_path] = prompt_bytes
            out_records.append({
                "task_id": task_id, "task_group_id": original["task_group_id"],
                "evaluation_role": "development_feasibility",
                "training_eligible": False, "verified_correctness": False,
                "execution_rl_reward": None, "candidate_executed": False,
                "arm": arm, "original_pair_key": task["key"],
                "prompt_length_quartile": task["bin"],
                "reference_sha256": digest(reference),
                "prompt_sha256": digest(prompt_bytes),
                "response_sha256": digest(response),
                "reference_file": reference_path, "prompt_file": prompt_path,
                "response_file": response_path,
                "structural_status": record["status"],
                "finish_reason": record["finish"],
                "prompt_tokens": record["prompt_tokens"],
                "generated_tokens": record["generated_tokens"],
                "model": manifest["model"], "model_revision": manifest["revision"],
                "experiment_version": manifest["version"],
                "decode": "greedy_do_sample_false",
                "max_new_tokens": manifest["max_new_tokens"],
                "max_context": manifest["max_context"],
                "experiment_seed": manifest["seed"],
                "dataset_sha256": audited_dataset_sha,
                "selection_sha256": digest(_regular(selection).read_bytes()),
            })
    records_bytes = "".join(json.dumps(r, sort_keys=True) + "\n"
                            for r in out_records).encode("utf-8")
    files["selected_generations.jsonl"] = records_bytes
    report = {
        "schema_version": EXPORT_SCHEMA, "status": "inert_development_export_only",
        "selection_schema": SELECTION_SCHEMA,
        "selection_owner": "Dataset_PR44",
        "dataset_selection_seed": SELECTION_SEED,
        "selection_sha256": digest(_regular(selection).read_bytes()),
        "source_run_input_sha256": source_hashes,
        "audited_dataset_sha256": audited_dataset_sha,
        "model": manifest["model"], "model_revision": manifest["revision"],
        "pairs": len(selected), "generations": len(out_records),
        "files_sha256": {name: digest(raw) for name, raw in sorted(files.items())},
        "training_eligible": False, "verified_correctness": False,
        "execution_rl_reward": None, "final_generalization_evidence": False,
    }
    # Create no files before all source and selection validation succeeds.
    output.mkdir(parents=False, exist_ok=False)
    for name, raw in sorted(files.items()):
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as handle:
            handle.write(raw)
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True,
                   help="Existing Dataset PR #44 original frozen selection.json")
    p.add_argument("--output", type=Path, required=True,
                   help="A NEW directory outside source run/dataset")
    args = p.parse_args(argv)
    result = prepare(args.run, args.dataset, args.selection, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
