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

from training.v47_generation_ab import (
    MARKER, dataset_rows, digest, schedule,
)
from training.v47_generation_ab_analysis import analyze

SELECTION_SCHEMA = "pynova_dataset_ab_feasibility_selection_v1"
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


def prepare(run: Path, dataset: Path, selection: Path, output: Path):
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
    if (chosen.get("schema_version") != SELECTION_SCHEMA
            or chosen.get("selection_owner") != "Dataset"
            or chosen.get("evaluation_role") != "development_feasibility"
            or chosen.get("run_input_sha256") != source_hashes):
        raise ValueError("Selection ownership, role or frozen run hashes differ")
    selected = chosen.get("pairs")
    if (not isinstance(selected, list) or len(selected) != 4
            or any(not isinstance(x, dict) for x in selected)):
        raise ValueError("Require four existing Dataset-selected task pairs")
    bins = [x.get("prompt_length_quartile") for x in selected]
    ids = [x.get("task_id") for x in selected]
    if (sorted(bins) != [0, 1, 2, 3]
            or any(not isinstance(x, str) or not x for x in ids)
            or len(set(ids)) != 4):
        raise ValueError("Selection needs one distinct task per quartile")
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
    audited_by_id = {x["task_id"]: x for x in rows}
    files = {}
    out_records = []
    for item in selected:
        task_id = item["task_id"]
        original = audited_by_id.get(task_id)
        arms = grouped.get(task_id)
        if (original is None or arms is None or set(arms) != {"A", "B"}
                or original["reference_sha256"] != item.get("reference_sha256")
                or arms["A"]["bin"] != item["prompt_length_quartile"]):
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
        "selection_owner": "Dataset",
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
                   help="Existing Dataset-owned, frozen four-pair manifest")
    p.add_argument("--output", type=Path, required=True,
                   help="A NEW directory outside source run/dataset")
    args = p.parse_args(argv)
    result = prepare(args.run, args.dataset, args.selection, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
