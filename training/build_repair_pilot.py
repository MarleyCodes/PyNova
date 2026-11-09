"""Build a training-only pilot with verified implementation and repair contexts."""
import hashlib
import json
from pathlib import Path

from autokernel.approval import inspect, verify
from autokernel.iterate import load_parent
from autokernel.ollama import task_prompt

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "datasets/v09/assisted_pilot/sft_train.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    output = ROOT / "datasets/v09/repair_pilot"
    output.mkdir(exist_ok=True)
    repairs = []
    for row in rows:
        metadata = row["metadata"]
        from autokernel.task_catalog import BY_ID, RESERVED_RL_HOLDOUT
        if (metadata["split"] != "train" or
                metadata["task_id"] not in BY_ID or
                BY_ID[metadata["task_id"]].split != "train" or
                metadata["task_id"] in RESERVED_RL_HOLDOUT):
            raise ValueError("Validation/test/reserved holdout task found in training")
        run = ROOT / "autokernel_runs" / metadata["run_id"]
        details, result, _ = load_parent(run)
        if result["status"] != "evaluated" or details["sha256"] != metadata["source_sha256"]:
            raise ValueError("Curated target lacks matching successful evaluation")
        if hashlib.sha256(row["messages"][-1]["content"].encode()).hexdigest() != details["sha256"]:
            raise ValueError("Curated source differs from reviewed source")
        lineage_file = run / "lineage.json"
        if not lineage_file.exists():
            continue
        lineage = json.loads(lineage_file.read_text())
        parent = ROOT / "autokernel_runs" / lineage["parent_run_id"]
        prior, failure, _ = load_parent(parent)
        if (failure["status"] != "correctness_failed" or
                prior["sha256"] != lineage["parent_sha256"] or
                prior["request"]["task_id"] != metadata["task_id"]):
            continue
        feedback = failure["correctness"]
        prompt = (
            task_prompt(metadata["task_id"]) +
            "\nRepair the following candidate using its recorded evaluation failure. "
            "Return complete corrected Python source only.\n"
            f"Failed case: {feedback['failed_case']}\nError: {feedback['error']}\n"
            f"Previous source:\n{prior['source']}"
        )
        repairs.append({
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": details["source"]}],
            "metadata": {**metadata, "example_type": "verified_repair",
                         "parent_run_id": parent.name, "parent_sha256": prior["sha256"],
                         "prompt_provenance": "constructed_from_task_source_and_recorded_failure",
                         "target_assistance": "Assistant guidance contributed to target creation"},
        })
    records = [{**row, "metadata": {**row["metadata"], "example_type": "implementation"}} for row in rows] + repairs
    raw = "".join(json.dumps(row, allow_nan=False) + "\n" for row in records)
    destination = output / "sft_train.jsonl"
    if destination.exists():
        raise FileExistsError("Use a new dataset version rather than replacing this pilot")
    destination.write_text(raw)
    report = {"implementation_examples": len(rows), "repair_examples": len(repairs),
              "total_examples": len(records), "unique_tasks": len({r["metadata"]["task_id"] for r in records}),
              "dataset_sha256": hashlib.sha256(raw.encode()).hexdigest(),
              "note": "Repair targets overlap implementation targets intentionally; these are additional contexts, not independent solutions."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
