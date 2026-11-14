"""Publishable, byte-preserving review export for the *frozen* A/B feasibility pilot.

Inputs are original WSL-local experimental text. This tool performs the existing
strict intake again before copying ONLY four references and eight raw responses
into a newly created inert Git directory. It never imports or executes code,
modifies originals, creates approvals, or assigns correctness/reward labels.

The output is designed for HUMAN review through a PRIVATE GitHub repository.
Do not expose the generated files in a public repository without source review.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ab_pilot_intake import check_file, concise, inspect, require, sha


# Pinned from the operator-verified 2026-11-14 first materialization.
# Prevents accidental publication of a new/different selection.
PINNED_SELECTION_SHA256 = (
    "7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9"
)


def export(selection, experiment, references, receipt, output,
           expected_selection_sha=PINNED_SELECTION_SHA256):
    """Verify identities before writing a new, never-overwritten directory.

    Test-only callers can supply a synthetic selection SHA. The CLI always
    requires the real pinned SHA. All bytes preserved; no source rewriting.
    """
    selection, experiment, references, receipt, output = map(
        Path, (selection, experiment, references, receipt, output))
    require(not output.exists() and not output.is_symlink(),
            "Review export directory already exists; refusing overwrite")
    require(sha(check_file(selection, 512 * 1024)) == expected_selection_sha,
            "Selection SHA changed from the frozen original")
    full = inspect(selection, experiment, references)
    verified_receipt = concise(full)
    raw_receipt = check_file(receipt, 1024 * 1024)
    require(json.loads(raw_receipt) == verified_receipt,
            "Existing intake receipt differs from independently revalidated evidence")
    require(verified_receipt["selection_sha256"] == expected_selection_sha,
            "Selection identity differs from pinned input")

    # Allocate filenames from verified task keys, never from arbitrary input
    # strings. References and responses are inert .txt files.
    evidence = []
    copies = [
        ("selection.json", check_file(selection, 512 * 1024)),
        ("intake-receipt-v1.json", raw_receipt),
    ]
    for task in full["records"]:
        uid = task["task_id"]
        require(uid.startswith("drkernel:") and uid[9:].isdigit(),
                "Noncanonical reference task ID")
        reference_filename = "reference-" + uid.replace(":", "-") + ".txt"
        reference_blob = task["reference_source"].encode("utf-8")
        require(sha(reference_blob) == task["reference_sha256"],
                "Reference source hash changed after intake")
        copies.append((reference_filename, reference_blob))
        arms = {}
        for arm in ("A", "B"):
            metadata = task["arms"][arm]
            key = metadata["key"]
            require(key == f"{task['pair_index']:04d}-{arm}",
                    "Response pair key mismatch")
            filename = "response-" + key + ".txt"
            blob = check_file(experiment / "responses" / (key + ".txt"),
                              2 * 1024 * 1024)
            require(sha(blob) == metadata["response_sha256"],
                    "Original response hash changed after intake")
            copies.append((filename, blob))
            arms[arm] = {
                "raw_file": filename,
                "raw_sha256": sha(blob),
                "reported_structural_status": metadata["reported_status"],
                "extracted_source_sha256": metadata["extracted_source_sha256"],
                "delivery": metadata["delivery"],
                "candidate_executed": False,
                "gpu_correctness": "not_tested",
                "optimization_positive_eligible": False,
            }
        evidence.append({
            "task_id": uid,
            "task_group_id": task["task_group_id"],
            "quartile": task["quartile"],
            "pair_index": task["pair_index"],
            "reference_file": reference_filename,
            "reference_sha256": sha(reference_blob),
            "contract_status": "awaiting_independent_specification",
            "arms": arms,
        })

    require(len(evidence) == 4 and len(copies) == 14,
            "Review export must contain exactly four references and eight responses")
    names = [name for name, _ in copies]
    require(len(names) == len(set(names)), "Duplicate export filenames")
    files = {name: {"bytes": len(blob), "sha256": sha(blob)}
             for name, blob in copies}
    manifest = {
        "version": "pynova_ab_source_review_export_v1",
        "purpose": "inert, immutable GitHub source review of frozen four-pair pilot",
        "source": "original local WSL experiment; not an independent GPU reproduction",
        "selection_sha256": expected_selection_sha,
        "intake_receipt_sha256": sha(raw_receipt),
        "original_files_sha256": full["original_files_sha256"],
        "reference_corpus_sha256": full["reference_corpus_sha256"],
        "model": full["generator_model"],
        "model_revision": full["generator_revision"],
        "seed": full["seed"],
        "n_selected_tasks": 4,
        "n_generated_responses": 8,
        "structural_counts": full["counts"],
        "trust": {
            "raw_references_and_model_responses": "UNTRUSTED TEXT; NEVER IMPORT OR EXECUTE",
            "contracts_frozen": False,
            "candidate_gpu_execution": False,
            "correctness_evidence": False,
            "training_eligible": False,
        },
        "files": files,
        "tasks": evidence,
    }
    # All validation and bytes are in memory before output creation.
    output.mkdir(parents=True, exist_ok=False)
    for name, blob in copies:
        with (output / name).open("xb") as f:
            f.write(blob)
    with (output / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write("\n")
    # Avoid Git text/line-ending normalization when the raw response SHA-256
    # is part of the frozen scientific identity.
    (output / ".gitattributes").write_bytes(b"* -text\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory in PRIVATE repository; no overwrites")
    args = parser.parse_args(argv)
    manifest = export(args.selection, args.experiment, args.references,
                      args.receipt, args.output)
    print(json.dumps({
        "status": "exported_inert_sources",
        "output": str(args.output),
        "selection_sha256": manifest["selection_sha256"],
        "n_selected_tasks": manifest["n_selected_tasks"],
        "n_generated_responses": manifest["n_generated_responses"],
        "files_exported_including_manifest": len(manifest["files"]) + 2,
        "tasks": [
            {"task_id": x["task_id"],
             "A": x["arms"]["A"]["reported_structural_status"],
             "B": x["arms"]["B"]["reported_structural_status"]}
            for x in manifest["tasks"]
        ],
        "candidate_executed": False,
        "training_eligible": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
