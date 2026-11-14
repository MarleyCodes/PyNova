"""Strict read-only intake of an already frozen, four-pair A/B verification pilot.

No selection, inference, candidate imports, code execution or GPU work.
Original generated responses and upstream references remain untrusted text.
The review bundle is an inert local artifact, NEVER an approved candidate.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

MODEL = "hkust-nlp/drkernel-8b"
REVISION = "990fe42cd4970686b50d9e84f25043270618ed7f"
SELECTION_SEED = 2026111401
GENERATOR_SEED = 20261114
PAIRS = 256
EXPECTED_INPUT_HASHES = {
    "manifest.json": "d11dabe08e0613b95a2b0f98c3cbbab0d63ccfd62de979ee5bee9c77ac97ebc7",
    "results.jsonl": "e61c79cdb7c4f56f898135ed7bc7b58a99b89cb1f6336afc47fb70351b5e53f6",
    "summary.json": "c66c5d49044784aacfcb278c7b8c6616409a70d08be6ae8a566d0abbd2560281",
}
EXPECTED_REFERENCES_SHA256 = "7702d8d5f7f5f3264d5826afaac16f295a1cf5f9d2f890cbd7ea9e034f097839"
STATUSES = frozenset({
    "structural_pass", "token_limit", "missing_unique_ModelNew",
    "missing_forward", "python_syntax_error", "not_complete_python",
    "empty", "context_overflow", "runtime_error",
})
FENCE = re.compile(r"(?ms)^ {0,3}`{3,}(?:python|python3|py)?[ \t]*\n(.*?)^ {0,3}`{3,}[ \t]*$")
KEY = re.compile(r"(\d{4})-(A|B)\Z")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_file(path: Path, maximum: int = 128 * 1024 * 1024) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("Missing, symlinked or oversized input: " + str(path))
    return path.read_bytes()


def require(condition, reason: str):
    if not condition:
        raise ValueError(reason)


def modelnew_code(raw: str):
    """Same extraction *decision rules* for both arms. No code is rewritten.

    Only accept exactly one top-level ModelNew with forward. Raw Python is
    preferred; a single full Python fenced block is permitted ONLY if raw text
    fails Python parsing, matching the recorded v47 structural check.
    """
    if not raw.strip():
        return None, "empty"
    try:
        tree = ast.parse(raw)
        code, method = raw, "raw"
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        blocks = FENCE.findall(raw)
        if len(blocks) != 1:
            return None, "not_complete_python"
        code, method = blocks[0], "one_fenced_python_block"
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None, "python_syntax_error"
    classes = [node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "ModelNew"]
    if len(classes) != 1:
        return None, "missing_unique_ModelNew"
    if not any(isinstance(node, ast.FunctionDef) and node.name == "forward"
               for node in classes[0].body):
        return None, "missing_forward"
    return code, method


def inspect(selection: Path, experiment: Path, references: Path,
            expected_input_hashes=EXPECTED_INPUT_HASHES,
            expected_references_sha=EXPECTED_REFERENCES_SHA256):
    """Validate selection, all 512 responses, and source identities. Never write."""
    selection = Path(selection)
    experiment = Path(experiment)
    references = Path(references)
    raw_selection = check_file(selection, 512 * 1024)
    chosen = json.loads(raw_selection)
    require(chosen.get("seed") == SELECTION_SEED, "Frozen four-pair seed mismatch")
    require(chosen.get("training_eligible") is False, "Selection wrongly permits training")
    require(Path(chosen.get("experiment", "")) == experiment, "Selection experiment path mismatch")
    selected = chosen.get("pairs")
    require(isinstance(selected, list) and len(selected) == 4, "Expected exactly 4 frozen selected pairs")

    actual_hashes = {}
    for name, expected in expected_input_hashes.items():
        path = experiment / name
        actual_hashes[name] = sha(check_file(path, 12 * 1024 * 1024))
        require(actual_hashes[name] == expected, "Original experiment hash mismatch: " + name)

    manifest = json.loads(check_file(experiment / "manifest.json"))
    require(manifest.get("version") == "v47_generation_ab_v1", "Unexpected generator version")
    require(manifest.get("model") == MODEL and manifest.get("revision") == REVISION,
            "Generator model pin differs")
    require(manifest.get("pairs") == PAIRS and manifest.get("seed") == GENERATOR_SEED,
            "Generator sampling declaration differs")
    summary = json.loads(check_file(experiment / "summary.json"))
    require(summary.get("generated") == 2 * PAIRS and summary.get("planned") == 2 * PAIRS,
            "Original experiment incomplete")
    require(summary.get("training_eligible") is False
            and summary.get("verified_correctness") is False,
            "Original summary misrepresented verification")

    rows = {}
    by_index = defaultdict(dict)
    for line in check_file(experiment / "results.jsonl", 12 * 1024 * 1024).splitlines():
        item = json.loads(line)
        key = item.get("key")
        match = KEY.fullmatch(key or "")
        require(match is not None and key not in rows, "Malformed or duplicated generation key")
        index = int(match.group(1))
        arm = match.group(2)
        require(index < PAIRS and item.get("arm") == arm
                and item.get("bin") in (0, 1, 2, 3)
                and item.get("status") in STATUSES
                and item.get("candidate_executed") is False
                and item.get("training_eligible") is False, "Invalid original generation record")
        source_path = experiment / "responses" / (key + ".txt")
        raw = check_file(source_path, 2 * 1024 * 1024)
        require(sha(raw) == item.get("response_sha256"),
                "Response hash mismatch: " + key)
        if by_index[index]:
            first = next(iter(by_index[index].values()))
            require((item.get("task_id"), item.get("bin"), item.get("reference_sha256"))
                    == (first.get("task_id"), first.get("bin"), first.get("reference_sha256")),
                    "A/B pair does not share source")
        rows[key] = item
        by_index[index][arm] = item
    require(len(rows) == 2 * PAIRS and len(by_index) == PAIRS
            and all(set(pair) == {"A", "B"} for pair in by_index.values()),
            "Original experiment has incomplete/extra pairs")
    response_entries = list((experiment / "responses").iterdir())
    require(all(p.is_file() and not p.is_symlink() for p in response_entries),
            "Nonregular or symlinked response entry")
    actual_responses = {p.name for p in response_entries}
    require(actual_responses == {key + ".txt" for key in rows},
            "Orphan or missing responses")

    # Recover the exact *declared* selector, not a new random sample.
    bins = defaultdict(list)
    for index, pair in by_index.items():
        bins[pair["A"]["bin"]].append(index)
    rng = random.Random(SELECTION_SEED)
    expected_indexes = [rng.choice(sorted(bins[b])) for b in range(4)]
    actual_indexes = [x.get("pair_index") for x in selected]
    require(actual_indexes == expected_indexes, "Frozen selection differs from seeded choice")
    require([x.get("quartile") for x in selected] == [0, 1, 2, 3],
            "Expected fixed one-per-quartile pilot")

    ref_bytes = check_file(references, 128 * 1024 * 1024)
    require(sha(ref_bytes) == expected_references_sha, "Recovered reference corpus SHA mismatch")
    selected_ids = {x.get("task_id") for x in selected}
    require(len(selected_ids) == 4, "Duplicate selected task ID")
    sources = {}
    for line in ref_bytes.splitlines():
        row = json.loads(line)
        uid = row.get("upstream_id")
        if uid not in selected_ids:
            continue
        require(uid not in sources, "Duplicate reference upstream ID")
        src = row.get("python_reference_text")
        require(isinstance(src, str) and row.get("split") == "train"
                and sha(src.encode()) == row.get("source_reference_sha256"),
                "Selected reference source identity/split mismatch")
        sources[uid] = row
    require(set(sources) == selected_ids, "Selected references missing")

    review = []
    for item, index in zip(selected, expected_indexes):
        pair = by_index[index]
        uid = pair["A"]["task_id"]
        require(item.get("task_id") == uid
                and item.get("reference_sha256") == sources[uid]["source_reference_sha256"],
                "Selected task reference mismatch")
        reference = sources[uid]["python_reference_text"]
        arm_records = {}
        for arm in ("A", "B"):
            metadata = pair[arm]
            claimed = item.get(arm)
            require(isinstance(claimed, dict)
                    and all(claimed.get(key) == metadata.get(key)
                            for key in ("key", "status", "response_sha256")),
                    "Frozen selection A/B status/hash mismatch")
            raw = check_file(experiment / "responses" / (metadata["key"] + ".txt"), 2 * 1024 * 1024)
            code, extraction = modelnew_code(raw.decode("utf-8"))
            # The generator can override its structural parser for token_limit
            # but cannot call a nonparseable response a structural pass.
            if metadata["status"] == "structural_pass":
                require(code is not None, "Original structural status inconsistent with source")
            valid_delivery = metadata["status"] == "structural_pass" and code is not None
            arm_records[arm] = dict(key=metadata["key"],
                response_sha256=metadata["response_sha256"],
                response_bytes=len(raw), reported_status=metadata["status"],
                extraction=extraction,
                extracted_source_sha256=sha(code.encode()) if valid_delivery else None,
                delivery="awaiting_manual_source_review" if valid_delivery else "delivery_failure",
                numerical_correctness="not_tested", performance="not_tested",
                candidate_executed=False, training_eligible=False,
                raw_text=raw.decode("utf-8"))
        review.append(dict(pair_index=index, quartile=item["quartile"],
            task_id=uid, task_group_id=sources[uid].get("task_group_id"),
            reference_sha256=item["reference_sha256"],
            reference_source=reference, arms=arm_records,
            contract_status="awaiting_independent_specification",
            contract_sha256=None, harness_sha256=None, image_id=None,
            supported_domain=None, execution_status="not_attempted",
            exclusion_reason=None, failure_category=None))

    counts = Counter(arm["delivery"] for entry in review for arm in entry["arms"].values())
    return dict(version="pynova_ab_gpu_intake_v1",
        original_run=str(experiment), frozen_selection=str(selection),
        selection_sha256=sha(raw_selection), seed=SELECTION_SEED,
        generator_model=MODEL, generator_revision=REVISION,
        original_files_sha256=actual_hashes,
        reference_corpus_sha256=sha(ref_bytes),
        scope="four-pair evaluator feasibility / failure diagnosis, not population estimate",
        denominator_selected_tasks=4, denominator_generated_arms=8,
        counts=dict(sorted(counts.items())),
        raw_code_executed=False, output_for_training=False,
        records=review)


def concise(full):
    """Never dump source text into a terminal summary."""
    return {k: v for k, v in full.items() if k != "records"} | {
        "records": [
            {k: v for k, v in entry.items() if k not in ("reference_source", "arms")} | {
                "arms": {
                    arm: {k: v for k, v in record.items() if k != "raw_text"}
                    for arm, record in entry["arms"].items()
                }
            }
            for entry in full["records"]
        ]
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True,
                   help="New review receipt JSON; must not already exist")
    args = p.parse_args(argv)
    if args.output.is_symlink() or args.output.exists():
        p.error("Output already exists; preserve immutable review receipts")
    report = inspect(args.selection, args.experiment, args.references)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    receipt = concise(report)
    # No executable Python output; full A/B raw bytes remain at original paths.
    with args.output.open("x", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
