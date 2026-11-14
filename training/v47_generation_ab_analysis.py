"""Paired, read-only analysis of generation-only Dr. Kernel A/B evidence.

Never imports or executes generated code; never creates positives/rewards.
Verifies raw response hashes, experiment manifest, pair identities and summary
counts. Computes exact two-sided paired McNemar/binomial p (descriptive),
and cluster-by-task paired bootstrap intervals. Neither metric establishes
runtime correctness; this is *only* a source-structure proxy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import median


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def exact_mcnemar(a_only, b_only):
    """Exact two-sided binomial tail for discordant paired binary outcomes."""
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, i) for i in range(min(a_only, b_only) + 1))
    return min(1.0, 2.0 * tail / (2 ** discordant))


def bootstrap_delta(pair_rows, *, seed=20261114, rounds=5000):
    """Percent-point B-A interval by resampling whole task-pairs."""
    if not pair_rows:
        return None
    rng = random.Random(seed)
    diffs = [
        int(b["status"] == "structural_pass") - int(a["status"] == "structural_pass")
        for a, b in pair_rows
    ]
    n = len(diffs)
    results = sorted(
        100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(rounds)
    )
    return [results[int(rounds * .025)], results[min(rounds - 1, int(rounds * .975))]]


def outcome(pair_rows):
    a_pass = sum(a["status"] == "structural_pass" for a, _ in pair_rows)
    b_pass = sum(b["status"] == "structural_pass" for _, b in pair_rows)
    both = sum(a["status"] == b["status"] == "structural_pass" for a, b in pair_rows)
    a_only = sum(a["status"] == "structural_pass" and b["status"] != "structural_pass"
                 for a, b in pair_rows)
    b_only = sum(b["status"] == "structural_pass" and a["status"] != "structural_pass"
                 for a, b in pair_rows)
    neither = len(pair_rows) - both - a_only - b_only
    n = len(pair_rows)
    if a_pass != both + a_only or b_pass != both + b_only:
        raise AssertionError("Inconsistent paired counts")
    return dict(
        matched_task_pairs=n,
        a_structural_passes=a_pass, b_structural_passes=b_pass,
        a_structural_rate=100 * a_pass / n if n else None,
        b_structural_rate=100 * b_pass / n if n else None,
        difference_percentage_points=100 * (b_pass - a_pass) / n if n else None,
        paired_counts=dict(both=both, a_only=a_only, b_only=b_only, neither=neither),
        exact_mcnemar_two_sided_p=exact_mcnemar(a_only,b_only) if n else None,
        paired_bootstrap_95pct_interval_pp=bootstrap_delta(pair_rows),
    )


def analyze(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected existing nonsymlink output directory")
    manifest_file = root / "manifest.json"
    results_file = root / "results.jsonl"
    summary_file = root / "summary.json"
    for p in (manifest_file,results_file,summary_file):
        if not p.is_file() or p.is_symlink():
            raise ValueError("Missing/symlinked input: "+str(p))
    manifest = json.loads(manifest_file.read_text())
    if (manifest.get("version") != "v47_generation_ab_v1"
            or manifest.get("model") != "hkust-nlp/drkernel-8b"
            or manifest.get("revision") != "990fe42cd4970686b50d9e84f25043270618ed7f"):
        raise ValueError("Unexpected model pin or manifest version")
    max_pairs = manifest.get("pairs")
    if type(max_pairs) is not int or not (4 <= max_pairs <= 2048):
        raise ValueError("Malformed planned pair count")
    groups = defaultdict(dict)
    seen = set()
    rows = []
    with results_file.open(encoding="utf-8") as handle:
        for line_no,line in enumerate(handle,1):
            if not line.strip():
                raise ValueError("Unexpected blank JSONL line")
            item = json.loads(line)
            key = item.get("key")
            pattern = re.fullmatch(r"(\d{4})-(A|B)",key or "")
            if pattern is None or key in seen:
                raise ValueError("Malformed/duplicate pair key: "+str(key))
            index, arm = int(pattern.group(1)), pattern.group(2)
            if (not 0 <= index < max_pairs or item.get("arm") != arm
                    or item.get("candidate_executed") is not False
                    or item.get("training_eligible") is not False):
                raise ValueError("Invalid arm, task index or training claims")
            resp = root/"responses"/(key+".txt")
            if not resp.is_file() or resp.is_symlink():
                raise ValueError("Missing saved response "+key)
            if sha(resp.read_bytes()) != item.get("response_sha256"):
                raise ValueError("Response hash mismatch "+key)
            if item.get("bin") not in (0,1,2,3):
                raise ValueError("Invalid prompt length quartile")
            if item.get("status") not in (
                "structural_pass", "token_limit", "missing_unique_ModelNew",
                "missing_forward", "python_syntax_error", "not_complete_python",
                "empty", "context_overflow", "runtime_error"
            ):
                raise ValueError("Unexpected structural-status code")
            seen.add(key)
            if groups[index]:
                exemplar = next(iter(groups[index].values()))
                if (item.get("task_id") != exemplar["task_id"]
                        or item["bin"] != exemplar["bin"]
                        or item.get("reference_sha256") != exemplar.get("reference_sha256")):
                    raise ValueError("Paired arms refer to different sources")
            groups[index][arm] = item
            rows.append(item)
    for response in (root/"responses").glob("*.txt"):
        if response.stem not in seen:
            raise ValueError("Orphan raw response: "+str(response))
    saved_summary = json.loads(summary_file.read_text())
    if (saved_summary.get("generated") != len(rows)
            or saved_summary.get("planned") != max_pairs * 2
            or saved_summary.get("verified_correctness") is not False
            or saved_summary.get("training_eligible") is not False
            or saved_summary.get("execution_rl_reward") is not None):
        raise ValueError("Reported summary incompatible with raw input")
    for arm in ("A","B"):
        original = saved_summary.get("by_arm",{}).get(arm,{})
        found = [r for r in rows if r["arm"] == arm]
        if (original.get("count") != len(found)
                or original.get("statuses") != dict(Counter(r["status"] for r in found))
                or original.get("finish_reasons") != dict(Counter(r["finish"] for r in found))):
            raise ValueError("Summary aggregate mismatch for arm "+arm)
    complete = [(p["A"],p["B"]) for i,p in sorted(groups.items())
                if "A" in p and "B" in p]
    stratified = {str(bin_id):outcome([(a,b) for a,b in complete
                                      if a["bin"]==bin_id]) for bin_id in range(4)}
    first_groups = {"A_first":[], "B_first":[]}
    # The raw log is chronological; first appearance of a pair determines order.
    order = {}
    for item in rows:
        index = int(item["key"].split("-")[0])
        order.setdefault(index, item["arm"])
    for index,p in groups.items():
        if "A" in p and "B" in p:
            first_groups[order[index]+"_first"].append((p["A"],p["B"]))
    result = dict(
        status="generation_structure_only_no_execution",
        input_sha256={p.name:sha(p.read_bytes()) for p in
                      (manifest_file,results_file,summary_file)},
        model=manifest["model"],revision=manifest["revision"],
        planned_pairs=max_pairs, completed_generations=len(rows),
        completed_pairs=len(complete),
        incomplete_pairs=max_pairs-len(complete),
        overall=outcome(complete), by_prompt_length_quartile=stratified,
        by_arm_order={key:outcome(rows) for key,rows in first_groups.items()},
        category_counts={arm:dict(Counter(x["status"] for x in rows
                                          if x["arm"]==arm)) for arm in ("A","B")},
        training_eligible=False, verified_correctness=False,
        execution_rl_reward=None,
        limitations=[
            "Structural AST ModelNew pass is not GPU runtime correctness",
            "Bootstrap treats task groups as units but not necessarily representative",
            "Exact McNemar test assumes exchangeable sampled tasks; exploratory p-value",
            "Matched arms share one GPU/session, not independent hardware replications",
            "No semantic equivalence or training-positive labeling",
        ],
    )
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True,
                   help="New JSON analysis output path; never overwrite")
    a=p.parse_args(argv)
    report=analyze(a.run)
    if a.output.is_symlink():
        raise ValueError("Refusing symlink output")
    with a.output.open("x",encoding="utf-8") as handle:
        json.dump(report,handle,indent=2)
        handle.write("\n")
    print(json.dumps(report,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
