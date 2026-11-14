"""Read-only consistency audit of immutable trusted-oracle v1/v2 evidence.

Not a GPU experiment, numerical candidate evaluation, or new model run.
Checks event hashes, manifest hashes, frozen selection/contract identities,
unique fixture IDs and all 47 unchanged event records. Never imports or
executes generated Python.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

SELECTION_SHA = "7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9"
OLD_FAILED_CASE = "5026-05"
OLD_ERROR = ("self.stride(-1) must be 1 to view Half as Byte "
             "(different element sizes), but got 2")


def sha(raw: bytes):
    return hashlib.sha256(raw).hexdigest()


def regular(path: Path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Missing, symlinked or oversized evidence file: " + str(path))
    return path.read_bytes()


def load_run(directory, selection_sha, contract_sha):
    root = Path(directory)
    if root.is_symlink():
        raise ValueError("Evidence directory is symlink")
    manifest_raw = regular(root / "manifest.json")
    events_raw = regular(root / "events.jsonl")
    summary_raw = regular(root / "summary.json")
    manifest = json.loads(manifest_raw)
    summary = json.loads(summary_raw)
    if (manifest.get("version") != "pynova_ab_trusted_oracle_preflight_v1"
            or manifest.get("selection_sha256") != selection_sha
            or manifest.get("contract_sha256") != contract_sha
            or manifest.get("device") != "cuda"
            or manifest.get("raw_untrusted_candidate_executed") is not False
            or manifest.get("model_generation") is not False
            or manifest.get("training_eligible") is not False
            or manifest.get("benchmark_executed") is not False):
        raise ValueError("Unexpected preflight provenance or unsafe execution claim")
    if (summary.get("manifest_sha256") != sha(manifest_raw)
            or summary.get("events_sha256") != sha(events_raw)
            or summary.get("raw_candidate_executed") is not False
            or summary.get("benchmark_executed") is not False
            or summary.get("training_eligible") is not False):
        raise ValueError("Stored manifest/events SHA mismatch or invalid evidence flags")
    events = {}
    for line in events_raw.splitlines():
        if not line.strip():
            raise ValueError("Blank events line")
        record = json.loads(line)
        cid = record.get("case_id")
        if cid in events or not isinstance(cid, str):
            raise ValueError("Duplicate or invalid case ID")
        if (record.get("candidate_executed") is not False
                or record.get("training_eligible") is not False):
            raise ValueError("Unsafe event claim")
        events[cid] = record
    counts = Counter(row["status"] for row in events.values())
    if (len(events) != manifest.get("total_cases")
            or len(events) != summary.get("total_cases")
            or counts.get("trusted_oracle_passed", 0) != summary.get("trusted_oracle_passed")
            or counts.get("trusted_oracle_preflight_failed", 0) != summary.get("trusted_oracle_failed")
            or sum(counts.values()) != len(events)
            or any(status not in ("trusted_oracle_passed", "trusted_oracle_preflight_failed")
                   for status in counts)):
        raise ValueError("Inconsistent event counts or unrecognized status")
    return dict(manifest=manifest,summary=summary,events=events,
                digests=dict(manifest=sha(manifest_raw),events=sha(events_raw),
                             summary=sha(summary_raw)))


def audit(root: Path, contract: Path):
    root, contract = Path(root), Path(contract)
    spec_raw = regular(contract)
    spec = json.loads(spec_raw)
    if (spec.get("version") != "pynova_ab_precomparison_contract_v1"
            or spec.get("experiment_selection_sha256") != SELECTION_SHA
            or len(spec.get("tasks", [])) != 4):
        raise ValueError("Frozen contract provenance mismatch")
    ids = [case["case_id"] for task in spec["tasks"] for case in task["cases"]]
    if len(ids) != 48 or len(set(ids)) != len(ids):
        raise ValueError("Unexpected frozen fixture ID set")
    old = load_run(root / "oracle-preflight-rtx5080-v1", SELECTION_SHA, sha(spec_raw))
    new = load_run(root / "oracle-preflight-rtx5080-v2", SELECTION_SHA, sha(spec_raw))
    if set(old["events"]) != set(ids) or set(new["events"]) != set(ids):
        raise ValueError("Preflight and frozen contract case identity sets differ")
    if old["manifest"] != new["manifest"]:
        raise ValueError("Preflight manifest environment/contract differs")
    different = [cid for cid in ids if old["events"][cid] != new["events"][cid]]
    if different != [OLD_FAILED_CASE]:
        raise ValueError("Additional case records changed: " + str(different))
    first = old["events"][OLD_FAILED_CASE]
    second = new["events"][OLD_FAILED_CASE]
    if (first.get("status") != "trusted_oracle_preflight_failed"
            or first.get("error") != OLD_ERROR
            or second.get("status") != "trusted_oracle_passed"
            or second.get("output", {}).get("shape") != [7, 1]):
        raise ValueError("Old failure or repaired output differs from preserved evidence")
    if (old["summary"].get("trusted_oracle_passed") != 47
            or old["summary"].get("trusted_oracle_failed") != 1
            or new["summary"].get("trusted_oracle_passed") != 48
            or new["summary"].get("trusted_oracle_failed") != 0
            or new["summary"].get("status") != "trusted_only_passed"):
        raise ValueError("Reported preflight status differs")
    return dict(
        status="local_operator_reported_trusted_preflight_reconciled",
        level="read_only_consistency_audit_of_committed_events_not_third_party_reproduction",
        selection_sha256=SELECTION_SHA,contract_sha256=sha(spec_raw),
        unchanged_cases=47, changed_cases=[OLD_FAILED_CASE],
        v1_passed=47,v1_failed=1,v2_passed=48,v2_failed=0,
        v1_sha256=old["digests"],v2_sha256=new["digests"],
        provenance=old["manifest"],candidate_executed=False,
        optimization_positive_eligible=False,training_eligible=False)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,
                   help="Directory containing immutable oracle-preflight-rtx5080-v1/v2")
    p.add_argument("--contracts",type=Path,required=True)
    args=p.parse_args(argv)
    print(json.dumps(audit(args.root,args.contracts),indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
