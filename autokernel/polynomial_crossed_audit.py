"""Read-only forensic audit of a frozen *trusted-only* crossed polynomial probe.

Uses only serialized manifest/events/mismatches/spec evidence, Python stdlib
and a safe imported fixture enumerator. It neither imports torch nor executes
a model, candidate or generated response. It verifies consistency; it is NOT
an independent GPU numerical reproduction.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path

from .polynomial_crossed_probe import cases, read_frozen_spec

EXPECTED_VERSION = "pynova_polynomial_crossed_numeric_probe_v1"
EXPECTED_CANDIDATE_HASH = (
    "11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da"
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source(path: Path, limit: int = 2 * 1024 * 1024) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Evidence file missing, symlinked or oversized: " + str(path))
    return path.read_bytes()


def strict_json(raw: bytes):
    def no_dups(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("Duplicate JSON field: " + k)
            obj[k] = v
        return obj
    return json.loads(raw, object_pairs_hook=no_dups,
                      parse_constant=lambda _: (_ for _ in ()).throw(
                          ValueError("Nonfinite JSON constant")))


def audit(directory, trusted_spec, trusted_runner):
    directory, trusted_spec, trusted_runner = map(
        Path, (directory, trusted_spec, trusted_runner))
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Missing or symlinked evidence directory")
    spec_raw = source(trusted_spec)
    spec, _ = read_frozen_spec(trusted_spec)
    copied_spec_raw = source(directory / "spec.json")
    if copied_spec_raw != spec_raw:
        raise ValueError("Evidence spec differs from committed frozen protocol")
    raw = {name: source(directory / name) for name in (
        "manifest.json", "summary.json", "events.jsonl", "mismatches.jsonl"
    )}
    manifest, summary = strict_json(raw["manifest.json"]), strict_json(raw["summary.json"])
    if (manifest.get("version") != EXPECTED_VERSION
            or summary.get("version") != EXPECTED_VERSION
            or manifest.get("reference_sha256") != spec["historical_reference_sha256"]
            or manifest.get("historical_candidate_sha256") != EXPECTED_CANDIDATE_HASH
            or manifest.get("actual_candidate_executed") is not False
            or manifest.get("model_changed") is not False
            or manifest.get("timing_method") is not None
            or manifest.get("training_eligible") is not False
            or summary.get("historical_candidate_executed") is not False
            or summary.get("benchmark_executed") is not False
            or summary.get("proof_of_candidate_rounding_mechanism") is not False
            or summary.get("optimization_eligible") is not False
            or summary.get("training_eligible") is not False):
        raise ValueError("Unexpected provenance or candidate-execution/training claim")
    hashes = {
        "spec_sha256": sha(spec_raw),
        "manifest_sha256": sha(raw["manifest.json"]),
        "events_sha256": sha(raw["events.jsonl"]),
        "mismatches_sha256": sha(raw["mismatches.jsonl"]),
    }
    if (any(summary.get(k) != v for k, v in hashes.items())
            or manifest.get("spec_sha256") != hashes["spec_sha256"]
            or manifest.get("run_module_sha256") != sha(source(trusted_runner))):
        raise ValueError("Artifact/runner SHA256 identity mismatch")

    plans = list(cases(spec))
    planned = {row["id"]: row for row in plans}
    if len(plans) != len(planned) or len(plans) != 81:
        raise ValueError("Frozen 81-case factorial design has duplicate IDs")
    events = []
    for line in raw["events.jsonl"].splitlines():
        if not line:
            raise ValueError("Blank event record")
        events.append(strict_json(line))
    if len(events) != 81 or len({e["id"] for e in events}) != len(events):
        raise ValueError("Wrong number of events or duplicated case")
    if {e["id"] for e in events} != set(planned):
        raise ValueError("Missing or extra frozen fixture IDs")
    if [e["id"] for e in events] != [r["id"] for r in plans]:
        raise ValueError("Unexpected event order")
    event_by_id = {}
    bit_diff = Counter()
    above_cases = Counter()
    above_elements = Counter()
    for event in events:
        original = planned[event["id"]]
        if any(event.get(k) != v for k, v in original.items()):
            raise ValueError("Run event differs from frozen dtype/stride/size/seed")
        if (event.get("status") != "trusted_probe_compared"
                or event.get("candidate_executed") is not False
                or event.get("candidate_numerically_failed") is not False
                or event.get("benchmark_executed") is not False
                or event.get("training_eligible") is not False
                or event.get("input_shape") != [event["n"]]
                or event.get("input_strides") != [event["stride"]]
                or event.get("every_mismatch_saved") is not True
                or any(not isinstance(event.get(k),str)
                       or len(event[k]) != 64 for k in (
                           "input_sha256","eager_output_sha256",
                           "single_round_output_sha256"))):
            raise ValueError("Invalid event status/metadata/hash")
        if not isinstance(event.get("mismatch_count"),int) or event["mismatch_count"]<0:
            raise ValueError("Invalid element mismatch count")
        key=(event["dtype"],event["pattern"])
        if event["eager_output_sha256"] != event["single_round_output_sha256"]:
            bit_diff[key]+=1
        if event["mismatch_count"]:
            above_cases[key]+=1
            above_elements[key]+=event["mismatch_count"]
        event_by_id[event["id"]]=event

    mismatches = []
    per_case = defaultdict(list)
    totals = Counter()
    for line in raw["mismatches.jsonl"].splitlines():
        if not line:
            raise ValueError("Blank mismatch record")
        item = strict_json(line)
        case = event_by_id.get(item.get("case_id"))
        if case is None:
            raise ValueError("Mismatched element points to nonexistent case")
        idx = item.get("index")
        if type(idx) is not int or not 0<=idx<case["n"]:
            raise ValueError("Invalid mismatch index")
        if item.get("atol") != case["atol"] or item.get("rtol") != case["rtol"]:
            raise ValueError("Mismatched element tolerance differs from frozen case")
        if (not isinstance(item.get("x_value"),str)
                or not isinstance(item.get("x_bits"),str)
                or not isinstance(item.get("x_squared_rounded"),str)
                or not isinstance(item.get("doubled_rounded"),str)
                or not isinstance(item.get("subtotal_rounded"),str)
                or not isinstance(item.get("eager_result"),str)
                or not isinstance(item.get("single_round_proxy"),str)
                or item.get("category") not in (
                    "finite_tolerance_difference", "finite_nonfinite_disagreement",
                    "nonfinite_infinity_sign_difference","nonfinite_nan_difference")):
            raise ValueError("Incomplete or invalid raw mismatching value")
        per_case[case["id"]].append(item)
        totals[item["category"]]+=1
        mismatches.append(item)
    for case in events:
        found=per_case[case["id"]]
        indices=[m["index"] for m in found]
        if len(indices)!=len(set(indices)) or indices!=sorted(indices):
            raise ValueError("Duplicate or unsorted mismatching indices")
        counts=Counter(x["category"] for x in found)
        if (len(found)!=case["mismatch_count"]
                or dict(sorted(counts.items()))!=case["categories"]):
            raise ValueError("Mismatch row count/category differs from case event")
    if (summary.get("design_cases")!=81
            or summary.get("completed")!=81
            or summary.get("infrastructure_failures")!=0
            or summary.get("experiment_status")!="trusted_probe_complete"
            or summary.get("all_mismatching_values_saved") is not True
            or summary.get("total_proxy_mismatching_elements")!=len(mismatches)
            or summary.get("categories")!=dict(sorted(totals.items()))):
        raise ValueError("Summary totals disagree with immutable raw evidence")

    # Aggregate mechanically; NO post-hoc filtering or inferred statistics.
    counts_by_dtype={d:dict(cases=0, mismatching_cases=0, elements=0,
                           above_tolerance_elements=0, bitwise_different_cases=0)
                     for d in spec["dtypes"]}
    crossed=[]
    for dtype in spec["dtypes"]:
        for stride in spec["strides"]:
            for pattern in spec["patterns"]:
                chosen=[e for e in events if (e["dtype"],e["stride"],e["pattern"])
                        == (dtype,stride,pattern)]
                if len(chosen)!=3:
                    raise ValueError("Missing crossed dtype x stride x pattern cell")
                n_cases=sum(x["mismatch_count"]>0 for x in chosen)
                n_bad=sum(x["mismatch_count"] for x in chosen)
                n_bits=sum(x["eager_output_sha256"]!=x["single_round_output_sha256"]
                           for x in chosen)
                crossed.append(dict(dtype=dtype,stride=stride,pattern=pattern,
                    cases=3,changed_output_hashes=n_bits,
                    above_tolerance_cases=n_cases,above_tolerance_elements=n_bad,
                    elements=sum(x["n"] for x in chosen)))
                by=counts_by_dtype[dtype]
                by["cases"]+=3
                by["mismatching_cases"]+=n_cases
                by["elements"]+=sum(x["n"] for x in chosen)
                by["above_tolerance_elements"]+=n_bad
                by["bitwise_different_cases"]+=n_bits
    return dict(version="pynova_polynomial_crossed_readonly_audit_v1",
        scope="trusted PyTorch arithmetic comparison; no candidate executed",
        provenance=dict(gpu=manifest["gpu_name"],gpu_cc=manifest["gpu_cc"],
            pytorch=manifest["torch_version"],cuda=manifest["cuda_runtime_version"],
            historical_candidate_sha256=EXPECTED_CANDIDATE_HASH,
            historical_candidate_executed=False),
        hashes=hashes,runner_sha256=manifest["run_module_sha256"],
        cases_completed=len(events),
        cases_with_above_tolerance_differences=sum(e["mismatch_count"]>0 for e in events),
        raw_mismatching_elements=len(mismatches),
        raw_mismatch_categories=dict(sorted(totals.items())),
        output_hash_different_cases=sum(bit_diff.values()),
        by_dtype=counts_by_dtype,
        crossed_cells=crossed,
        distinct_mismatching_x_values=sorted(set(m["x_value"] for m in mismatches)),
        evidence_consistent=True, numerically_reproduced_independently=False,
        candidate_executed=False, candidate_correctness=None,
        training_eligible=False, benchmark_executed=False)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--runner",type=Path,default=Path(__file__).with_name(
        "polynomial_crossed_probe.py"))
    args=p.parse_args(argv)
    print(json.dumps(audit(args.evidence,args.spec,args.runner),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
