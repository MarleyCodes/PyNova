"""Recompute and verify the local polynomial experiment against the committed report.

Pure host-side JSON/CSV-style aggregation. Never imports generated code, torch,
Triton, Docker or CUDA; it only reads JSON and JSONL research artifacts.

Usage:
 python scripts/verify_polynomial_research_log.py
 python scripts/verify_polynomial_research_log.py --raw experiments/<run>
 python scripts/verify_polynomial_research_log.py --report-out /tmp/pynova-reanalysis.json
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median


DEFAULT_RAW = Path("experiments/pynova-night-poly-20261113T021408Z-2845")
DEFAULT_SUMMARY = Path("docs/research/data/2026-11-13-polynomial-summary.json")


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with path.open("rt", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON: {path}:{line_number}: {exc}") from exc


def summarize(raw):
    measurement_file = raw / "measurements.jsonl"
    fuzz_file = raw / "fuzz.jsonl"
    manifest_file = raw / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    all_rows = []
    status_counts = Counter()
    profile_rejections = Counter()
    for r in read_jsonl(measurement_file):
        status_counts[str(r.get("status"))] += 1
        methods = r.get("methods", {})
        try:
            candidate = methods["candidate"]
            compiled = methods["torch_compile"]
            eager = methods["eager"]
            if not (candidate["correct"] is True and compiled["correct"] is True):
                raise ValueError("Incorrect output according to profile checker")
            c = candidate["timing"]["median_us"]
            t = compiled["timing"]["median_us"]
            e = eager["timing"]["median_us"]
            if not all(type(v) in (int,float) and math.isfinite(v) and v > 0 for v in (c,t,e)):
                raise ValueError("Invalid medians")
            if not all(len(methods[name]["timing"]["samples_us"]) == 20
                       for name in ("candidate", "torch_compile", "eager")):
                raise ValueError("Invalid sample counts")
            key = (r["n"], r["stride"], r["dtype"])
        except (ValueError, KeyError, TypeError) as err:
            profile_rejections[type(err).__name__ + ":" + str(err)[:80]] += 1
            continue
        values = (t/c, e/c)
        groups[key].append(values)
        all_rows.append(values)
    fuzz_status = Counter()
    failure_categories = Counter()
    for r in read_jsonl(fuzz_file):
        status = str(r.get("status"))
        fuzz_status[status] += 1
        if status != "pass":
            failure_categories[(r.get("dtype"), r.get("stride"), r.get("pattern"))] += 1
    profiles = []
    for (n,stride,dtype), values in sorted(groups.items()):
        profiles.append(dict(
            n=n,stride=stride,dtype=dtype,
            median_speedup_vs_compile=median(x[0] for x in values),
            win_percent=100*sum(x[0]>1 for x in values)/len(values),
            records=len(values)))
    result = dict(
        raw_files={name:dict(sha256=fingerprint(raw/name),bytes=(raw/name).stat().st_size)
                   for name in ("manifest.json", "measurements.jsonl", "fuzz.jsonl")},
        source_sha256=manifest.get("source_sha256"),
        benchmark_sha256=manifest.get("bench_module_sha256"),
        n_measurements=sum(status_counts.values()),
        measurement_status=dict(status_counts),
        profile_rejections=dict(profile_rejections),
        valid_three_way_comparisons=len(all_rows),
        aggregate_median_speedup_vs_compile=(median(x[0] for x in all_rows) if all_rows else None),
        aggregate_median_speedup_vs_eager=(median(x[1] for x in all_rows) if all_rows else None),
        percent_records_faster_vs_compile=(100*sum(x[0]>1 for x in all_rows)/len(all_rows)
                                           if all_rows else None),
        profiles=profiles,
        fuzz=dict(total=sum(fuzz_status.values()),passed=fuzz_status.get("pass",0),
                  failed=sum(n for k,n in fuzz_status.items() if k!="pass"),
                  statuses=dict(fuzz_status),
                  failure_groups=[dict(dtype=k[0],stride=k[1],pattern=k[2],count=v)
                                  for k,v in sorted(failure_categories.items())]),
        manifest=manifest)
    return result


def check_reconstruction(actual, summary):
    expected = summary["overnight"]
    errors = []
    def eq(name, observed, value):
        if observed != value:
            errors.append(f"{name}: observed={observed!r}, recorded={value!r}")
    def near(name, observed, value, limit):
        if observed is None or abs(observed-value) > limit:
            errors.append(f"{name}: observed={observed!r}, recorded={value!r}, delta_max={limit}")
    eq("source SHA", actual["source_sha256"], summary["same_candidate_sha256"])
    eq("valid comparisons", actual["valid_three_way_comparisons"],
       expected["valid_three_way_comparisons"])
    near("compile speedup", actual["aggregate_median_speedup_vs_compile"],
         expected["aggregate_median_speedup_vs_torch_compile"], .001)
    near("eager speedup", actual["aggregate_median_speedup_vs_eager"],
         expected["aggregate_median_speedup_vs_eager"], .001)
    near("win rate", actual["percent_records_faster_vs_compile"],
         expected["percent_records_faster_vs_compile"], .06)
    exp_profiles = {(p["n"],p["stride"],p["dtype"]):p for p in expected["profiles"]}
    obs_profiles = {(p["n"],p["stride"],p["dtype"]):p for p in actual["profiles"]}
    eq("profile keys",sorted(map(str,obs_profiles)),sorted(map(str,exp_profiles)))
    for key, p in obs_profiles.items():
        if key not in exp_profiles:
            continue
        q = exp_profiles[key]
        eq(f"{key} valid comparisons",p["records"],q["records"])
        near(f"{key} speedup",p["median_speedup_vs_compile"],
             q["median_speedup_vs_compile"],.001)
        near(f"{key} win rate",p["win_percent"],q["win_percent"],.06)
    for key in ("total", "passed", "failed"):
        eq("fuzz "+key,actual["fuzz"][key],expected["fuzz"][key])
    expected_failures = {(f["dtype"],f["stride"],f["pattern"]):f["count"]
                         for f in expected["fuzz"]["failures"]}
    actual_failures = {(f["dtype"],f["stride"],f["pattern"]):f["count"]
                       for f in actual["fuzz"]["failure_groups"]}
    eq("fuzz failure categories",actual_failures,expected_failures)
    return errors


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=DEFAULT_RAW)
    p.add_argument("--summary",type=Path,default=DEFAULT_SUMMARY)
    p.add_argument("--report-out",type=Path,help="Write a new JSON audit receipt; no overwrites")
    args=p.parse_args(argv)
    try:
        expected=json.loads(args.summary.read_text(encoding="utf-8"))
        actual=summarize(args.raw)
        differences=check_reconstruction(actual,expected)
        receipt=dict(schema="pynova_polynomial_reanalysis_v1",status="MATCH" if not differences else "MISMATCH",
                     differences=differences,analysis=actual)
        if args.report_out:
            with args.report_out.open("x",encoding="utf-8") as f:
                json.dump(receipt,f,indent=2,allow_nan=False)
                f.write("\n")
        print("=== RECOMPUTED FROM RAW JSONL ===")
        print("Status:",receipt["status"])
        print("Raw SHA-256:",json.dumps(actual["raw_files"],indent=2))
        print("All measurement records:",actual["n_measurements"])
        print("Three-way comparisons:",actual["valid_three_way_comparisons"])
        print("Median speedup vs compile:",actual["aggregate_median_speedup_vs_compile"])
        print("Median speedup vs eager:",actual["aggregate_median_speedup_vs_eager"])
        print("Percent faster than compile:",actual["percent_records_faster_vs_compile"])
        print("Fuzz:",actual["fuzz"])
        print("Discrepancies:",len(differences))
        for issue in differences[:30]:
            print("  -",issue)
        return 0 if not differences else 1
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f"Reanalysis failed: {type(exc).__name__}: {exc}")
        return 2


if __name__=="__main__":
    raise SystemExit(main())
