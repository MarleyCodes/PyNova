"""Read-only audit of previously approved native runs with large JSON receipts.

This companion deliberately does NOT modify native_runner.py or any hashed
execution-harness component: historical approvals remain tied to the exact
source, contract, worker, adapter, image and controller that ran the GPU.
Only the result-file *read size limit* is increased, and only during audit.
All original log SHA-256, numerical, timing, identity and source checks run.
"""
import argparse
import json
from pathlib import Path

from . import native_runner

MAX_NATIVE_RESULT_BYTES = 32 * 1024 * 1024


def audit_large(run, require_success=True):
    """Re-evaluate immutable evidence with a bounded >4 MiB result reader."""
    run = Path(run)
    record_path = run / "native_result.json"
    original_regular = native_runner.regular

    def read_bounded(path, limit=1048576):
        # Never enlarge reads of candidate code, approvals, source, or raw logs.
        if Path(path) == record_path and limit == 4194304:
            return original_regular(path, MAX_NATIVE_RESULT_BYTES)
        return original_regular(path, limit)

    try:
        # Synchronous, process-local audit-only wrapper; always restore globals.
        native_runner.regular = read_bounded
        return native_runner.audit(run, require_success=require_success)
    finally:
        native_runner.regular = original_regular


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--allow-failed", action="store_true",
                   help="Audit recorded candidate correctness failures too")
    p.add_argument("--full-json", action="store_true",
                   help="Print full audited evidence rather than a bounded summary")
    args = p.parse_args(argv)
    result = audit_large(args.run, require_success=not args.allow_failed)
    if args.full_json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        perf = result.get("performance") or {}
        by_size = perf.get("by_size", {})
        summary = dict(audit="passed", status=result["status"],
            correctness=result.get("correctness"),
            source_sha256=result["approval"]["source_sha256"],
            contract_sha256=result["approval"]["contract_sha256"],
            harness_sha256=result["approval"]["harness_sha256"],
            rounds=len(result["rounds"]),
            training_eligible=result.get("training_eligible"),
            performance_by_size={
                n: {key: item[key] for key in (
                    "input_shape", "k", "median_ms", "speedup_vs_library",
                    "speedup_vs_compile", "min_round_speedup_vs_compile") if key in item}
                for n, item in by_size.items()},
            failure=result.get("failure"))
        print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
