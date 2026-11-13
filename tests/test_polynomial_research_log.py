"""CPU-only tests for repeatable PyNova polynomial research claims."""
import json
from copy import deepcopy
from pathlib import Path

from scripts.verify_polynomial_research_log import check_reconstruction

SUMMARY = Path("docs/research/data/2026-11-13-polynomial-summary.json")


def test_archived_profiles_and_fuzz_counts_are_internally_consistent():
    row = json.loads(SUMMARY.read_text(encoding="utf-8"))
    bench = row["overnight"]
    assert len(bench["profiles"]) == 12
    assert len({(p["n"], p["stride"], p["dtype"]) for p in bench["profiles"]}) == 12
    assert sum(p["records"] for p in bench["profiles"]) == 95442
    fuzz = bench["fuzz"]
    assert fuzz["total"] == fuzz["passed"] + fuzz["failed"] == 190896
    assert sum(p["count"] for p in fuzz["failures"]) == fuzz["failed"]


def test_recomputed_metrics_check_is_sensitive_to_tampering():
    record = json.loads(SUMMARY.read_text(encoding="utf-8"))
    expected = record["overnight"]
    actual = dict(
        source_sha256=record["same_candidate_sha256"],
        valid_three_way_comparisons=expected["valid_three_way_comparisons"],
        aggregate_median_speedup_vs_compile=expected["aggregate_median_speedup_vs_torch_compile"],
        aggregate_median_speedup_vs_eager=expected["aggregate_median_speedup_vs_eager"],
        percent_records_faster_vs_compile=expected["percent_records_faster_vs_compile"],
        profiles=deepcopy(expected["profiles"]),
        fuzz=dict(total=expected["fuzz"]["total"], passed=expected["fuzz"]["passed"],
                  failed=expected["fuzz"]["failed"],
                  failure_groups=deepcopy(expected["fuzz"]["failures"])),
    )
    assert check_reconstruction(actual, record) == []
    actual["profiles"][0]["records"] += 1
    assert any("valid comparisons" in msg for msg in check_reconstruction(actual, record))
    actual["profiles"][0]["records"] -= 1
    actual["fuzz"]["failure_groups"][0]["count"] += 1
    assert any("fuzz failure categories" in msg for msg in check_reconstruction(actual, record))
