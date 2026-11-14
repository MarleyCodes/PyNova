"""Read-only heuristic alpha-rename overlap audit for recovered Dr. Kernel splits.

Identify train/validation/test pairs with the same Python AST after renaming
variable/argument identifiers consistently in first-occurrence order. Preserves
operation names, literals, control flow, and function/class definitions.
Heuristic review candidates only: no semantic equivalence assertion, automatic
deduplication, model execution, approved labels, or training eligibility.

Does NOT detect arbitrary semantic equivalence, code rearrangement, upstream
pretraining/checkpoint contamination, or hidden external benchmark exposure.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

VERSION = "v49_variable_alpha_ast_overlap_diagnostic_v1"
PINNED_RECOVERED_SHA256 = (
    "7702d8d5f7f5f3264d5826afaac16f295a1cf5f9d2f890cbd7ea9e034f097839"
)
SPLITS = frozenset({"train", "validation", "test"})
MAX_BYTES = 128 * 1024 * 1024


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class CanonicalVariables(ast.NodeTransformer):
    """Consistency-preserving token rename, deliberately not lexical binding."""

    def __init__(self):
        self.mapping: dict[str, str] = {}

    def name(self, value: str) -> str:
        if value not in self.mapping:
            self.mapping[value] = f"var_{len(self.mapping)}"
        return self.mapping[value]

    def visit_Name(self, node: ast.Name):
        node.id = self.name(node.id)
        return node

    def visit_arg(self, node: ast.arg):
        node.arg = self.name(node.arg)
        return self.generic_visit(node)


def alpha_ast_sha(source: str) -> str:
    """Canonical hash. Parse only; never import/evaluate upstream source."""
    tree = ast.parse(source)
    normalized = CanonicalVariables().visit(tree)
    return sha(ast.dump(normalized, include_attributes=False).encode("utf-8"))


def analyze(references: Path, *, expected_sha256=PINNED_RECOVERED_SHA256,
            max_review_groups=100):
    references = Path(references)
    if (references.is_symlink() or not references.is_file()
            or references.stat().st_size > MAX_BYTES):
        raise ValueError("Missing, symlinked, or oversized reference corpus")
    raw = references.read_bytes()
    if sha(raw) != expected_sha256:
        raise ValueError("Recovered corpus SHA-256 differs from pinned evidence")
    if not isinstance(max_review_groups, int) or max_review_groups < 0:
        raise ValueError("max_review_groups must be nonnegative")

    by_fingerprint = defaultdict(list)
    failures = []
    splits = Counter()
    seen = set()
    for line_no, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Nonobject reference row {line_no}")
        uid = row.get("upstream_id")
        split = row.get("split")
        source = row.get("python_reference_text")
        source_hash = row.get("source_reference_sha256")
        if (not isinstance(uid, str) or not uid or uid in seen
                or split not in SPLITS or not isinstance(source, str)
                or not isinstance(source_hash, str)
                or sha(source.encode("utf-8")) != source_hash):
            raise ValueError(f"Untrusted reference identity at row {line_no}")
        seen.add(uid)
        splits[split] += 1
        try:
            key = alpha_ast_sha(source)
        except (SyntaxError, RecursionError, ValueError, MemoryError) as exc:
            failures.append({"task_id": uid, "split": split,
                             "error_type": type(exc).__name__})
            continue
        by_fingerprint[key].append({
            "task_id": uid, "task_group_id": row.get("task_group_id"),
            "split": split, "source_sha256": source_hash,
        })
    suspects = []
    for key, entries in by_fingerprint.items():
        observed = {r["split"] for r in entries}
        if len(observed) > 1:
            suspects.append({"alpha_ast_sha256": key, "splits": sorted(observed),
                             "records": sorted(entries, key=lambda r: (r["split"], r["task_id"]))})
    suspects.sort(key=lambda g: (g["alpha_ast_sha256"]))
    return {
        "schema_version": VERSION,
        "source_sha256": sha(raw),
        "n_records": len(seen), "split_counts": dict(sorted(splits.items())),
        "parse_failures": failures,
        "n_alpha_ast_cross_split_groups": len(suspects),
        "n_alpha_ast_cross_split_records": sum(len(g["records"]) for g in suspects),
        "review_groups": suspects[:max_review_groups],
        "review_groups_truncated": len(suspects) > max_review_groups,
        "training_eligible": False,
        "holdout_modified": False,
        "source_code_executed": False,
        "limitations": [
            "Variable/argument renaming is only one possible type of near duplicate",
            "Identifier mapping is not scope-aware; source-collision reports require manual review",
            "No semantic equivalence, independent model generalization, or absence of leakage established",
            "Cannot determine whether Dr. Kernel-8B pretrained on these references or benchmark variants",
            "No automatic split reassignment, exclusion, curation or label promotion",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="NEW immutable diagnostic JSON file; never overwrites")
    parser.add_argument("--max-review-groups", type=int, default=100)
    args = parser.parse_args(argv)
    if args.output.is_symlink() or args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output must be a NEW file in an existing directory")
    report = analyze(args.references, max_review_groups=args.max_review_groups)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps({
        k: v for k, v in report.items()
        if k not in ("review_groups", "parse_failures", "limitations")
    }, indent=2, sort_keys=True))
    print(f"Full diagnostic saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
