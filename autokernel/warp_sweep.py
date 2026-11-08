"""Deterministic, offline warp-count variant proposals from a reviewed GPU parent.

This is NOT execution, benchmarking, or automatic source approval. Only an exact
num_warps integer literal inside candidate(x) may be changed. Every new source
is a distinct, manually reviewable, hash-gated run.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from tempfile import mkdtemp

from .approval import ApprovalError, inspect
from .iterate import FeedbackError, prepare
from .records import candidate_record, register_candidate, register_evaluation_request, now_utc
from .search import _previously_approved_hashes
from .static import validate


SUPPORTED_WARPS = (1, 2, 4, 8, 16)
_LAUNCH_LITERAL = re.compile(r"\b(num_warps\s*=\s*)([0-9]+)\b")


class WarpSweepError(ValueError):
    pass


def variant_source(source: str, warps: int) -> tuple[str, int]:
    """Make one minimal literal substitution; reject ambiguous kernel sources."""
    if type(warps) is not int or warps not in SUPPORTED_WARPS:
        raise WarpSweepError(f"Unsupported warp count; choose from {SUPPORTED_WARPS}")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise WarpSweepError("Reviewed source is not parseable Python") from exc
    wrappers = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "candidate"]
    if len(wrappers) != 1:
        raise WarpSweepError("Expected exactly one module-level candidate(x)")
    keywords = [kw for node in ast.walk(wrappers[0]) if isinstance(node, ast.Call)
                for kw in node.keywords if kw.arg == "num_warps"]
    if len(keywords) != 1:
        raise WarpSweepError("Expected precisely one explicit num_warps launch keyword")
    original = keywords[0].value
    if not (isinstance(original, ast.Constant)
            and type(original.value) is int
            and original.value in SUPPORTED_WARPS):
        raise WarpSweepError("Existing num_warps must be a supported integer literal")
    hits = list(_LAUNCH_LITERAL.finditer(source))
    if len(hits) != 1 or int(hits[0].group(2)) != original.value:
        raise WarpSweepError("Source representation is ambiguous; refusing textual rewrite")
    hit = hits[0]
    result = source[:hit.start(2)] + str(warps) + source[hit.end(2):]
    # Revalidate the generated source without importing/executing it.
    issues = validate(result)
    if issues:
        raise WarpSweepError("Variant failed structural validation; no run created")
    return result, original.value


def generate_sweep(parent_run: Path, *, runs_dir: Path, sweeps_dir: Path,
                   warps: tuple[int, ...] = SUPPORTED_WARPS) -> dict:
    if not warps or len(warps) > len(SUPPORTED_WARPS) or len(set(warps)) != len(warps):
        raise WarpSweepError("Choose distinct warp counts from the supported values")
    if any(type(w) is not int or w not in SUPPORTED_WARPS for w in warps):
        raise WarpSweepError(f"Supported warp counts are {SUPPORTED_WARPS}")
    # Verify the parent approval and *evaluated* correctness before creating output.
    _, lineage = prepare(Path(parent_run))
    if lineage["parent_evaluation_status"] != "evaluated":
        raise WarpSweepError("A failed or unevaluated parent cannot seed a parameter sweep")
    details = inspect(parent_run)
    source = details["source"]
    if details["sha256"] != lineage["parent_sha256"]:
        raise WarpSweepError("Parent source hash changed")
    # Fail closed if the source uses dynamic/ambiguous launch strategies.
    transformed = {w: variant_source(source, w) for w in warps}
    originals = {orig for _, orig in transformed.values()}
    if len(originals) != 1:
        raise WarpSweepError("Inconsistent original launch parameter")
    original_warps = next(iter(originals))
    if runs_dir.is_symlink() or sweeps_dir.is_symlink():
        raise WarpSweepError("Output root symlinks are not allowed")
    runs_dir.mkdir(parents=True, exist_ok=True)
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    known = _previously_approved_hashes(runs_dir, lineage["task_id"])

    sweep_dir = Path(mkdtemp(prefix="sweep-", dir=sweeps_dir))
    manifest = {
        "schema_version": 1, "record_type": "offline_warp_sweep",
        "created_at": now_utc(), "task_id": lineage["task_id"],
        "parent_run_id": lineage["parent_run_id"],
        "parent_sha256": lineage["parent_sha256"],
        "original_warps": original_warps,
        "requested_warps": list(warps),
        "proposals": [], "skipped": [],
        "gpu_executed": False, "training_eligible": False,
        "performance_ranked": False,
    }
    for warps_value, (changed, _) in transformed.items():
        digest = hashlib.sha256(changed.encode("utf-8")).hexdigest()
        if digest == lineage["parent_sha256"]:
            manifest["skipped"].append({"warps": warps_value, "reason": "identical_parent"})
            continue
        if digest in known:
            manifest["skipped"].append({"warps": warps_value, "reason": "already_approved"})
            continue
        folder = Path(mkdtemp(prefix="run-", dir=runs_dir))
        snapshot = "attempt-001.py"
        (folder / snapshot).write_text(changed, encoding="utf-8")
        provenance = {
            **lineage,
            "optimization_method": "deterministic_warp_count_substitution",
            "original_warps": original_warps,
            "proposed_warps": warps_value,
            "warp_sweep_id": sweep_dir.name,
            "new_candidate_executed": False,
        }
        (folder / "lineage.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        entry = candidate_record(
            run_dir=folder, attempt=1, snapshot=snapshot, source=changed,
            issues=[], model="deterministic-offline-sweep", seeded=False,
            prompt_file=None, response_file=None, task_id=lineage["task_id"],
        )
        entry.update(
            source_kind="deterministic_variant", model=None,
            parent_run_id=lineage["parent_run_id"],
            parent_sha256=lineage["parent_sha256"],
            generation_method="single_num_warps_literal_replacement",
            original_warps=original_warps, proposed_warps=warps_value,
        )
        register_candidate(folder, entry)
        register_evaluation_request(folder, entry)
        (folder / "events.jsonl").write_text(
            json.dumps({"time": now_utc(), "event": "offline_variant_proposed",
                        "source_sha256": digest, "proposed_warps": warps_value,
                        "candidate_executed": False}) + "\n", encoding="utf-8")
        # Ensure approval.inspect can reconstruct and check the exact snapshot.
        checked = inspect(folder)
        if checked["sha256"] != digest:
            raise WarpSweepError("New snapshot identity mismatch")
        manifest["proposals"].append({
            "warps": warps_value, "run_dir": str(checked["run_dir"]),
            "snapshot": snapshot, "source_sha256": digest,
            "review_approval": "not_granted", "gpu_evaluation": "not_run",
        })
    path = sweep_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(f"Offline sweep: {sweep_dir}")
    for item in manifest["proposals"]:
        print(f"{item['warps']} warps: {item['run_dir']} {item['source_sha256']}")
    for item in manifest["skipped"]:
        print(f"{item['warps']} warps: skipped ({item['reason']})")
    print("No generated source executed, approved, or benchmarked.")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_run", type=Path)
    parser.add_argument("--warps", type=int, nargs="+", default=list(SUPPORTED_WARPS))
    parser.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    parser.add_argument("--sweeps-dir", type=Path, default=Path("autokernel_sweeps"))
    args = parser.parse_args(argv)
    try:
        generate_sweep(args.parent_run, runs_dir=args.runs_dir,
                       sweeps_dir=args.sweeps_dir, warps=tuple(args.warps))
        return 0
    except (ApprovalError, FeedbackError, WarpSweepError, OSError, ValueError) as exc:
        parser.exit(2, f"Offline warp sweep refused: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
