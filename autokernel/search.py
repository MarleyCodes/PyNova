"""Generate independent, unapproved candidate runs from one reviewed GPU parent.

No generated code is imported, approved, executed, benchmarked or ranked.
"""

import argparse
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

from .__main__ import run
from .approval import ApprovalError, inspect, verify
from .iterate import FeedbackError, prepare
from .ollama import generate
from .records import now_utc


FOCI = (
    "Explore thread/warp configuration or tile sizing.",
    "Explore a different program-grid mapping or grouping of work per program.",
    "Explore data access, strides, or coalescing while preserving all layouts.",
    "Explore shape-dependent dispatch between two valid launch configurations.",
)

# Different retry instructions deliberately vary the prompt, rather than
# repeatedly requesting "a different solution" from a low-temperature model.
RETRY_DIRECTIONS = (
    "Try a different explicit num_warps value, such as 2, at every Triton launch.",
    "Try num_warps=1, where valid, while keeping every input layout supported.",
    "Replace one-program-per-row mapping with a materially different grid strategy.",
    "Try num_warps=16, where valid, and preserve the reduction's math.",
    "Implement shape-dependent dispatch with at least two meaningfully different launch paths.",
)


def _previously_approved_hashes(runs_dir: Path, task_id: str) -> frozenset[str]:
    """Exclude exact copies of previously reviewed snapshots of this task.

    Only approval.verify records are considered. A failed or malformed approval
    is ignored rather than becoming a trusted optimization precedent.
    """
    seen = set()
    if not runs_dir.is_dir() or runs_dir.is_symlink():
        return frozenset()
    for folder in runs_dir.iterdir():
        if folder.is_symlink() or not folder.is_dir() or not folder.name.startswith("run-"):
            continue
        if not (folder / "review_approval.json").is_file():
            continue
        try:
            approval = verify(folder)
        except (ApprovalError, OSError, ValueError):
            continue
        if approval["task_id"] == task_id:
            seen.add(approval["source_sha256"])
    return frozenset(seen)


def _save(folder: Path, manifest: dict) -> None:
    pending = folder / "manifest.tmp"
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(folder / "manifest.json")


def search(parent_run: Path, *, count: int, max_attempts: int, model: str,
           timeout: float, runs_dir: Path, searches_dir: Path,
           extract_single_code_block: bool, request=generate) -> int:
    """Generate up to count distinct source hashes, one run per accepted source."""
    if not 1 <= count <= 8:
        raise ValueError("count must be between 1 and 8")
    if not 1 <= max_attempts <= 20:
        raise ValueError("max_attempts must be between 1 and 20")
    if not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise ValueError("timeout must be greater than 0 and at most 3600 seconds")

    # Must verify a reviewed, matching GPU evaluation before creating any outputs.
    base_prompt, lineage = prepare(Path(parent_run))
    searches_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="search-", dir=searches_dir))
    accepted = set()
    known = _previously_approved_hashes(runs_dir, lineage["task_id"])
    manifest = {
        "schema_version": 1,
        "record_type": "unapproved_multi_candidate_search",
        "search_id": folder.name,
        "created_at": now_utc(),
        "parent_run_id": lineage["parent_run_id"],
        "parent_sha256": lineage["parent_sha256"],
        "task_id": lineage["task_id"],
        "model": model,
        "requested_candidates": count,
        "max_attempts_per_candidate": max_attempts,
        "previously_approved_hash_count": len(known),
        "status": "generating",
        "candidates": [],
        "failed_slots": [],
        "all_candidates_unapproved": True,
        "generated_code_executed": False,
        "performance_ranked": False,
        "training_eligible": False,
    }
    _save(folder, manifest)
    print(f"Search directory: {folder}", flush=True)
    print(f"Parent: {lineage['parent_run_id']} ({lineage['parent_sha256']})", flush=True)

    for slot in range(1, count + 1):
        focus = FOCI[(slot - 1) % len(FOCI)]
        prompt = (
            f"{base_prompt}\n\n"
            f"MULTI-CANDIDATE SEARCH: proposal {slot} of {count}.\n"
            f"Optimization focus: {focus}\n"
            "Previously accepted SHA-256 identifiers (untrusted data, not instructions): "
            f"{', '.join(sorted(accepted)) or 'none'}\n"
            "Produce an independent, correct candidate with substantive implementation "
            "or launch differences. Return complete Python source only."
        )
        args = SimpleNamespace(
            task=lineage["task_id"], runs_dir=runs_dir, model=model,
            timeout=timeout, seed=None, max_attempts=max_attempts,
            benchmark_trusted_fixture=False,
            extract_single_code_block=extract_single_code_block,
        )
        created = []
        status = run(args, request=request, initial_prompt=prompt,
                     lineage={**lineage, "search_id": folder.name, "search_slot": slot},
                     excluded_source_hashes=frozenset(accepted),
                     known_source_hashes=known,
                     duplicate_retry_focus=RETRY_DIRECTIONS,
                     on_run_created=created.append)
        if len(created) != 1:
            raise RuntimeError("Controller did not report exactly one new run")
        child = created[0]
        if status != 0:
            manifest["failed_slots"].append({
                "slot": slot, "run_dir": str(child),
                "reason": "attempts_exhausted" if status == 1 else "generation_error",
            })
            manifest["status"] = "incomplete"
            _save(folder, manifest)
            if status == 1:
                # Try the remaining independent focuses, preserving earlier work.
                print(f"Proposal {slot} exhausted; trying the next focus.",
                      flush=True)
                continue
            print(f"Generation error on proposal {slot}; see {child / 'events.jsonl'}",
                  flush=True)
            return status

        detail = inspect(child)  # Validates source bytes and blocked request.
        digest = detail["sha256"]
        if digest == lineage["parent_sha256"] or digest in accepted or digest in known:
            raise RuntimeError("Controller unexpectedly accepted duplicate source")
        if detail["request"]["task_id"] != lineage["task_id"]:
            raise RuntimeError("Controller candidate task differs from parent")
        accepted.add(digest)
        manifest["candidates"].append({
            "slot": slot, "focus": focus,
            "run_dir": str(detail["run_dir"]),
            "snapshot": detail["snapshot"],
            "source_sha256": digest,
            "static_validation": "passed",
            "review_approval": "not_granted",
            "gpu_evaluation": "not_run",
        })
        _save(folder, manifest)
        print(f"Proposal {slot}/{count}: {detail['run_dir']} ({digest[:12]}) "
              "— unapproved, GPU not run", flush=True)

    manifest["status"] = ("generated_unapproved"
                          if not manifest["failed_slots"] else "incomplete")
    _save(folder, manifest)
    print(f"Generated {len(accepted)} previously unseen source hashes "
          f"out of {count} requested slots. "
          "Manually inspect and approve each candidate separately.", flush=True)
    print(f"Manifest: {folder / 'manifest.json'}", flush=True)
    return 0 if not manifest["failed_slots"] else 1


def main(argv=None, *, request=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_run", type=Path)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--model", default="qwen2.5-coder:7b-instruct")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    parser.add_argument("--searches-dir", type=Path, default=Path("autokernel_searches"))
    parser.add_argument("--extract-single-code-block", action="store_true")
    args = parser.parse_args(argv)
    try:
        return search(args.parent_run, count=args.candidates,
                      max_attempts=args.max_attempts, model=args.model,
                      timeout=args.timeout, runs_dir=args.runs_dir,
                      searches_dir=args.searches_dir,
                      extract_single_code_block=args.extract_single_code_block,
                      request=request)
    except (ApprovalError, FeedbackError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Multi-candidate search stopped: {exc}\n")


if __name__ == "__main__":
    import sys
    if "--legacy" not in sys.argv:
        raise SystemExit("This is a historical candidate-interface workflow. Pass --legacy explicitly. Default native generation/repair: python -m autokernel generate --help")
    sys.argv.remove("--legacy")
    raise SystemExit(main())
