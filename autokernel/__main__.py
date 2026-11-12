"""Generate, check and repair candidates without executing them."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from tempfile import mkdtemp

from .ollama import extract_source, generate, task_prompt, general_task_prompt
from .static import Issue, feedback, validate
from .general_validation import GENERAL_PROFILE, validate_general
from .records import TASK_ID, candidate_record, register_candidate, register_evaluation_request
from .task_catalog import EVALUATIONS


def run(args, request=generate, *, initial_prompt: str | None = None,
        lineage: dict | None = None, excluded_source_hashes: frozenset[str] = frozenset(),
        known_source_hashes: frozenset[str] = frozenset(),
        duplicate_retry_focus: tuple[str, ...] = (),
        on_run_created=None) -> int:
    task_id = getattr(args, "task", TASK_ID)
    validation_profile = getattr(args, "validation_profile", "legacy_template_v1")
    if validation_profile not in ("legacy_template_v1", GENERAL_PROFILE):
        raise ValueError("Unknown validation profile")
    if task_id not in EVALUATIONS:
        raise ValueError(f"Unsupported GPU evaluation task: {task_id}")
    if getattr(args, "benchmark_trusted_fixture", False) and task_id != TASK_ID:
        raise ValueError("The trusted fixture is specific to the polynomial task")
    if (excluded_source_hashes or known_source_hashes) and lineage is None:
        raise ValueError("Source hash exclusions require optimization lineage")
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=args.runs_dir))
    if on_run_created is not None:
        on_run_created(run_dir)
    print(f"Run directory: {run_dir}", flush=True)

    with (run_dir / "events.jsonl").open("x", encoding="utf-8") as log:
        def record(event, **fields):
            print(json.dumps({
                "time": datetime.now(timezone.utc).isoformat(),
                "event": event, **fields,
            }), file=log, flush=True)

        record("started", task_id=task_id, model=args.model, max_attempts=args.max_attempts,
               timeout=args.timeout, seed=str(args.seed) if args.seed else None)
        if lineage is not None:
            # Metadata only. This does not approve or execute either candidate.
            (run_dir / "lineage.json").write_text(
                json.dumps(lineage, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            record("lineage_recorded", parent_run_id=lineage["parent_run_id"],
                   parent_sha256=lineage["parent_sha256"])
        base_prompt = (
            (general_task_prompt(task_id) if validation_profile == GENERAL_PROFILE
             else task_prompt(task_id))
            if initial_prompt is None else initial_prompt)
        prompt = base_prompt
        try:
            for attempt in range(1, args.max_attempts + 1):
                stem = f"attempt-{attempt:03d}"
                record("attempt_started", attempt=attempt)
                if attempt == 1 and args.seed:
                    with args.seed.open("rb") as seed:
                        data = seed.read(1_048_577)
                    if len(data) > 1_048_576:
                        raise ValueError("Seed exceeds 1 MiB")
                    source = data.decode("utf-8")
                else:
                    (run_dir / f"{stem}.prompt.txt").write_text(prompt, encoding="utf-8")
                    raw = request(prompt, args.model, args.timeout)
                    (run_dir / f"{stem}.response.txt").write_text(raw, encoding="utf-8")
                    source = extract_source(raw, allow_surrounding_prose=getattr(args, "extract_single_code_block", False))
                snapshot = f"{stem}.py"
                (run_dir / snapshot).write_text(source, encoding="utf-8")
                if validation_profile == GENERAL_PROFILE:
                    preflight = validate_general(source, task_id)
                    issues = [Issue(**x) for x in preflight["blocking_issues"]]
                    # Reviewable general modules must visibly contain a Triton
                    # JIT kernel. A pure-torch fallback would game RL rewards.
                    if preflight["review_eligible"] and not preflight["triton_evidence"]:
                        issues.append(Issue(
                            "no_triton_jit",
                            "Generate an identifiable Triton JIT kernel, "
                            "not a PyTorch-only implementation."))
                else:
                    preflight = None
                    issues = validate(source)
                record("validation", attempt=attempt, snapshot=snapshot,
                       profile=validation_profile,
                       passed=not issues, issues=[asdict(issue) for issue in issues],
                       advisories=(preflight["advisories"] if preflight else []))
                # Structural validity and novelty are separate checks.
                # The parent has already passed static checks and GPU review:
                # returning the identical bytes is not an optimization.
                digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
                novelty = (
                    "duplicate_parent" if lineage is not None
                    and digest == lineage["parent_sha256"] else
                    "duplicate_sibling" if digest in excluded_source_hashes else
                    "duplicate_known" if digest in known_source_hashes else "new"
                )
                if lineage is not None:
                    record("novelty", attempt=attempt, source_sha256=digest,
                           parent_sha256=lineage["parent_sha256"], status=novelty)
                entry = candidate_record(
                    run_dir=run_dir, attempt=attempt, snapshot=snapshot, task_id=task_id,
                    source=source, issues=issues, model=args.model,
                    seeded=attempt == 1 and bool(args.seed),
                    prompt_file=None if attempt == 1 and args.seed else f"{stem}.prompt.txt",
                    response_file=None if attempt == 1 and args.seed else f"{stem}.response.txt",
                )
                if validation_profile == GENERAL_PROFILE:
                    entry["validation_profile"] = GENERAL_PROFILE
                    entry["static_validation"]["profile"] = GENERAL_PROFILE
                    entry["general_preflight"] = preflight
                if lineage is not None:
                    entry["parent_run_id"] = lineage["parent_run_id"]
                    entry["parent_sha256"] = lineage["parent_sha256"]
                    entry["parent_evaluation_status"] = lineage["parent_evaluation_status"]
                    entry["novelty_check"] = {"status": novelty,
                                              "parent_sha256": lineage["parent_sha256"]}
                entry["source_extraction"] = (
                    "single_python_fence_v1" if getattr(args, "extract_single_code_block", False)
                    else "strict_v1"
                )
                register_candidate(run_dir, entry)
                record("candidate_registered", attempt=attempt,
                       source_sha256=entry["source_sha256"],
                       evaluation_status="not_run")
                if not issues and novelty == "new":
                    request_info = register_evaluation_request(run_dir, entry)
                    record("evaluation_pending", attempt=attempt,
                           source_sha256=entry["source_sha256"],
                           status=request_info["status"], approval="not_granted")
                    print(f"Attempt {attempt} passed structural checks. Generated candidate was NOT executed.")
                    print(f"Evaluation request (blocked): {run_dir / 'evaluation_request.json'}")
                    if getattr(args, "benchmark_trusted_fixture", False):
                        print("Benchmarking the independent, manually reviewed fixture ONLY.")
                        print("Note: an Ollama model still occupying VRAM can distort timing results.")
                        record("trusted_fixture_started")
                        from .trusted_adapter import run_trusted_fixture
                        fixture_result = run_trusted_fixture(run_dir)
                        record("trusted_fixture_completed",
                               status=fixture_result["status"],
                               source_sha256=fixture_result["source_sha256"])
                        print(f"Trusted fixture: {fixture_result['status']} (NOT the Qwen candidate)")
                    record("finished", status="static_pass", attempt=attempt)
                    return 0
                if novelty in {"duplicate_parent", "duplicate_sibling", "duplicate_known"}:
                    # No evaluation request for a reused parent, sibling or reviewed run.
                    duplicate_of = {
                        "duplicate_parent": "evaluated parent",
                        "duplicate_sibling": "another candidate already accepted by this search",
                        "duplicate_known": "a previously approved candidate",
                    }[novelty]
                    record("optimization_rejected", attempt=attempt,
                           reason=novelty, source_sha256=digest)
                    print(f"Attempt {attempt} rejected: identical to {duplicate_of} "
                          f"({digest}). No new optimization.", flush=True)
                    direction = (
                        duplicate_retry_focus[(attempt - 1) % len(duplicate_retry_focus)]
                        if duplicate_retry_focus else
                        "Explore a substantially different launch configuration or indexing strategy."
                    )
                    prompt = (
                        f"{base_prompt}\n\n"
                        f"RETRY REQUIRED: RETRY {attempt + 1} OF {args.max_attempts}: previous source was "
                        f"byte-for-byte identical to {duplicate_of}.\n"
                        f"MANDATORY DESIGN EXPERIMENT FOR THIS RETRY: {direction}\n"
                        "Retain exact mathematical semantics, shape/layout correctness and "
                        "bounds masks. Cosmetic differences do not count. "
                        "Return complete Python source only."
                    )
                    continue
                report = feedback(issues)
                print(f"Attempt {attempt} failed structural checks:\n{report}", flush=True)
                prompt = (f"{base_prompt}\n\nRewrite the previous source to address every issue.\n"
                          f"Diagnostics:\n{report}\n\nPrevious source:\n{source}")
        except (OSError, ValueError, RecursionError, RuntimeError, AssertionError) as error:
            record("finished", status="error", error=str(error))
            print(f"Run stopped: {error}")
            return 2
        except KeyboardInterrupt:
            record("finished", status="interrupted")
            return 130

        record("finished", status="attempts_exhausted")
        return 1


def main() -> int:
    import sys
    if "--legacy" not in sys.argv:
        from .drkernel import main as native_main
        return native_main()
    sys.argv.remove("--legacy")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=EVALUATIONS, default=TASK_ID,
                        help="trusted task specification for the candidate")
    parser.add_argument(
        "--validation-profile",
        choices=("legacy_template_v1", GENERAL_PROFILE),
        default="legacy_template_v1",
        help="opt in to general code review; legacy structural gate remains default")
    parser.add_argument("--extract-single-code-block", action="store_true",
                        help="accept one complete Python code block surrounded by prose")
    parser.add_argument("--model", default="qwen2.5-coder:7b-instruct")
    parser.add_argument("--max-attempts", type=int, default=4,
                        help="total snapshots, including the initial generation or seed (default: 4)")
    parser.add_argument("--timeout", type=float, default=300, help="Ollama socket timeout in seconds")
    parser.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    parser.add_argument("--seed", type=Path, help="validate this existing source file as attempt one")
    parser.add_argument("--benchmark-trusted-fixture", action="store_true",
                        help="after a static pass, independently benchmark the fixed reviewed fixture; NEVER runs Qwen code")
    args = parser.parse_args()
    if not 1 <= args.max_attempts <= 20:
        parser.error("--max-attempts must be between 1 and 20")
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 3600:
        parser.error("--timeout must be greater than 0 and at most 3600 seconds")
    try:
        return run(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Could not start candidate generation: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
