"""Optional smoke test of the fixed, manually reviewed Triton fixture.

Never imports a generated candidate, and never interprets its snapshot path.
"""

from pathlib import Path

from .records import SCHEMA_VERSION, TASK_ID, append_jsonl, now_utc


def run_trusted_fixture(run_dir: Path) -> dict:
    # Deliberately lazy: the normal AutoKernel loop retains stdlib-only imports.
    from evaluate_trusted import candidate, reference
    from evaluator import evaluate_trusted

    project = Path(__file__).resolve().parent.parent
    original = evaluate_trusted(
        reference=reference,
        candidate=candidate,
        candidate_source_file=project / "evaluate_trusted.py",
        task_id=TASK_ID,
        results_file=run_dir / "trusted_fixture_raw.jsonl",
    )
    correctness = original.get("correctness", {})
    successful = correctness.get("passed") is True and bool(original.get("benchmarks"))
    result = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "trusted_fixture_evaluation",
        "timestamp": now_utc(),
        "run_id": run_dir.name,
        "task_id": TASK_ID,
        "source_kind": "trusted_fixture",
        "model_generated": False,
        "model_candidate_evaluated": False,
        "status": "evaluated" if successful else "correctness_failed",
        "source_sha256": original["source_sha256"],
        "gpu": original.get("gpu"),
        "pytorch": original.get("pytorch"),
        "triton": original.get("triton"),
        "correctness": correctness,
        "benchmarks": original.get("benchmarks", []),
        "training_eligible": False,
        "curation_status": "unreviewed_for_training",
        "benchmark_method": "cuda_graph",
    }
    append_jsonl(run_dir / "experiment_records.jsonl", result)
    return result
