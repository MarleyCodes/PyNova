
from pathlib import Path

from evaluator import evaluate_trusted
from evaluate_trusted import reference, candidate

result = evaluate_trusted(
    reference=reference,
    candidate=candidate,
    candidate_source_file=Path(__file__).parent / "evaluate_trusted.py",
    task_id="elementwise_polynomial_001",
)

print("\n=== EVALUATION RESULT ===")
print("Correct:", result["correctness"]["passed"])
print("Benchmarked sizes:", len(result["benchmarks"]))
