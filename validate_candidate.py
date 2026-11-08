
import ast
from pathlib import Path

candidate_file = Path(__file__).parent / "generated_candidate.py"
source = candidate_file.read_text(encoding="utf-8")

print("=== AUTOKERNEL STATIC VALIDATION ===")

try:
    tree = ast.parse(source)
    print("Python syntax: PASSED")
except SyntaxError as error:
    print(f"Python syntax: FAILED — {error}")
    raise SystemExit(1)

functions = {
    node.name
    for node in ast.walk(tree)
    if isinstance(node, ast.FunctionDef)
}

calls = set()

for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(
            func.value, ast.Name
        ):
            calls.add(f"{func.value.id}.{func.attr}")

checks = {
    "candidate(x) wrapper": "candidate" in functions,
    "GPU memory loads": "tl.load" in calls,
    "GPU memory stores": "tl.store" in calls,
}

for name, passed in checks.items():
    status = "PASSED" if passed else "FAILED"
    print(f"{name}: {status}")

if all(checks.values()):
    print("\nBasic structural checks passed.")
else:
    print("\nCandidate rejected by structural checks.")

print("Note: Passing is not proof of correctness or safety.")
