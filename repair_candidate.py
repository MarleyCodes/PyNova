
import ast
import json
import urllib.request
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

MODEL = "qwen2.5-coder:7b-instruct"

PROJECT_DIR = Path(__file__).resolve().parent

original_file = PROJECT_DIR / "generated_candidate_v3.py"
repaired_file = PROJECT_DIR / "generated_candidate_v4.py"


# ==========================================
# STATIC VALIDATION
# ==========================================

def validate(source):
    issues = []

    # 1. Check Python syntax
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"Invalid Python syntax: {error}"]

    # 2. Find function definitions
    functions = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    if "candidate" not in functions:
        issues.append("Missing candidate(x) wrapper.")

    # 3. Find function calls
    calls = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func

            if isinstance(func, ast.Attribute):
                if isinstance(func.value, ast.Name):
                    calls.add(
                        f"{func.value.id}.{func.attr}"
                    )

    # 4. Check Triton GPU operations
    if "tl.load" not in calls:
        issues.append(
            "Missing tl.load for GPU memory access."
        )

    if "tl.store" not in calls:
        issues.append(
            "Missing tl.store for GPU memory writes."
        )

    if "tl.arange" not in calls:
        issues.append(
            "The kernel must use vectorized GPU indexing. "
            "Each GPU program should process BLOCK_SIZE elements. "
            "Generate offsets using tl.arange(0, BLOCK_SIZE). "
            "Combine these offsets with tl.program_id(0) "
            "to calculate global indices. "
            "Use those indices in tl.load and tl.store, "
            "masking any indices exceeding n_elements."
        )

    # 5. Check required imports
    imported_names = set()

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                imported_names.add(name)

        elif isinstance(node, ast.ImportFrom):
            if node.module == "triton":
                for alias in node.names:
                    if alias.name == "language" and (
                        alias.asname == "tl"
                    ):
                        imported_names.add("tl")

    required_imports = {
        "torch": "import torch",
        "triton": "import triton",
        "tl": "import triton.language as tl",
    }

    for name, statement in required_imports.items():
        if name not in imported_names:
            issues.append(
                f"Missing required import: {statement}"
            )

    return issues


# ==========================================
# LOAD ORIGINAL CANDIDATE
# ==========================================

if not original_file.exists():
    raise SystemExit(
        f"Candidate file not found: {original_file}"
    )

source = original_file.read_text(encoding="utf-8")
issues = validate(source)

print("=== ORIGINAL VALIDATION ===")

if not issues:
    print("No structural problems detected.")
    print("Note: This does NOT prove correctness.")
    raise SystemExit(0)

for issue in issues:
    print("FAILED:", issue)


# ==========================================
# GENERATE FEEDBACK
# ==========================================

feedback = "\n".join(
    f"- {issue}" for issue in issues
)

prompt = f"""
You are an expert NVIDIA GPU performance engineer
specializing in Python, PyTorch, CUDA, and Triton.

Your previous implementation failed static validation.

ORIGINAL CODE:
{source}

VALIDATION FEEDBACK:
{feedback}

TASK:
Rewrite the implementation to fix ALL identified problems.

REQUIREMENTS:
- Preserve the operation: output = x*x + 2*x + 1
- Input: one-dimensional float32 CUDA tensor
- Use @triton.jit for the GPU kernel
- Use vectorized Triton operations
- Correctly handle arbitrary input lengths
- Mask all out-of-bounds memory accesses
- Include ALL necessary Python imports
- Provide a wrapper named candidate(x)
- The wrapper must return a PyTorch CUDA tensor
- Avoid unnecessary GPU memory initialization
- Do not include unused kernel parameters
- Return complete Python source code only
- Do not include Markdown or explanations

Carefully review the validation feedback.
Do not repeat the previous mistakes.
"""


# ==========================================
# REQUEST REPAIR FROM LOCAL MODEL
# ==========================================

payload = {
    "model": MODEL,
    "prompt": prompt,
    "stream": False,
    "options": {
        "temperature": 0.2,
        "num_predict": 2000,
    },
}

print("\nAsking local Qwen model to repair the code...")

request = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)

try:
    with urllib.request.urlopen(
        request, timeout=300
    ) as response:
        result = json.load(response)

except Exception as error:
    raise SystemExit(
        f"Ollama request failed: {error}"
    )

code = result["response"].strip()


# ==========================================
# CLEAN MODEL OUTPUT
# ==========================================

if code.startswith("```"):
    lines = code.splitlines()[1:]

    if lines and lines[-1].strip() == "```":
        lines.pop()

    code = "\n".join(lines).strip()


# ==========================================
# SAVE REPAIRED CANDIDATE
# ==========================================

repaired_file.write_text(
    code + "\n",
    encoding="utf-8",
)

print("\n=== REPAIRED CANDIDATE ===")
print(code)


# ==========================================
# VALIDATE REPAIRED CANDIDATE
# ==========================================

print("\n=== NEW VALIDATION ===")

new_issues = validate(code)

if new_issues:
    for issue in new_issues:
        print("FAILED:", issue)

    print("\nCandidate still has structural problems.")

else:
    print("All structural checks PASSED!")

print("\nSaved to:", repaired_file)
print("Generated code has NOT been executed.")
print("Static validation does NOT guarantee correctness.")
