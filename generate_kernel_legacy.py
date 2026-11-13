
import json
import urllib.request
from pathlib import Path

MODEL = "qwen2.5-coder:7b-instruct"

PROMPT = """
You are an expert NVIDIA GPU performance engineer.

Generate a complete Python implementation using
PyTorch and Triton for this mathematical operation:

    output = x * x + 2 * x + 1

Requirements:
- Input is a 1D float32 CUDA tensor.
- Output must match the PyTorch reference.
- Use @triton.jit for the GPU kernel.
- Handle arbitrary input lengths using a mask.
- Include all imports.
- Provide a wrapper named candidate(x).
- Return only executable Python source code.
- No explanations or Markdown code fences.
"""

request_data = {
    "model": MODEL,
    "prompt": PROMPT,
    "stream": False,
    "options": {
        "temperature": 0.2,
        "num_predict": 1200,
    },
}

request = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps(request_data).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)

print("Generating Triton kernel...")

with urllib.request.urlopen(request, timeout=300) as response:
    result = json.load(response)

code = result["response"].strip()

# Remove Markdown fences if the model includes them.
if code.startswith("```"):
    lines = code.splitlines()
    lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    code = "\n".join(lines)

output_file = Path("generated_candidate.py")
output_file.write_text(code + "\n", encoding="utf-8")

print(f"\nSaved generated code to: {output_file}")
print(f"Tokens generated: {result.get('eval_count', 'N/A')}")
print("\n=== GENERATED CODE ===")
print(code)
