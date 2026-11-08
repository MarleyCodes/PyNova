
import json
import urllib.request

url = "http://localhost:11434/api/generate"

request_data = {
    "model": "qwen2.5-coder:7b-instruct",
    "prompt": (
        "Write a Python function that efficiently "
        "calculates the sum of squares of a NumPy array. "
        "Return only Python code."
    ),
    "stream": False,
}

request = urllib.request.Request(
    url,
    data=json.dumps(request_data).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)

with urllib.request.urlopen(request, timeout=180) as response:
    result = json.load(response)

print("=== QWEN GENERATED CODE ===")
print(result["response"])

print("\n=== PERFORMANCE ===")
print(f"Generation time: {result['eval_duration'] / 1e9:.2f} s")
print(f"Tokens generated: {result['eval_count']}")
