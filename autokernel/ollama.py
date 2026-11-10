"""Local Ollama requests and source extraction."""

import json
import re
from urllib.request import Request, urlopen

from .task_catalog import BY_ID, EVALUATIONS, POLYNOMIAL_TASK, SOFTMAX_TASK


TASK = """Write complete Python source for output = x*x + 2*x + 1.
Input x is a one-dimensional float32 CUDA tensor. Return a PyTorch CUDA tensor.
Use import torch, import triton, and import triton.language as tl.
Define an undecorated candidate(x) that launches a module-level @triton.jit kernel.
Use tl.program_id and tl.arange for vectorized indexing. Use explicit mask=
on tl.load and tl.store for arbitrary lengths. Handle empty inputs and make x
contiguous if needed. Allocate output with torch.empty_like.
Include only imports and function definitions. Return Python source only."""


def task_prompt(task_id: str) -> str:
    if task_id == POLYNOMIAL_TASK:
        return TASK
    task = BY_ID[task_id]
    evaluation = EVALUATIONS[task_id]
    shapes = tuple(shape for _, shape in evaluation.correctness_cases(task))
    rank = len(task.input_cases[0][0])
    stability = " For softmax, subtract the row maximum before exponentiating." if task_id == SOFTMAX_TASK else ""
    return (
        f"Implement {task.description} in Triton for task {task.task_id}.\n"
        f"Trusted PyTorch {task.signature}: {task.reference_expression}\n"
        f"Input x is a {rank}-dimensional {task.dtype} CUDA tensor. "
        "Return a tensor matching the reference shape, dtype and device without modifying x.\n"
        f"Correctness shapes include {shapes}. Support empty inputs, irregular dimensions, "
        f"and noncontiguous inputs.{stability}\n"
        f"Optimize CUDA Graph replay time versus torch.compile across {evaluation.benchmark_shapes}.\n"
        "Use import torch, import triton, and import triton.language as tl.\n"
        "Define an undecorated candidate(x) that launches a module-level @triton.jit kernel.\n"
        "Use tl.program_id, tl.arange and explicit bounds masks on tl.load and tl.store.\n"
        "Include only imports and function definitions. Return Python source only."
    )



def general_task_prompt(task_id: str) -> str:
    """General Triton program prompt without prescribing one canonical skeleton.

    Source must still have the task's callable entrypoint and a real Triton
    JIT kernel. CUDA correctness is evaluated separately after manual review.
    """
    task = BY_ID[task_id]
    evaluation = EVALUATIONS[task_id]
    shape_examples = tuple(shape for _, shape in evaluation.correctness_cases(task))
    return (
        f"Write complete efficient Triton Python source for {task.description}.\n"
        f"Trusted PyTorch semantics: {task.signature}: {task.reference_expression}\n"
        f"Float32 CUDA inputs. Correctness cases include {shape_examples}.\n"
        "Provide a callable function named candidate with exactly the same "
        "positional arguments as the trusted reference.\n"
        "Implement the computation using one or more Triton JIT kernels; "
        "use PyTorch for allocation only, not as a substitute for the computation.\n"
        "Handle irregular shapes, empty inputs where applicable, and "
        "noncontiguous inputs. You may choose any valid Triton tiling, "
        "launch pattern, imports, helpers, and masking strategy.\n"
        "Output only complete Python source. Do not include Markdown."
    )


def generate(prompt: str, model: str, timeout: float) -> str:
    request_data = {
        "model": model, "prompt": prompt, "stream": False,
        "options": {"temperature": 0.2, "num_predict": 2000},
    }
    # Qwen3.5 defaults to thinking; its thinking tokens can exhaust the
    # prediction budget, leaving response='' and an invalid Python snapshot.
    # Ollama requires 'think' at the TOP LEVEL, not inside 'options'.
    # Preserve historical Qwen2.5 behavior for controlled comparisons.
    if model.lower().startswith("qwen3.5:"):
        request_data["think"] = False
    request = Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(request_data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        payload = response.read(1_048_577)
    if len(payload) > 1_048_576:
        raise ValueError("Ollama response exceeds 1 MiB")
    result = json.loads(payload)
    if not isinstance(result, dict) or not isinstance(result.get("response"), str):
        raise ValueError("Ollama did not return a text response")
    if not result["response"].strip():
        thought = result.get("thinking")
        thinking_chars = len(thought) if isinstance(thought, str) else 0
        raise ValueError(
            f"Ollama returned no final answer for {model} "
            f"(thinking_chars={thinking_chars}, "
            f"done_reason={result.get('done_reason', 'unknown')}); "
            "check thinking mode and output token budget."
        )
    return result["response"]


def extract_source(response: str, *, allow_surrounding_prose: bool = False) -> str:
    source = response.strip()
    if allow_surrounding_prose:
        # Select only an unambiguous, complete Python code block. Any other
        # fence structure remains intact for ordinary syntax validation.
        markers = list(re.finditer(r"(?m)^[ \t]*```[^\r\n]*$", source))
        if len(markers) == 2:
            opening, closing = markers
            if (re.fullmatch(r"[ \t]*```(?:python|py)?[ \t]*\r?", opening.group(), re.IGNORECASE)
                    and re.fullmatch(r"[ \t]*```[ \t]*\r?", closing.group())):
                return source[opening.end():closing.start()].strip("\r\n") + "\n"
        return source + "\n"
    fenced = re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", source, re.DOTALL | re.IGNORECASE)
    return (fenced[1] if fenced else source) + "\n"
