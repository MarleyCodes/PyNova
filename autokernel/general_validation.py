"""General, *non-executing* Triton preflight for model-authored programs.

This intentionally does NOT enforce AutoKernel's historical single-template
kernel shape (mandatory tl.arange/masks, fixed import aliases, launch patterns).
It checks only whether an ordinary Python module has the task entrypoint and
can be sent to an *explicit manual source review*. A passing result means
neither safe to execute nor mathematically correct, and never authorizes GPU
work. The independent Docker worker remains the correctness authority.
"""
import ast
from dataclasses import dataclass, asdict

from .task_catalog import BY_ID

GENERAL_PROFILE = "triton_general_v1"
MAX_SOURCE_BYTES = 1_048_576


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    line: int | None = None


def expected_parameters(task_id: str) -> list[str]:
    """Derive exact positional input names from the versioned trusted task."""
    if task_id not in BY_ID:
        raise ValueError("Unknown AutoKernel task: " + str(task_id))
    signature = BY_ID[task_id].signature
    if not (signature.startswith("reference(") and signature.endswith(")")):
        raise ValueError("Invalid trusted catalog signature")
    return [arg.strip() for arg in signature[10:-1].split(",") if arg.strip()]


def _dotted(node):
    """Resolve simple lexical attribute names; never resolve/import Python code."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        root = _dotted(node.value)
        return f"{root}.{node.attr}" if root else None
    return None


def _imports(tree):
    """Identify lexical aliases of Triton (only to issue useful diagnostics)."""
    triton_aliases, language_aliases, decorators = set(), set(), set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "triton":
                    triton_aliases.add(bound)
                elif alias.name == "triton.language":
                    if alias.asname:
                        language_aliases.add(bound)
                    else:
                        triton_aliases.add("triton")
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "triton":
                for alias in node.names:
                    if alias.name == "language":
                        language_aliases.add(alias.asname or "language")
                    elif alias.name == "jit":
                        decorators.add(alias.asname or "jit")
            if node.module == "triton.language":
                language_aliases.update(
                    alias.asname or alias.name for alias in node.names)
    return triton_aliases, language_aliases, decorators


def _jit_function_names(tree, triton_aliases, direct_jit):
    jit = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for d in node.decorator_list:
            target = d.func if isinstance(d, ast.Call) else d
            name = _dotted(target)
            if name in direct_jit or any(
                    name == f"{alias}.jit" for alias in triton_aliases):
                jit.add(node.name)
    return jit


def validate_general(source: str, task_id: str) -> dict:
    return inspect_general(source, expected_parameters(task_id), task_id)


def inspect_general(source: str, expected: list[str], task_id: str) -> dict:
    """Review eligibility only; no imports, eval, candidate execution or GPU use.

    Only blocking requirements: bounded UTF-8 valid syntax and exactly one
    public synchronous function with the exact task positional inputs.
    Optional keyword-only arguments are permitted if they all have defaults.
    No hard-coded requirements on tiling, masks, imports, alias choice, or
    kernel launch layout. Those are assessed by execution after human approval.
    """
    failures, warnings = [], []
    result = {
        "profile": GENERAL_PROFILE,
        "task_id": task_id,
        "expected_parameters": expected,
        "python_syntax": False,
        "candidate_signature": False,
        "triton_evidence": False,
        "review_eligible": False,
        "gpu_correctness": "not_tested",
        "performance": "not_measured",
        "blocking_issues": [],
        "advisories": [],
    }

    if not isinstance(source, str):
        failures.append(Diagnostic("not_text", "Source must be UTF-8 Python text"))
    else:
        try:
            data = source.encode("utf8")
        except UnicodeEncodeError:
            failures.append(Diagnostic("invalid_unicode", "Source is not valid UTF-8"))
        else:
            if not data or len(data) > MAX_SOURCE_BYTES:
                failures.append(Diagnostic("missing_or_oversize", "Source must be 1 byte to 1 MiB"))
    if failures:
        result["blocking_issues"] = [asdict(x) for x in failures]
        return result

    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        failures.append(Diagnostic(
            "syntax", str(exc)[:300], getattr(exc, "lineno", None)))
        result["blocking_issues"] = [asdict(x) for x in failures]
        return result
    result["python_syntax"] = True

    wrappers = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "candidate"
    ]
    if len(wrappers) != 1:
        failures.append(Diagnostic(
            "entrypoint", "Exactly one module-level candidate(...) function required"))
    else:
        fn = wrappers[0]
        args = fn.args
        present = [a.arg for a in args.posonlyargs + args.args]
        if (isinstance(fn, ast.AsyncFunctionDef) or present != expected
                or args.vararg is not None or args.kwarg is not None
                or any(default is None for default in args.kw_defaults)):
            failures.append(Diagnostic(
                "signature",
                f"Use synchronous candidate({', '.join(expected)}) as callable entrypoint",
                fn.lineno))
        else:
            result["candidate_signature"] = True
            # Advisory, not a gate: nested returns and control flow are hard to
            # prove statically. Non-standard but correct wrappers can be used.
            if not any(isinstance(n, ast.Return) for n in ast.walk(fn)):
                warnings.append(Diagnostic(
                    "no_return_detected", "No explicit return in candidate", fn.lineno))

    triton_aliases, language_aliases, direct_jit = _imports(tree)
    jits = _jit_function_names(tree, triton_aliases, direct_jit)
    result["triton_evidence"] = bool(jits)
    if not jits:
        warnings.append(Diagnostic(
            "triton_kernel_not_detected",
            "No recognizable @triton.jit kernel; inspect manually. "
            "This is not a proof of invalidity."))

    # Advisory-only checks: useful known mistakes, not speculative blockers.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = _dotted(node.func)
        if callee is None:
            continue
        if any(callee in (f"{alias}.tid", f"{alias}.load", f"{alias}.store")
               for alias in triton_aliases):
            warnings.append(Diagnostic(
                "suspicious_triton_api",
                f"{callee} is not a standard Triton GPU API; "
                "tl.program_id/tl.load/tl.store may be intended",
                node.lineno))
        if any(callee.startswith(f"{alias}.") for alias in language_aliases):
            if callee.split(".")[-1] == "tid":
                warnings.append(Diagnostic(
                    "suspicious_triton_api", f"{callee} is not a standard tl API",
                    node.lineno))
        if callee in {"eval", "exec", "compile", "__import__", "os.system",
                      "subprocess.run", "subprocess.Popen"}:
            warnings.append(Diagnostic(
                "review_high_risk_call", f"Manually inspect call to {callee}",
                node.lineno))

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in jits:
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and (
                        (_dotted(call.func) or "").startswith("torch.")):
                    warnings.append(Diagnostic(
                        "torch_inside_triton_kernel",
                        "PyTorch operations normally cannot execute inside @triton.jit",
                        call.lineno))

    result["blocking_issues"] = [asdict(x) for x in failures]
    result["advisories"] = [asdict(x) for x in warnings[:64]]
    result["review_eligible"] = not failures
    return result
