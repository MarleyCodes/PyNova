"""Additional static rejection checks for *new* correctness-first candidates.

Versioned independently: never alter v0.21-v0.25 historical reward values
or reinterpret already frozen rollout/holdout evidence. AST analysis cannot
prove numerical correctness, kernel compilation, resource safety or speed.
"""
import ast

from .static import Issue

VERSION = "correctness_first_static_v2"


def _call_name(call):
    if not isinstance(call, ast.Call):
        return None
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        return f"{f.value.id}.{f.attr}"
    return None


def _return_is_input(value):
    if isinstance(value, ast.Name):
        return value.id == "x"
    if (isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id == "x"
            and value.func.attr in ("to", "cuda", "cpu", "detach", "contiguous")):
        return True
    return False


def _pointer_offset(expr):
    """Normalize the additive index terms after a pointer base name.

    Handle nested a + b + c ASTs rather than only a + b; this catches the
    two-dimensional identity mapping in the frozen flip-columns example.
    """
    terms = []
    while isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        terms.append(ast.dump(expr.right, include_attributes=False))
        expr = expr.left
    if not isinstance(expr, ast.Name) or not terms:
        return None
    return tuple(reversed(terms))


def inspect_v2(source, *, task_id=None):
    """Return definite/suspected defect warnings without importing source."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [Issue("syntax", exc.msg, exc.lineno)]
    issues = []
    seen = set()

    def emit(code, message, line):
        key = (code, line)
        if key not in seen:
            issues.append(Issue(code, message, line))
            seen.add(key)

    wrapper = next((x for x in tree.body if isinstance(x, ast.FunctionDef)
                    and x.name == "candidate"), None)
    kernels = [x for x in tree.body if isinstance(x, ast.FunctionDef)
               and any(isinstance(d, ast.Attribute)
                       and isinstance(d.value, ast.Name)
                       and d.value.id == "triton" and d.attr == "jit"
                       for d in x.decorator_list)]
    if wrapper is not None:
        for node in ast.walk(wrapper):
            if isinstance(node, ast.Return) and _return_is_input(node.value):
                emit("returns_input", "candidate(x) returns the input, not a distinct computed output.", node.lineno)
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "data_ptr"):
                emit("raw_data_ptr", "Pass a live torch.Tensor directly to Triton; do not pass .data_ptr() integers.", node.lineno)
                owner = node.func.value
                if (isinstance(owner, ast.Call)
                        and _call_name(owner) in (
                            "torch.empty", "torch.empty_like",
                            "torch.zeros", "torch.zeros_like",
                        )):
                    emit("temporary_output_pointer",
                         "A temporary tensor is discarded immediately after .data_ptr(), invalidating ownership.",
                         node.lineno)
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Subscript)
                    and isinstance(node.func.value, ast.Name)
                    and isinstance(node.func.slice, ast.Tuple)
                    and len(node.func.slice.elts) > 1):
                emit("invalid_grid_subscript",
                     "A Triton launch accepts one grid expression: kernel[grid](...), not kernel[grid, options](...).",
                     node.lineno)

    for kernel in kernels:
        constexpr = {
            a.arg for a in kernel.args.args + kernel.args.posonlyargs
            if (isinstance(a.annotation, ast.Attribute)
                and isinstance(a.annotation.value, ast.Name)
                and a.annotation.value.id == "tl"
                and a.annotation.attr == "constexpr")
        }
        loads, stores = [], []
        for node in ast.walk(kernel):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name == "tl.arange" and len(node.args) >= 2:
                end = node.args[1]
                if isinstance(end, ast.Name) and end.id not in constexpr:
                    emit("nonconstexpr_arange",
                         "tl.arange upper bound is a kernel runtime argument or unverified local, not a declared tl.constexpr.",
                         node.lineno)
            if name == "tl.load" and node.args:
                loads.append(node.args[0])
            if name == "tl.store" and node.args:
                stores.append(node.args[0])
        if task_id == "tensor_flip_columns_003":
            # The exact pathological pattern from the frozen training batch:
            # reading and writing matching coordinates cannot implement flip.
            load_offsets = {_pointer_offset(node) for node in loads} - {None}
            store_offsets = {_pointer_offset(node) for node in stores} - {None}
            if load_offsets & store_offsets:
                emit("flip_identity_mapping",
                     "Input and output indexing use identical offsets; reversing columns requires different mappings.",
                     kernel.lineno)

    if task_id == "fusion_affine_gelu_005":
        # A deliberately conservative gate for the *exact* GELU task.
        # Do not accept handwritten erf math solely because it parses.
        if not any(marker in source for marker in (
                "libdevice.erf(", "tl.erf(")):
            emit("unverified_exact_gelu",
                 "Exact GELU requires a reviewed erf implementation and GPU numerical tests.",
                 None)
    return issues
