"""Check the source shape expected by this specific Triton task."""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    line: int | None = None


IMPORTS = {
    "torch": "torch",
    "triton": "triton",
    "tl": "triton.language",
}


def validate(source: str) -> list[Issue]:
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [Issue("syntax", error.msg, error.lineno)]

    issues = []
    imports = {}
    functions = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                binding = alias.asname or alias.name.split(".")[0]
                if IMPORTS.get(binding) == alias.name:
                    imports[binding] = alias.name
                else:
                    issues.append(Issue("unexpected_import", f"Remove import {alias.name}.", node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.module == "triton" and not node.level:
            for alias in node.names:
                if alias.name == "language" and alias.asname == "tl":
                    imports["tl"] = "triton.language"
                else:
                    issues.append(Issue("unexpected_import", "Use import triton.language as tl.", node.lineno))
        elif isinstance(node, ast.FunctionDef):
            if node.name in functions or node.name in IMPORTS:
                issues.append(Issue("duplicate_binding", f"Rename duplicate or reserved name {node.name}.", node.lineno))
            functions[node.name] = node
        elif not (node is tree.body[0] and isinstance(node, ast.Expr)
                  and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            issues.append(Issue("module_statement", "Keep only imports, function definitions and an optional docstring at module scope.", node.lineno))

    for binding, module in IMPORTS.items():
        if binding not in imports:
            statement = f"import {module} as tl" if binding == "tl" else f"import {module}"
            issues.append(Issue("missing_import", f"Add {statement}."))

    wrapper = functions.get("candidate")
    kernels = {
        name: function for name, function in functions.items()
        if name != "candidate" and any(path(decorator) == "triton.jit" for decorator in function.decorator_list)
    }
    if wrapper is None:
        issues.append(Issue("wrapper", "Define candidate(x) at module scope."))
    else:
        args = wrapper.args
        if ([arg.arg for arg in args.posonlyargs + args.args] != ["x"]
                or args.vararg or args.kwarg or args.kwonlyargs or args.defaults
                or wrapper.decorator_list):
            issues.append(Issue("wrapper_signature", "Use an undecorated candidate(x) with one argument.", wrapper.lineno))
        body = list(function_body(wrapper))
        if not any(isinstance(node, ast.Return) and node.value is not None for node in body):
            issues.append(Issue("wrapper_return", "Return the output tensor from candidate(x).", wrapper.lineno))
        launched = {
            node.func.value.id for node in body
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name) and node.func.value.id in kernels
        }
        if not launched:
            issues.append(Issue("launch", "Launch a module-level @triton.jit kernel with kernel[grid](...).", wrapper.lineno))
        issues.extend(check_wrapper_calls(wrapper, kernels))
        kernels = {name: kernels[name] for name in sorted(launched)}

    for kernel in kernels.values():
        # Triton tensors do not support NumPy-style dynamic boolean
        # compression (e.g. offsets = offsets[offsets < n]). Preserve
        # vector lanes and mask tl.load/tl.store instead.
        for node in function_body(kernel):
            if (isinstance(node, ast.Subscript) and
                    isinstance(node.slice, (ast.Compare, ast.BoolOp))):
                issues.append(Issue(
                    "dynamic_boolean_indexing",
                    "Do not dynamically filter Triton tensor lanes; keep tl.arange "
                    "offsets intact and use masked tl.load/tl.store.",
                    node.lineno,
                ))
        calls = [node for node in function_body(kernel) if isinstance(node, ast.Call)]
        for call in calls:
            if (path(call.func) == "tl.exp"
                    and any(keyword.arg == "mask" for keyword in call.keywords)):
                issues.append(Issue(
                    "unsupported_triton_keyword",
                    "tl.exp does not accept mask=; mask tl.load/tl.store instead.",
                    call.lineno,
                ))
        for operation in ("program_id", "arange", "load", "store"):
            matches = [call for call in calls if path(call.func) == f"tl.{operation}"]
            if not matches:
                issues.append(Issue(f"missing_{operation}", f"Use tl.{operation} in {kernel.name}.", kernel.lineno))
            if operation in {"load", "store"}:
                for call in matches:
                    if not any(keyword.arg == "mask" and not isinstance(keyword.value, ast.Constant)
                               for keyword in call.keywords):
                        issues.append(Issue("mask", f"Pass a bounds expression as mask= to tl.{operation}.", call.lineno))
    return issues



# These checks reject identifiable API and launch mistakes. They cannot prove
# mathematical correctness; only the reviewed GPU evaluator can do that.
TRITON_LAUNCH_OPTIONS = frozenset({
    "num_warps", "num_stages", "num_ctas", "enable_fp_fusion", "maxnreg",
    "launch_cooperative_grid",
})


def check_wrapper_calls(wrapper: ast.FunctionDef,
                        kernels: dict[str, ast.FunctionDef]) -> list[Issue]:
    issues = []
    nodes = list(function_body(wrapper))
    tuple_bindings = set()
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple):
            tuple_bindings.update(
                target.id for target in node.targets if isinstance(target, ast.Name)
            )
        elif (isinstance(node, ast.AnnAssign)
              and isinstance(node.target, ast.Name)
              and isinstance(node.value, ast.Tuple)):
            tuple_bindings.add(node.target.id)

    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr == "ptr":
            issues.append(Issue(
                "tensor_ptr",
                "PyTorch tensors do not have a .ptr() method; pass the tensor directly.",
                node.lineno,
            ))
        if not isinstance(node.func, ast.Subscript):
            continue
        target = node.func.value
        if not isinstance(target, ast.Name) or target.id not in kernels:
            continue

        grid = node.func.slice
        if (isinstance(grid, ast.Tuple) and len(grid.elts) == 1
                and isinstance(grid.elts[0], ast.Name)
                and grid.elts[0].id in tuple_bindings):
            issues.append(Issue(
                "nested_grid",
                "The grid variable is already a tuple: use kernel[grid](...), "
                "not kernel[(grid,)](...).",
                node.lineno,
            ))

        kernel = kernels[target.id]
        ordered_parameters = [
            arg.arg for arg in kernel.args.posonlyargs + kernel.args.args
        ]
        parameters = set(ordered_parameters)
        # A syntactically valid launch can still omit required constexpr
        # parameters. Triton would fail when the generated kernel is run.
        if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
                keyword.arg is None for keyword in node.keywords):
            issues.append(Issue(
                "dynamic_launch_args",
                "Pass explicit kernel launch arguments; *args/**kwargs cannot "
                "be statically checked.",
                node.lineno,
            ))
        else:
            supplied = set(ordered_parameters[:len(node.args)])
            supplied.update(
                keyword.arg for keyword in node.keywords if keyword.arg in parameters
            )
            required_count = len(ordered_parameters) - len(kernel.args.defaults)
            missing = [name for name in ordered_parameters[:required_count]
                       if name not in supplied]
            if missing:
                issues.append(Issue(
                    "missing_launch_argument",
                    "Required Triton kernel argument(s) absent from launch: "
                    + ", ".join(missing) + ".",
                    node.lineno,
                ))
            if len(node.args) > len(ordered_parameters):
                issues.append(Issue(
                    "excess_launch_arguments",
                    "Too many positional arguments for the Triton kernel.",
                    node.lineno,
                ))
        for keyword in node.keywords:
            if (keyword.arg is not None
                    and keyword.arg not in parameters
                    and keyword.arg not in TRITON_LAUNCH_OPTIONS):
                issues.append(Issue(
                    "launch_keyword",
                    f"Unknown launch argument {keyword.arg!r} for {target.id}; "
                    "use a declared kernel parameter or a valid Triton launch option.",
                    node.lineno,
                ))
    return issues


def path(node: ast.expr) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def function_body(function: ast.FunctionDef):
    pending = list(reversed(function.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        pending.extend(reversed(list(ast.iter_child_nodes(node))))


def feedback(issues: list[Issue]) -> str:
    return "\n".join(
        f"- [{issue.code}] " + (f"Line {issue.line}: " if issue.line else "") + issue.message
        for issue in issues
    )
