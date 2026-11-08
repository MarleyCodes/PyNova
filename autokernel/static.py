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
        kernels = {name: kernels[name] for name in sorted(launched)}

    for kernel in kernels.values():
        calls = [node for node in function_body(kernel) if isinstance(node, ast.Call)]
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
