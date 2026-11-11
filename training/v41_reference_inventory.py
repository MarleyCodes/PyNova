"""CPU-only AST inventory of recovered, UNTRUSTED DR.Kernel PyTorch references.

Never imports, execs, evals, compiles or launches source text. All findings
are syntactic hints, NOT execution permissions or correctness evidence.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

VERSION = "v41_drkernel_model_interface_ast_inventory_v1"
MAX_INPUT_BYTES = 2_000_000_000
MAX_LINE_BYTES = 8_388_608
MAX_SOURCE_BYTES = 1_048_576
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
SPLITS = ("train", "validation", "test")


class InventoryError(ValueError):
    """Fail closed on inconsistent recovered input or output identity."""


def _hash(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _regular(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise InventoryError("Expected regular, non-symlink file: " + str(path))
    return path


def _read_manifest(path: Path) -> dict:
    path = _regular(path)
    if path.stat().st_size > 1_000_000:
        raise InventoryError("Recovery manifest too large")
    try:
        row = json.loads(path.read_text(encoding="utf8"))
    except (UnicodeError, ValueError) as exc:
        raise InventoryError("Invalid recovery manifest") from exc
    if (not isinstance(row, dict)
            or not SHA256.fullmatch(str(row.get("references_jsonl_sha256", "")))
            or type(row.get("records_recovered")) is not int
            or row["records_recovered"] <= 0
            or row.get("reference_trust") != "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY"):
        raise InventoryError("Not a valid, inert v40 recovery manifest")
    return row


def _digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return base + "." + node.attr if base else None
    return None


def _signature(fn: ast.FunctionDef | ast.AsyncFunctionDef | None) -> dict | None:
    if fn is None:
        return None
    a = fn.args
    return {
        "positional_only": [x.arg for x in a.posonlyargs],
        "positional_or_keyword": [x.arg for x in a.args],
        "positional_defaults": len(a.defaults),
        "keyword_only": [x.arg for x in a.kwonlyargs],
        "keyword_only_required": [x.arg for x, value in zip(a.kwonlyargs, a.kw_defaults) if value is None],
        "vararg": a.vararg.arg if a.vararg else None,
        "kwarg": a.kwarg.arg if a.kwarg else None,
        "async": isinstance(fn, ast.AsyncFunctionDef),
        "decorators": [_dotted(x) or "complex_expression" for x in fn.decorator_list],
    }


def _output_forms(fn: ast.AST | None) -> list[str]:
    if fn is None:
        return []
    forms = set()

    class Visit(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
        def visit_AsyncFunctionDef(self, node):
            if node is fn:
                self.generic_visit(node)
        def visit_Lambda(self, node):
            pass
        def visit_Return(self, node):
            x = node.value
            forms.add("none" if x is None or isinstance(x, ast.Constant) and x.value is None
                      else "tuple" if isinstance(x, ast.Tuple)
                      else "list" if isinstance(x, ast.List)
                      else "dict" if isinstance(x, ast.Dict)
                      else "other_expression_unknown_type")
    Visit().visit(fn)
    return sorted(forms)


def _semantic_task_hash(source: str, tree: ast.AST | None) -> str:
    # Match v0.34 task_key's AST normalization, including invalid syntax fallback.
    normalized = source.strip().replace("\r\n", "\n")
    if tree is not None:
        normalized = ast.dump(tree, include_attributes=False)
    else:
        normalized = " ".join(normalized.split())
    return _hash(normalized.encode("utf8"))


def inspect_reference(source: str) -> dict:
    """Read syntax ONLY. Static heuristics deliberately do not infer semantics."""
    if not isinstance(source, str) or len(source.encode("utf8")) > MAX_SOURCE_BYTES:
        raise InventoryError("Invalid/oversized reference")
    # v0.34 task_key parses stripped, CRLF-normalized text; match exactly.
    normalized_source = source.strip().replace("\r\n", "\n")
    try:
        tree = ast.parse(normalized_source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return {
            "syntax_valid": False,
            "syntax_error": type(exc).__name__,
            "task_syntax_hash": _semantic_task_hash(source, None),
            "model_count": 0,
        }

    module_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"]
    module_classes_any = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    model = module_classes[0] if len(module_classes) == 1 else None
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    function_names = {f.name for f in funcs}
    methods = ([n for n in model.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
               if model is not None else [])
    forward_defs = [n for n in methods if n.name == "forward"]
    init_defs = [n for n in methods if n.name == "__init__"]
    forward = forward_defs[0] if len(forward_defs) == 1 else None
    constructor = init_defs[0] if len(init_defs) == 1 else None
    gen_init = [f for f in funcs if f.name == "get_init_inputs"]
    model_base_names = sorted({_dotted(b) or "complex_expression" for c in module_classes for b in c.bases})

    calls = sorted({v for n in ast.walk(tree) if isinstance(n, ast.Call)
                    if (v := _dotted(n.func)) is not None})
    imports = set()
    aliases = {"torch": "torch", "nn": "torch.nn"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                imports.add(item.name)
                aliases[item.asname or item.name.split(".")[0]] = item.name
        elif isinstance(node, ast.ImportFrom):
            imports.add("." * node.level + (node.module or ""))
            for item in node.names:
                aliases[item.asname or item.name] = (node.module or "") + "." + item.name

    def canonical(name: str) -> str:
        head, _, tail = name.partition(".")
        return aliases.get(head, head) + ("." + tail if tail else "")

    canonical_calls = {canonical(v) for v in calls}
    has_parameter = any(v.endswith(".Parameter") and (v.startswith("torch.nn.") or v.startswith("nn."))
                        for v in canonical_calls)
    has_buffer = any(v.endswith(".register_buffer") for v in canonical_calls)
    # Purely lexical: parameters may also be assigned directly or created via helpers.
    submodule_calls = sorted(v for v in canonical_calls
                             if v.startswith("torch.nn.") and
                             v not in {"torch.nn.Parameter", "torch.nn.functional.mish"} and
                             not v.startswith("torch.nn.functional."))
    randomness = sorted(v for v in canonical_calls
                        if v.split(".")[-1] in {
                            "rand", "randn", "randint", "rand_like", "randn_like",
                            "normal", "normal_", "uniform_", "bernoulli", "manual_seed"})
    unsafe_calls = sorted(v for v in canonical_calls
                          if v in {"eval", "exec", "compile", "__import__", "open",
                                   "os.system", "subprocess.run", "subprocess.Popen"}
                          or v.startswith("importlib."))
    callable_args = []
    if len(gen_init) == 1:
        for n in ast.walk(gen_init[0]):
            if isinstance(n, ast.Return) and n.value is not None:
                for x in ast.walk(n.value):
                    if isinstance(x, ast.Name) and x.id in function_names:
                        callable_args.append(x.id)
                    elif isinstance(x, ast.Lambda):
                        callable_args.append("lambda")
    nondefinition = [type(n).__name__ for n in tree.body
                     if not isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef,
                                           ast.FunctionDef, ast.AsyncFunctionDef))]
    return {
        "syntax_valid": True,
        "syntax_error": None,
        "task_syntax_hash": _semantic_task_hash(source, tree),
        "model_count": len(module_classes),
        "top_level_class_count": len(module_classes_any),
        "model_bases_lexical": model_base_names,
        "nn_module_inheritance_lexical": any(
            canonical(x) == "torch.nn.Module" for x in model_base_names),
        "forward_count": len(forward_defs),
        "constructor_count": len(init_defs),
        "forward_signature": _signature(forward),
        "constructor_signature": _signature(constructor),
        "forward_return_forms_lexical": _output_forms(forward),
        "get_inputs_count": sum(f.name == "get_inputs" for f in funcs),
        "get_init_inputs_count": len(gen_init),
        "has_nn_parameter_lexical": has_parameter,
        "has_register_buffer_lexical": has_buffer,
        "submodule_calls_lexical": submodule_calls[:64],
        "random_calls_lexical": randomness[:64],
        "callable_init_arguments_lexical": sorted(set(callable_args)),
        "imports_lexical": sorted(imports)[:64],
        "high_risk_calls_lexical": unsafe_calls[:64],
        "module_level_statements_lexical": nondefinition[:32],
        "classification": (
            "model_interface_present_unreviewed"
            if model and forward and constructor and
               sum(f.name == "get_inputs" for f in funcs) == 1 and len(gen_init) == 1
            else "manual_interface_triage_required"),
    }


def inventory(recovery_directory: Path, output_directory: Path) -> dict:
    recovery_directory = Path(recovery_directory)
    output_directory = Path(output_directory)
    if (output_directory.exists() or output_directory.is_symlink()
            or not output_directory.parent.is_dir()
            or output_directory.parent.is_symlink()):
        raise InventoryError("Output directory must be new under a real existing parent")
    manifest = _read_manifest(recovery_directory / "manifest.json")
    path = _regular(recovery_directory / "references.jsonl")
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise InventoryError("Recovered references exceed 2 GB maximum")
    actual_digest = _digest_file(path)
    if actual_digest != manifest["references_jsonl_sha256"]:
        raise InventoryError("Recovered JSONL SHA-256 differs from pinned recovery manifest")
    seen = set()
    seen_task_hashes = set()
    ids_by_split = Counter()
    counts = Counter()
    records = []
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            if len(raw) > MAX_LINE_BYTES:
                raise InventoryError(f"Oversized row at {line_number}")
            try:
                row = json.loads(raw)
            except (UnicodeError, ValueError) as exc:
                raise InventoryError(f"Invalid JSONL at line {line_number}") from exc
            if not isinstance(row, dict):
                raise InventoryError(f"Non-object row at line {line_number}")
            uid = row.get("upstream_id")
            split = row.get("split")
            source = row.get("python_reference_text")
            if (not isinstance(uid, str) or not re.fullmatch(r"drkernel:[0-9]+", uid)
                    or uid in seen or split not in SPLITS
                    or not isinstance(source, str) or not 24 <= len(source) <= MAX_SOURCE_BYTES
                    or not SHA256.fullmatch(str(row.get("task_group_id", "")))
                    or not SHA256.fullmatch(str(row.get("source_reference_sha256", "")))
                    or not COMMIT.fullmatch(str(row.get("source_revision", "")))
                    or row.get("reference_status") != "inert_upstream_untrusted_not_executable"
                    or row.get("independently_gpu_verified") is not False
                    or row.get("manual_semantics_reviewed") is not False):
                raise InventoryError(f"Invalid or duplicate untrusted reference metadata at {line_number}")
            seen.add(uid)
            seen_task_hashes.add(row["task_group_id"])
            ids_by_split[split] += 1
            if (manifest.get("source_revision") is not None
                    and row["source_revision"] != manifest["source_revision"]):
                raise InventoryError("Source revision differs from v40 recovery manifest: " + uid)
            if _hash(source.encode("utf8")) != row["source_reference_sha256"]:
                raise InventoryError("Reference source SHA mismatch: " + uid)
            result = inspect_reference(source)
            if result["task_syntax_hash"] != row["task_group_id"]:
                raise InventoryError("Task AST hash mismatch: " + uid)
            result.pop("task_syntax_hash")
            entry = {
                "upstream_id": uid,
                "split": split,
                "reference_sha256": row["source_reference_sha256"],
                "task_group_id": row["task_group_id"],
                **result,
                "reference_executed": False,
                "human_reviewed": False,
                "gpu_correctness_verified": False,
                "execution_authorized": False,
            }
            records.append(entry)
            counts["records"] += 1
            for field in ("syntax_valid", "nn_module_inheritance_lexical",
                          "has_nn_parameter_lexical", "has_register_buffer_lexical"):
                if entry.get(field) is True:
                    counts[field] += 1
            if entry.get("model_count") == 1:
                counts["unique_Model"] += 1
            if entry.get("forward_count") == 1:
                counts["unique_forward"] += 1
            if entry.get("get_inputs_count") == 1:
                counts["unique_get_inputs"] += 1
            if entry.get("get_init_inputs_count") == 1:
                counts["unique_get_init_inputs"] += 1
            if entry.get("random_calls_lexical"):
                counts["random_calls_present_lexical"] += 1
            if entry.get("callable_init_arguments_lexical"):
                counts["callable_init_arguments_lexical"] += 1
            if entry.get("high_risk_calls_lexical"):
                counts["high_risk_calls_lexical"] += 1
            if entry.get("module_level_statements_lexical"):
                counts["module_level_statements_lexical"] += 1
            if entry.get("forward_return_forms_lexical") and any(
                    x in ("tuple", "list", "dict") for x in entry["forward_return_forms_lexical"]):
                counts["literal_structured_return_lexical"] += 1
            counts["class_" + entry.get("classification", "syntax_invalid")] += 1
    if counts["records"] != manifest["records_recovered"]:
        raise InventoryError("Record count differs from v40 recovery manifest")
    if (manifest.get("retained_splits") is not None
            and dict(ids_by_split) != {k: v for k, v in manifest["retained_splits"].items() if v}):
        raise InventoryError("Split counts differ from v40 recovery manifest")
    if (manifest.get("unique_reference_task_hashes") is not None and
            len(seen_task_hashes) != manifest["unique_reference_task_hashes"]):
        raise InventoryError("Unique task hash count differs from v40 recovery manifest")
    summary = {
        "version": VERSION,
        "input_references_sha256": actual_digest,
        "input_manifest_sha256": _digest_file(recovery_directory / "manifest.json"),
        "total_records": counts["records"],
        "unique_task_hashes": len(seen_task_hashes),
        "splits": {k: ids_by_split[k] for k in SPLITS},
        "counts": dict(sorted(counts.items())),
        "interpretation": "AST-ONLY LEXICAL INVENTORY; flags are not semantics or safety proofs",
        "reference_code_executed": False,
        "gpu_code_executed": False,
        "human_reviewed": False,
        "gpu_correctness_rewards_issued": False,
        "pilot_execution_enabled": False,
    }
    output_directory.mkdir(exist_ok=False)
    with (output_directory / "inventory.jsonl").open("x", encoding="utf8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    summary["inventory_jsonl_sha256"] = _digest_file(output_directory / "inventory.jsonl")
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", type=Path, required=True,
                        help="v40 recovered-YYYYMMDD directory with manifest.json and references.jsonl")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory; existing directories are never overwritten")
    args = parser.parse_args(argv)
    try:
        result = inventory(args.recovery, args.output)
    except (InventoryError, OSError) as exc:
        parser.exit(2, "Refused to inventory invalid recovery evidence: " + str(exc) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
