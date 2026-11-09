"""Read-only batch audit of hash-verified GPU triage samples.

Produces one ZIP containing every complete source file, a Markdown report
and a machine-readable summary. Never imports or executes generated Python.
Heuristic warnings are NOT evidence of safety or mathematical correctness.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from autokernel.approval import inspect
from autokernel.static import validate
from training.rl_gpu_triage import _checked_manifest

VERSION = "rl_batch_source_review_v1"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _name(call):
    if not isinstance(call, ast.Call):
        return None
    f = call.func
    if isinstance(f, ast.Attribute):
        if isinstance(f.value, ast.Name):
            return f.value.id + "." + f.attr
        return f.attr
    return f.id if isinstance(f, ast.Name) else None


def audit_source(source):
    """AST warnings only. No dynamic evaluation or untrusted imports."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [{"code": "syntax", "line": exc.lineno}]
    result = []
    seen = set()

    def warn(code, line):
        if (code, line) not in seen:
            result.append({"code": code, "line": line})
            seen.add((code, line))

    wrappers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "candidate"]
    for wrapper in wrappers:
        for node in ast.walk(wrapper):
            if isinstance(node, ast.Return):
                v = node.value
                if isinstance(v, ast.Name) and v.id == "x":
                    warn("returns_input", node.lineno)
                if (isinstance(v, ast.Call)
                        and isinstance(v.func, ast.Attribute)
                        and isinstance(v.func.value, ast.Name)
                        and v.func.value.id == "x"
                        and v.func.attr in ("to", "cuda", "cpu", "detach", "contiguous")):
                    warn("returns_input", node.lineno)
            if isinstance(node, ast.Call) and _name(node) == "data_ptr":
                warn("raw_tensor_pointer", node.lineno)
                owner = node.func.value
                if (isinstance(owner, ast.Call)
                        and _name(owner) in ("torch.empty", "torch.empty_like",
                                            "torch.zeros", "torch.zeros_like")):
                    warn("temporary_allocation_pointer", node.lineno)
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Subscript)
                    and isinstance(node.func.slice, ast.Tuple)
                    and len(node.func.slice.elts) > 1):
                warn("suspicious_launch_grid", node.lineno)
    if wrappers and "stride(" not in source and ".contiguous(" not in source:
        warn("check_noncontiguous_input", wrappers[0].lineno)
    low = source.lower()
    if "gelu" in low and "erf" in low and not any(
        marker in low for marker in ("libdevice.erf", "tl.erf(")
    ):
        warn("review_handwritten_gelu", None)
    return result


def bundle(*, rollout, manifest_dir, output):
    output = Path(output)
    if output.is_symlink() or output.exists():
        raise ValueError("Bundle output already exists; refusing to overwrite")
    if not output.parent.is_dir() or output.parent.is_symlink():
        raise ValueError("Bundle parent directory must exist and not be a symlink")
    manifest, checked = _checked_manifest(manifest_dir, rollout)
    if not checked:
        raise ValueError("Manifest has no candidates")
    records, sources = [], []
    for index, (candidate, path) in enumerate(checked, 1):
        details = inspect(path)
        raw = (path / details["snapshot"]).read_bytes()
        digest = candidate["source_sha256"]
        if (len(raw) > 1_048_576 or _sha(raw) != digest
                or details["sha256"] != digest):
            raise ValueError("Candidate bytes changed after registration")
        source = raw.decode("utf-8")
        filename = ("sources/%02d_%s_sample%d.py" %
                    (index, candidate["task_id"], candidate["sample_index"]))
        record = {
            "index": index, "task_id": candidate["task_id"],
            "sample_index": candidate["sample_index"],
            "source_sha256": digest, "file": filename,
            "static_issues": [i.code for i in validate(source)],
            "advisory_warnings": audit_source(source),
            "gpu_executed": False, "reviewed": False,
        }
        records.append(record)
        sources.append((filename, raw))
    report = [
        "# AutoKernel: batched source review", "",
        "This is an advisory static audit, NOT a correctness or safety check.",
        "No candidate was executed, imported or approved.", "",
        "## Overview", "",
        "| Task | Static issues | Advisory warnings |",
        "|---|---|---|",
    ]
    for item in records:
        report.append("| %s | %s | %s |" % (
            item["task_id"],
            ", ".join(item["static_issues"]) or "none",
            ", ".join(w["code"] for w in item["advisory_warnings"]) or "none",
        ))
    for item, (filename, raw) in zip(records, sources):
        report.extend([
            "", "## %d. %s (sample %d)" %
                (item["index"], item["task_id"], item["sample_index"]),
            "", "SHA-256: " + item["source_sha256"], "",
            "Warnings are heuristic; lack of warnings is not approval.",
            "", "~~~python", raw.decode("utf-8").rstrip("\n"), "~~~", "",
        ])
    summary = {
        "version": VERSION,
        "original_rollout_sha256": manifest["rollout_sha256"],
        "manifest_sha256": _sha(
            (Path(manifest_dir) / "manifest.json").read_bytes()),
        "candidate_count": len(records),
        "flagged_count": sum(bool(r["advisory_warnings"]) for r in records),
        "records": records, "generated_source_executed": False,
        "source_review_completed": False, "gpu_quality_demonstrated": False,
    }
    try:
        with ZipFile(output, "x", ZIP_DEFLATED) as archive:
            archive.writestr("review.md", "\n".join(report) + "\n")
            archive.writestr("summary.json", json.dumps(
                summary, indent=2, allow_nan=False) + "\n")
            archive.writestr("export_manifest.json", (
                Path(manifest_dir) / "manifest.json").read_bytes())
            for name, raw in sources:
                archive.writestr(name, raw)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    print(json.dumps({
        "status": "created", "path": str(output),
        "candidates": len(records), "advisory_flags": summary["flagged_count"],
        "next": "Upload this one ZIP for a single consolidated review.",
        "generated_code_executed": False,
    }, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollout", required=True, type=Path)
    p.add_argument("--manifest-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    return bundle(rollout=args.rollout, manifest_dir=args.manifest_dir,
                  output=args.output)


if __name__ == "__main__":
    main()
