"""v0.35: frozen Qwen versus trained adapter, equal-budget code generation.

Creates inert generated files, AST/static reports and approval-gated requests.
NEVER imports/executes generated source or awards performance rewards.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile
from datetime import datetime, timezone

from autokernel.task_catalog import BY_ID, EVALUATIONS
from autokernel.static import validate

VERSION = "v35_base_adapter_generation_v1"
# All below are explicitly preexisting AutoKernel validation or test tasks.
PRIMARY_TASKS = (
    "normalization_softmax_001",
    "normalization_logsoftmax_002",
    "normalization_layernorm_003",
    "normalization_rmsnorm_004",
    "matmul_basic_001",
    "matmul_batched_002",
    "matmul_relu_003",
    "matmul_bias_relu_004",
)
# Additional catalog tasks never used in the earlier AutoKernel v0.34 SFT
# *by task ID*; the public DR.Kernel corpus may contain similar problems.
# Thus these are exploratory, NOT guaranteed leakage-free held-out problems.
EXPANSION_TASKS = (
    "elementwise_sigmoid_005", "elementwise_relu_006",
    "elementwise_mish_012", "elementwise_hardswish_013",
    "elementwise_log1p_abs_019", "elementwise_sincos_sum_027",
    "elementwise_clamp_004", "elementwise_silu_002",
    "reduction_abs_sum_005", "reduction_l2_epsilon_006",
    "reduction_mean_square_008", "reduction_max_abs_010",
    "reduction_logsumexp_016", "tensor_transpose_001",
    "tensor_flip_columns_003", "fusion_silu_tanh_007",
)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or symlinked required JSON: " + str(path))
    return json.loads(path.read_text(encoding="utf8"))


def validate_identity(checkpoint_path, report_path):
    """Fail-closed comparison against the actual completed QLoRA run."""
    from training.rl_pilot import resolve_checkpoint
    checkpoint = resolve_checkpoint(checkpoint_path)
    report = read_json(report_path)
    if report.get("status") != "complete":
        raise ValueError("Adapter training report is not complete")
    if report.get("pinned_base") != checkpoint:
        raise ValueError("Adapter was not trained on the requested base checkpoint")
    if not 0 < report.get("train_samples", 0) <= 100000:
        raise ValueError("Training report has no sample count")
    adapter = Path(report_path).parent / "adapter"
    weights = adapter / "adapter_model.safetensors"
    if adapter.is_symlink() or weights.is_symlink() or not weights.is_file():
        raise ValueError("Adapter safetensors weights missing")
    if sha_bytes(weights.read_bytes()) != report.get("adapter_sha256"):
        raise ValueError("Saved adapter checksum differs from report.json")
    cfg = read_json(adapter / "adapter_config.json")
    if cfg.get("peft_type") != "LORA" or cfg.get("task_type") != "CAUSAL_LM":
        raise ValueError("Not a causal LoRA adapter")
    return checkpoint, report, adapter


def prompt_for(task):
    if task.split not in ("validation", "test", "train"):
        raise ValueError("Unsupported split")
    shape_examples = "; ".join(
        ", ".join(str(tuple(shape)) for shape in case)
        for case in task.input_cases[:2])
    return (
        "Implement the operation below as an efficient, complete Triton "
        "Python module. Output only runnable Python source; no Markdown, "
        "no discussion. Include imports, a @triton.jit GPU kernel and a "
        "top-level function candidate(" + ", ".join(
            x.strip() for x in task.signature.removeprefix("reference(")
            .removesuffix(")").split(",")) + ") matching the reference "
        "arguments. You may use PyTorch to allocate the output, but do "
        "not compute the result with torch operations. Handle non-power-of-2 "
        "sizes and arbitrary valid contiguous float32 CUDA input shapes.\n"
        "Task: " + task.description + "\n"
        "Reference signature: " + task.signature + "\n"
        "Reference PyTorch semantics:\n" + task.reference_expression +
        "\nRepresentative input shapes: " + shape_examples +
        "\nProvide the full module."
    )


def extract_source(raw):
    """Extract inert Python source; no eval, import or GPU action."""
    if not isinstance(raw, str) or not raw.strip():
        return "", "empty"
    text = raw.strip()
    blocks = re.findall(
        r"\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}",
        text, flags=re.IGNORECASE | re.DOTALL)
    choices = [text] + [x.strip() for x in blocks]
    for src in choices:
        if not (src.startswith(("import ", "from ", "@"))
                or "\ndef candidate(" in src
                or "\n@triton.jit" in src):
            continue
        try:
            ast.parse(src)
        except (SyntaxError, ValueError):
            continue
        return src + "\n", "parseable"
    return text + "\n", "invalid_python"


def review_static(source, task_id):
    """Static checks are *not* GPU correctness checks."""
    if not source or len(source.encode("utf8")) > 1_048_576:
        return {"python_syntax": False, "candidate_signature": False,
                "auto_kernel_static": False, "issues": ["missing_or_oversize"]}
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"python_syntax": False, "candidate_signature": False,
                "auto_kernel_static": False,
                "issues": [f"SyntaxError line {exc.lineno}"]}
    spec = BY_ID[task_id]
    expected = [x.strip() for x in
                spec.signature.removeprefix("reference(").removesuffix(")").split(",")]
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "candidate"]
    signature = (
        len(functions) == 1
        and [a.arg for a in functions[0].args.args] == expected
        and not functions[0].args.vararg
        and not functions[0].args.kwarg)
    issues = validate(source) if task_id in EVALUATIONS else []
    # The legacy gate is strictly single-argument candidate(x).
    gate_compatible = task_id in EVALUATIONS and expected == ["x"]
    return {
        "python_syntax": True, "candidate_signature": bool(signature),
        "auto_kernel_static": bool(gate_compatible and signature and not issues),
        "issues": [f"{issue.code}: {issue.message}" for issue in issues][:12],
    }


def manifest_for(tasks, checkpoint, report, adapter, n_tokens):
    return {
        "version": VERSION, "created_utc":
            datetime.now(timezone.utc).isoformat(),
        "task_ids": list(tasks),
        "task_catalog_split": {t: BY_ID[t].split for t in tasks},
        "gpu_runner_supported": {t: t in EVALUATIONS for t in tasks},
        "base_checkpoint": checkpoint,
        "training_report_sha256": sha_bytes(
            json.dumps(report, sort_keys=True).encode("utf8")),
        "adapter_sha256": report["adapter_sha256"],
        "adapter_path": str(adapter.resolve()),
        "sampling": {"do_sample": False, "num_beams": 1,
                     "max_new_tokens": n_tokens,
                     "same_prompt_and_decoding": True},
        "generated_source_executed": False,
        "training_reward_eligible": False,
        "contamination_note": (
            "Catalog validation/test status excludes existing AutoKernel "
            "training prompts, but semantic overlap with public DR.Kernel "
            "SFT data is not independently ruled out."),
    }


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8")


def record(out, task_id, model, raw, token_count, terminated, run_root):
    """Write generated code and optional blocked evaluation request."""
    from autokernel.records import (
        candidate_record, register_candidate, register_evaluation_request)
    dest = out / "outputs" / task_id / model
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "response.txt").write_text(raw, encoding="utf8")
    source, parse_status = extract_source(raw)
    (dest / "candidate.py").write_text(source, encoding="utf8")
    status = review_static(source, task_id)
    content_hash = sha_bytes(source.encode("utf8"))
    review = None
    if status["auto_kernel_static"] and terminated:
        run_root.mkdir(exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(
            prefix="run-", dir=run_root))
        (run_dir / "attempt-001.py").write_text(source, encoding="utf8")
        issues = validate(source)
        entry = candidate_record(
            run_dir=run_dir, attempt=1, snapshot="attempt-001.py",
            source=source, issues=issues, model=f"v35_{model}", seeded=False,
            prompt_file=None, response_file=None, task_id=task_id)
        entry["training_eligible"] = False
        register_candidate(run_dir, entry)
        register_evaluation_request(run_dir, entry)
        review = str(run_dir)
    result = {
        "task": task_id, "split": BY_ID[task_id].split,
        "model": model, "generated_tokens": token_count,
        "finished_before_token_budget": bool(terminated),
        "code_extraction": parse_status,
        "static": status, "source_sha256": content_hash,
        "reviewable_run": review, "gpu_correctness": "not_tested",
        "gpu_performance": "not_measured",
        "correctness_reward_eligible": False,
    }
    write_json(dest / "result.json", result)
    return result


def aggregate(output):
    output = Path(output)
    items = []
    for p in sorted((output / "outputs").glob("*/*/result.json")):
        items.append(read_json(p))
    count = Counter((r["model"], "code_parseable")
                    for r in items if r["static"]["python_syntax"])
    count.update((r["model"], "signature_ok")
                 for r in items if r["static"]["candidate_signature"])
    count.update((r["model"], "legacy_gate_accepted")
                 for r in items if r["static"]["auto_kernel_static"])
    models = {}
    for name in ("base", "adapted"):
        rows = [x for x in items if x["model"] == name]
        models[name] = {
            "generated": len(rows),
            "python_syntax": count[name, "code_parseable"],
            "candidate_signature": count[name, "signature_ok"],
            "legacy_gate_accepted": count[name, "legacy_gate_accepted"],
            "gpu_correctness_verified": 0, "speedups_verified": 0,
        }
    return {"models": models, "tasks_with_both_models": sorted(
        set(r["task"] for r in items if r["model"] == "base")
        & set(r["task"] for r in items if r["model"] == "adapted")),
        "is_gpu_capability_improvement_proven": False,
        "note": "AST/static passes are not correctness; run review-gated GPU checks."}


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    checkpoint, report, adapter = validate_identity(
        args.checkpoint, args.training_report)
    tasks = (PRIMARY_TASKS if args.preset == "pilot"
             else PRIMARY_TASKS + EXPANSION_TASKS)
    if len(set(tasks)) != len(tasks):
        raise AssertionError("Duplicate benchmark task")
    if not torch.cuda.is_available():
        raise ValueError("CUDA required to compare models")
    out = args.output
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("Experiment output must be new")
    out.mkdir()
    manifest = manifest_for(tasks, checkpoint, report, adapter, args.max_new_tokens)
    manifest["training_report_sha256"] = sha_bytes(
        args.training_report.read_bytes())
    manifest["seed"] = args.seed
    write_json(out / "manifest.json", manifest)
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["snapshot"], local_files_only=True)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    torch.manual_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False,
        quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa")
    base.eval()
    generated_count = 0
    for name in ("base", "adapted"):
        if name == "adapted":
            model = PeftModel.from_pretrained(
                base, str(adapter), is_trainable=False)
            model.eval()
        else:
            model = base
        for task_id in tasks:
            prompt = prompt_for(BY_ID[task_id])
            location = out / "prompts"
            location.mkdir(exist_ok=True)
            if name == "base":
                (location / (task_id + ".txt")).write_text(
                    prompt + "\n", encoding="utf8")
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True, add_generation_prompt=True,
                return_tensors="pt").to("cuda")
            with torch.no_grad():
                result = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    do_sample=False, num_beams=1,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id)
            suffix = result[0, inputs.shape[-1]:].tolist()
            terminated = bool(suffix) and suffix[-1] == tokenizer.eos_token_id
            raw = tokenizer.decode(suffix, skip_special_tokens=True)
            row = record(out, task_id, name, raw, len(suffix), terminated,
                         out / "review_requests")
            generated_count += 1
            write_json(out / "summary.json", aggregate(out))
            print(f"{generated_count}/{2*len(tasks)} {name}: {task_id} | "
                  f"Python={row['static']['python_syntax']} | "
                  f"gate={row['static']['auto_kernel_static']}", flush=True)
    print("Completed matched model generation; correctness still untested.")
    print("Summary:", out / "summary.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("generate", "status", "audit"))
    p.add_argument("--training-report", type=Path)
    p.add_argument("--checkpoint", type=Path,
                   default=Path("training/base_checkpoint.json"))
    p.add_argument("--preset", choices=("pilot", "expanded"), default="pilot")
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--seed", type=int, default=20261110)
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    if a.command == "status":
        if a.output is None or not (a.output / "manifest.json").is_file():
            p.error("--output must specify an existing v35 experiment")
        summary = aggregate(a.output)
        write_json(a.output / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        return
    if a.training_report is None:
        p.error("--training-report is required for audit and generate")
    checkpoint, report, adapter = validate_identity(
        a.checkpoint, a.training_report)
    if a.command == "audit":
        print("Pinned Qwen:", checkpoint["model"], checkpoint["revision"][:12])
        print("Training:", report["status"],
              "adapter SHA256:", report["adapter_sha256"])
        print("Candidate execution: DISABLED until source review")
        return
    if (a.output is None or not 128 <= a.max_new_tokens <= 4096
            or not 0 <= a.seed <= 2**32 - 1):
        p.error("Missing output or invalid bounded generation settings")
    generate(a)


if __name__ == "__main__":
    main()
