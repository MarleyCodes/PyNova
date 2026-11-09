"""Correctness-first AutoKernel v0.28: Qwen tunes parameters, not source.

Generate a reviewed-skeleton Triton candidate from a *strict JSON* proposal:
{"block_size": 256, "num_warps": 4}

Supports manual, JSON-file, local Ollama Qwen, or pinned local HF QLoRA
proposals. A model NEVER writes math, pointer logic, masks, or Python code.
No generated code is imported, compiled, automatically approved or executed.
Existing source-hash human review and Docker GPU acknowledgment still apply.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

from .approval import inspect
from .correctness_templates import (
    VERSION as TEMPLATE_VERSION, SUPPORTED, BLOCK_SIZES, WARP_COUNTS,
    check_parameters, render,
)
from .records import (
    candidate_record, now_utc, register_candidate, register_evaluation_request,
)
from .static_v2 import VERSION as GATE_VERSION
from .task_catalog import BY_ID


def _duplicate_safe_pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate proposal key: {key}")
        obj[key] = value
    return obj


def parse_proposal(response, task_id):
    """Fail closed on free-form code, prose, JSON duplicates or extra fields."""
    if not isinstance(response, str) or len(response.encode("utf-8")) > 4096:
        raise ValueError("Proposal response must be a string no longer than 4096 bytes")
    try:
        data = json.loads(
            response, object_pairs_hook=_duplicate_safe_pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"Non-finite constant {value} not permitted")),
        )
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("Model must return ONLY a strict JSON object, no Markdown or code") from exc
    if not isinstance(data, dict) or set(data) != {"block_size", "num_warps"}:
        raise ValueError("Proposal must have EXACTLY block_size and num_warps")
    return check_parameters(task_id, data["block_size"], data["num_warps"])


def proposal_prompt(task_id):
    from .correctness_templates import _check_task
    spec = _check_task(task_id)
    return (
        "AutoKernel correctness-first optimization task.\n"
        "You are NOT writing Python, Triton, GPU kernels, formulas, or masks. "
        "The host has a trusted implementation for this exact task. "
        "Choose only its launch parameters for potential speed testing.\n"
        f"Task: {task_id} — {spec.description}\n"
        f"Allowed block_size values: {list(BLOCK_SIZES)}.\n"
        f"Allowed num_warps values: {list(WARP_COUNTS)}.\n"
        "Constraint: block_size >= 32 * num_warps.\n"
        "Return EXACTLY one JSON object with two integer keys, nothing else. "
        'Example: {"block_size": 256, "num_warps": 4}\n'
        "This is a proposal only. Correctness must later be independently measured."
    )


def hf_proposal(prompt, *, checkpoint_path, adapter, max_new_tokens=128):
    """Load the chosen local QLoRA adapter for a single bounded JSON proposal."""
    if not 32 <= max_new_tokens <= 256:
        raise ValueError("HF completion budget must be 32-256 tokens")
    from training.rl_pilot import load_model
    import torch
    adapter = Path(adapter)
    weights = adapter / "adapter_model.safetensors"
    if adapter.is_symlink() or weights.is_symlink() or not weights.is_file():
        raise ValueError("HF adapter requires a regular, local safetensors file")
    adapter_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    tokenizer, model, checkpoint = load_model(
        adapter=adapter, checkpoint_path=checkpoint_path)
    model.eval()
    model.config.use_cache = True
    prompt_tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True,
    )
    inputs = torch.tensor([prompt_tokens], device="cuda")
    with torch.no_grad():
        generated = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            do_sample=False, max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    completion = generated[0].tolist()[len(prompt_tokens):]
    response = tokenizer.decode(completion, skip_special_tokens=True).strip()
    if hashlib.sha256(weights.read_bytes()).hexdigest() != adapter_hash:
        raise ValueError("HF adapter weights changed while proposing parameters")
    return response, {**checkpoint, "adapter_sha256": adapter_hash,
                      "adapter_path": str(adapter.resolve())}


def build_candidate(*, task_id, proposal_text, runs_dir, origin,
                    model_id=None, prompt=None, checkpoint=None):
    """Render trusted source, then create only an inert approval-gated run."""
    params = parse_proposal(proposal_text, task_id)
    source = render(task_id, **params)
    runs_dir = Path(runs_dir)
    if runs_dir.is_symlink() or (runs_dir.exists() and not runs_dir.is_dir()):
        raise ValueError("Run root must be a regular directory, not a symlink")
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=runs_dir))

    source_path = run_dir / "attempt-001.py"
    source_path.write_bytes(source.encode("utf-8"))
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    prompt_file = "attempt-001.prompt.txt" if prompt is not None else None
    response_file = "attempt-001.response.txt"
    if prompt_file:
        (run_dir / prompt_file).write_text(prompt, encoding="utf-8")
    (run_dir / response_file).write_text(proposal_text, encoding="utf-8")
    entry = candidate_record(
        run_dir=run_dir, attempt=1, snapshot=source_path.name, source=source,
        issues=[], model=model_id or "fixed_template_parameter_choice",
        seeded=False, prompt_file=prompt_file, response_file=response_file,
        task_id=task_id,
    )
    # The model selected only 2 parameters; it did not generate the Python.
    entry["source_kind"] = "trusted_template_parameter_proposal"
    entry["training_eligible"] = False
    register_candidate(run_dir, entry)
    request = register_evaluation_request(run_dir, entry)
    metadata = {
        "version": "correctness_first_generation_v1",
        "created_at": now_utc(), "task_id": task_id, "origin": origin,
        "model": model_id, "checkpoint": checkpoint,
        "template_version": TEMPLATE_VERSION, "static_gate_version": GATE_VERSION,
        "renderer_sha256": hashlib.sha256(
            Path(__file__).with_name("correctness_templates.py").read_bytes()).hexdigest(),
        "proposal": params,
        "proposal_response_sha256": hashlib.sha256(
            proposal_text.encode("utf-8")).hexdigest(),
        "source_sha256": digest,
        "source_origin": "trusted_constant_template_not_model_python",
        "source_reviewed": False, "candidate_executed": False,
        "gpu_correctness_verified": False,
        "performance_improvement_demonstrated": False,
        "training_eligible": False,
    }
    (run_dir / "constrained_provenance.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    checked = inspect(run_dir)
    if (checked["sha256"] != digest
            or request["source_sha256"] != digest
            or checked["request"]["task_id"] != task_id):
        raise ValueError("Rendered run did not pass existing hash review checks")
    result = {
        "run_dir": str(run_dir), "task_id": task_id, "parameters": params,
        "source_sha256": digest, "manual_review_required": True,
        "gpu_execution": "not_run",
        "next": (
            "Use python -m autokernel.approval inspect RUN_DIR, "
            "personally review source and SHA-256, then separately "
            "approve and acknowledge restricted Docker GPU execution."
        ),
    }
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    show = sub.add_parser("tasks", help="List the narrow trusted task allowlist")
    plan = sub.add_parser("plan", help="Dry-run the fixed template and parameters")
    run = sub.add_parser("generate", help="Create one inert review request")
    for subparser in (plan, run):
        subparser.add_argument("--task", required=True, choices=sorted(SUPPORTED))
        subparser.add_argument("--block-size", type=int)
        subparser.add_argument("--num-warps", type=int)
    run.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    group = run.add_mutually_exclusive_group()
    group.add_argument("--proposal-json", type=Path, help="Path to preexisting two-key JSON")
    group.add_argument("--ollama-model", help="Local Ollama model for JSON parameter proposal")
    group.add_argument("--hf-adapter", type=Path, help="Pinned HF QLoRA adapter directory")
    run.add_argument("--hf-checkpoint", type=Path,
                     help="Pinned HF checkpoint JSON (required with --hf-adapter)")
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--max-new-tokens", type=int, default=128)

    a = p.parse_args(argv)
    if a.command == "tasks":
        print(json.dumps({
            "template_version": TEMPLATE_VERSION,
            "allowed_train_task_ids": sorted(SUPPORTED),
            "reserved_holdout_tasks_supported": False,
            "unreviewed_code_execution": "prohibited",
        }, indent=2))
        return
    if a.command == "plan":
        if a.block_size is None or a.num_warps is None:
            p.error("plan requires --block-size and --num-warps")
        params = check_parameters(a.task, a.block_size, a.num_warps)
        src = render(a.task, **params)
        print(json.dumps({
            "task_id": a.task, "parameters": params, "template": TEMPLATE_VERSION,
            "source_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(),
            "source_reviewed": False, "gpu_executed": False,
        }, indent=2))
        return

    sources = sum([
        a.proposal_json is not None, a.ollama_model is not None,
        a.hf_adapter is not None,
        a.block_size is not None or a.num_warps is not None,
    ])
    if sources != 1:
        p.error("Choose exactly one: manual --block-size/--num-warps, --proposal-json, "
                "--ollama-model or --hf-adapter")
    if a.hf_adapter is None and a.hf_checkpoint is not None:
        p.error("--hf-checkpoint requires --hf-adapter")
    if a.hf_adapter is not None and a.hf_checkpoint is None:
        p.error("--hf-adapter requires --hf-checkpoint")
    if a.block_size is not None or a.num_warps is not None:
        if a.block_size is None or a.num_warps is None:
            p.error("Manual mode needs both --block-size and --num-warps")
        text = json.dumps(check_parameters(a.task, a.block_size, a.num_warps))
        origin, model, prompt, checkpoint = "manual_parameters", None, None, None
    elif a.proposal_json is not None:
        if a.proposal_json.is_symlink() or not a.proposal_json.is_file():
            p.error("Proposal JSON file is missing or symlinked")
        if a.proposal_json.stat().st_size > 4096:
            p.error("Proposal JSON exceeds 4096 bytes")
        text = a.proposal_json.read_text(encoding="utf-8")
        origin, model, prompt, checkpoint = "strict_json_file", None, None, None
    elif a.ollama_model is not None:
        from .ollama import generate
        prompt = proposal_prompt(a.task)
        text = generate(prompt, a.ollama_model, a.timeout)
        origin, model, checkpoint = "ollama_json_only", a.ollama_model, None
    else:
        prompt = proposal_prompt(a.task)
        text, checkpoint = hf_proposal(
            prompt, checkpoint_path=a.hf_checkpoint, adapter=a.hf_adapter,
            max_new_tokens=a.max_new_tokens)
        origin, model = "pinned_hf_qlora_json_only", checkpoint["model"]
    build_candidate(
        task_id=a.task, proposal_text=text, runs_dir=a.runs_dir,
        origin=origin, model_id=model, prompt=prompt, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
