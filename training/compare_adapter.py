"""Matched greedy baseline/adapter generation; generated kernels are never imported."""
from dataclasses import asdict
import argparse
import hashlib
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from autokernel.__main__ import run
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "training/evaluation_suite_v2.json")
    parser.add_argument("--variants", nargs="+", choices=("base", "adapter"), default=["base", "adapter"])
    parser.add_argument("--adapter", type=Path, default=ROOT / "training/qlora-smoke-bry9lb36/adapter")
    args = parser.parse_args()
    suite_bytes = args.suite.read_bytes()
    suite = json.loads(suite_bytes)
    extraction = suite.get("source_extraction", "strict_v1")
    if extraction not in ("strict_v1", "single_python_fence_v1"):
        raise ValueError("Unsupported source extraction policy")
    from autokernel.task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION
    task_ids = [item["task_id"] for item in suite.get("tasks", [])]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("Comparison suite needs unique task IDs")
    if suite.get("purpose") == "rl_heldout_v1":
        # This reserved probe is isolated from the RL pilot's SUM_TASK only.
        # Do not use these tasks for RL rollouts after freezing this suite.
        reserved = ("elementwise_clamp_004", "reduction_max_003",
                    "reduction_variance_004")
        if tuple(task_ids) != reserved or any(
                BY_ID[task].task_id == "reduction_sum_001" for task in task_ids):
            raise ValueError("RL held-out suite identity changed")
    elif any(BY_ID[item["task_id"]].split != "validation" for item in suite["tasks"]):
        raise ValueError("Comparison suite must contain validation tasks only")
    if suite["evaluation_version"] != EVALUATION_VERSION:
        raise ValueError("Evaluation version differs from frozen suite")
    for item in suite["tasks"]:
        if json.loads(json.dumps(asdict(EVALUATIONS[item["task_id"]]))) != item["evaluation"]:
            raise ValueError("Evaluation workloads differ from frozen suite")
        if hashlib.sha256(item["prompt"].encode()).hexdigest() != item["prompt_sha256"]:
            raise ValueError("Frozen prompt hash mismatch")
    checkpoint = json.loads((ROOT / "training/base_checkpoint.json").read_text())
    adapter = args.adapter.resolve()
    output = Path(tempfile.mkdtemp(prefix="comparison-", dir=ROOT / "training"))
    # RL adapters contain weights/config only; use the pinned base tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["snapshot"],
                                               local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False,
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    results = []
    for item in suite["tasks"]:
        task = item["task_id"]
        prompt = item["prompt"]
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt").to("cuda")
        for variant in args.variants:
            print("Generating", task, variant, flush=True)
            torch.manual_seed(suite["generation"]["seed"])
            started = time.monotonic()
            context = model.disable_adapter() if variant == "base" else contextlib.nullcontext()
            with context, torch.inference_mode():
                tokens = model.generate(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    do_sample=suite["generation"]["do_sample"], max_new_tokens=suite["generation"]["max_new_tokens"], use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )[0, inputs.shape[1]:]
            response = tokenizer.decode(tokens, skip_special_tokens=True)
            controller_args = SimpleNamespace(runs_dir=ROOT / "autokernel_runs", model=checkpoint["model"],
                                   timeout=300, seed=None, max_attempts=1, task=task,
                                   extract_single_code_block=extraction == "single_python_fence_v1")
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                status = run(controller_args, request=lambda *args: response)
            run_dir = Path(capture.getvalue().splitlines()[0].removeprefix("Run directory: "))
            record = {
                "task_id": task, "variant": variant, "run_dir": str(run_dir),
                "static_passed": status == 0, "checkpoint": checkpoint,
                "source_extraction": extraction,
                "adapter": str(adapter) if variant == "adapter" else None,
                "generation": suite["generation"],
                "suite_sha256": hashlib.sha256(suite_bytes).hexdigest(),
                "output_tokens": len(tokens), "hit_token_limit": len(tokens) == suite["generation"]["max_new_tokens"],
                "elapsed_seconds": time.monotonic() - started,
                "prompt": prompt,
                "note": "Matched Transformers 4-bit base and adapter; not the Ollama quantization.",
            }
            (run_dir / "comparison_provenance.json").write_text(json.dumps(record, indent=2) + "\n")
            results.append(record)
            (output / "generation_results.json").write_text(json.dumps(results, indent=2) + "\n")
            print(run_dir.name, "static_passed", status == 0, "tokens", len(tokens), flush=True)
    print("Comparison", output, flush=True)


if __name__ == "__main__":
    main()
