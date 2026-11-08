"""Matched greedy baseline/adapter generation; generated kernels are never imported."""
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
from autokernel.ollama import task_prompt
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def main():
    checkpoint = json.loads((ROOT / "training/base_checkpoint.json").read_text())
    adapter = ROOT / "training/qlora-smoke-bry9lb36/adapter"
    output = Path(tempfile.mkdtemp(prefix="comparison-", dir=ROOT / "training"))
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False,
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    results = []
    for task in ("reduction_sum_001", "normalization_softmax_001"):
        prompt = task_prompt(task)
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt").to("cuda")
        for variant in ("base", "adapter"):
            print("Generating", task, variant, flush=True)
            torch.manual_seed(42)
            started = time.monotonic()
            context = model.disable_adapter() if variant == "base" else contextlib.nullcontext()
            with context, torch.inference_mode():
                tokens = model.generate(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    do_sample=False, max_new_tokens=1536, use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )[0, inputs.shape[1]:]
            response = tokenizer.decode(tokens, skip_special_tokens=True)
            args = SimpleNamespace(runs_dir=ROOT / "autokernel_runs", model=checkpoint["model"],
                                   timeout=300, seed=None, max_attempts=1, task=task)
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                status = run(args, request=lambda *args: response)
            run_dir = Path(capture.getvalue().splitlines()[0].removeprefix("Run directory: "))
            record = {
                "task_id": task, "variant": variant, "run_dir": str(run_dir),
                "static_passed": status == 0, "checkpoint": checkpoint,
                "adapter": str(adapter) if variant == "adapter" else None,
                "generation": {"do_sample": False, "max_new_tokens": 1536, "seed": 42},
                "output_tokens": len(tokens), "hit_token_limit": len(tokens) == 1536,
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
