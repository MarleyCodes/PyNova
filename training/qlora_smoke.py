"""Local supervised adapter smoke test. Never executes generated kernel source."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/v09/assisted_pilot/sft_train.jsonl")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 10:
        parser.error("epochs must be between 1 and 10")
    torch.manual_seed(42)
    checkpoint = json.loads((ROOT / "training/base_checkpoint.json").read_text())
    dataset = args.dataset.resolve()
    raw = dataset.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    from autokernel.task_catalog import BY_ID, RESERVED_RL_HOLDOUT
    if not rows:
        raise ValueError("Require a nonempty training-only dataset")
    for row in rows:
        meta = row.get("metadata", {})
        task_id = meta.get("task_id")
        if (task_id not in BY_ID or meta.get("split") != "train"
                or BY_ID[task_id].split != "train"
                or task_id in RESERVED_RL_HOLDOUT):
            raise ValueError("Non-training or reserved RL holdout task in SFT dataset")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["snapshot"], local_files_only=True)
    batches = []
    for row in rows:
        messages = row["messages"]
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if tokens[:len(prefix)] != prefix or len(tokens) <= len(prefix):
            raise ValueError("Chat template does not preserve the assistant boundary")
        if len(tokens) > 1536:
            raise ValueError("Example exceeds smoke-test token budget; refusing silent truncation")
        labels = [-100] * len(prefix) + tokens[len(prefix):]
        batches.append((tokens, labels))
    print("Token lengths", [len(x[0]) for x in batches], flush=True)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False,
        quantization_config=quantization, device_map={"": 0}, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM", bias="none",
    ))
    trainable = [p for p in model.parameters() if p.requires_grad]
    before = {name: value.detach().cpu().clone()
              for name, value in get_peft_model_state_dict(model).items()}
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    losses = []
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step, (tokens, labels) in enumerate(batches * args.epochs, 1):
        inputs = torch.tensor([tokens], device="cuda")
        targets = torch.tensor([labels], device="cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=inputs, labels=targets).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        print(f"Step {step}/{len(batches) * args.epochs} loss={losses[-1]:.4f} gradient_norm={norm:.4f}", flush=True)
    after = {name: value.detach().cpu().clone()
             for name, value in get_peft_model_state_dict(model).items()}
    changed = sum(not torch.equal(before[name], value) for name, value in after.items())
    if not changed:
        raise RuntimeError("Adapter weights did not change")
    output = Path(tempfile.mkdtemp(prefix="qlora-smoke-", dir=ROOT / "training"))
    (output / "training_data.jsonl").write_bytes(raw)
    model.save_pretrained(output / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(output / "adapter")
    model.eval()
    probe = torch.tensor([batches[0][0][:64]], device="cuda")
    with torch.no_grad():
        expected = model(input_ids=probe).logits[:, -1].float().cpu()
    base = model.unload()
    reloaded = PeftModel.from_pretrained(base, output / "adapter", is_trainable=False)
    reloaded.eval()
    restored = get_peft_model_state_dict(reloaded)
    if any(not torch.equal(value, restored[name].detach().cpu()) for name, value in after.items()):
        raise RuntimeError("Reloaded adapter weights differ from saved weights")
    with torch.no_grad():
        actual = reloaded(input_ids=probe).logits[:, -1].float().cpu()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    report = {
        "status": "passed", "purpose": "training plumbing only; model quality not evaluated",
        "checkpoint": checkpoint, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "run_ids": [r["metadata"]["run_id"] for r in rows],
        "examples": len(rows), "epochs": args.epochs, "steps": len(losses), "losses": losses,
        "seed": 42, "learning_rate": 1e-4, "batch_size": 1,
        "lora_rank": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"],
        "token_lengths": [len(x[0]) for x in batches],
        "assistant_only_loss": True, "changed_adapter_tensors": changed,
        "reload_weights_exact": True, "reload_logits_match": True,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print("Saved", output, flush=True)


if __name__ == "__main__":
    main()
