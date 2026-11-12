"""Default generation/optimization. Outputs inert source; never imports it."""
import argparse
import json
from pathlib import Path
import re
from .native_contracts import TASKS, prompt, validate_source, digest, repair_feedback

PROFILE = Path(__file__).parent / "model_profiles/drkernel_v1.json"

def profile():
    data = json.loads(PROFILE.read_text())
    if not re.fullmatch("[0-9a-f]{40}", data["revision"]):
        raise ValueError("Immutable HF revision required")
    return data

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("profile", "download", "generate"), nargs="?", default="profile")
    p.add_argument("--task", choices=TASKS, default="polynomial")
    p.add_argument("--output", type=Path, default=Path("drkernel-run"))
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--parent", type=Path, help="previous source as inert repair context")
    p.add_argument("--feedback", type=Path, help="audited evaluation feedback as inert context")
    a = p.parse_args(argv)
    pin = profile()
    if a.action == "profile":
        print(json.dumps(pin, indent=2)); return 0
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(pin["model"], revision=pin["revision"],
        local_files_only=a.action != "download",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "README.md"])
    if a.action == "download":
        print(snapshot); return 0
    if not 1 <= a.max_new_tokens <= 4096:
        p.error("max-new-tokens must be 1..4096")
    if bool(a.parent) != bool(a.feedback):
        p.error("repair requires both --parent and --feedback")
    a.output.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this NF4 generation profile")
    # Runtime quantization from pinned safetensors; no downloaded executable code.
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
        trust_remote_code=False, device_map={"": 0}, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    messages = [{"role": "user", "content": prompt(a.task)}]
    lineage = None
    if a.parent:
        parent = a.parent.read_text()
        feedback = a.feedback.read_text()
        lineage = dict(parent_sha256=digest(parent.encode()), feedback_sha256=digest(feedback.encode()),
                       parent_run=str(a.parent.resolve().parent))
        messages += [{"role": "assistant", "content": parent},
                     {"role": "user", "content": repair_feedback(feedback)}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    if inputs.input_ids.shape[1] + a.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Repair context exceeds model window; no silent truncation")
    torch.manual_seed(9173)
    with torch.inference_mode():
        outputs = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens)
    raw = tok.decode(outputs[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    (a.output / "response.txt").write_text(raw)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", raw, re.S)
    source = blocks[-1].strip() if blocks else raw.strip()
    validate_source(source)
    (a.output / "candidate.py").write_text(source+"\n")
    (a.output / "generation.json").write_text(json.dumps(dict(profile=pin, task=a.task,
        source_sha256=digest((source+"\n").encode()), messages=messages, lineage=lineage,
        quantization="runtime NF4", seed=9173, max_new_tokens=a.max_new_tokens,
        executed=False), indent=2))
    print(a.output / "candidate.py")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

