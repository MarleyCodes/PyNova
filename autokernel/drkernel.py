"""Default generation/optimization. Outputs inert source; never imports it."""
import argparse
import ast
import json
from pathlib import Path
import re
import sys
from .native_contracts import TASKS, prompt, validate_source, digest, repair_feedback

PROFILE = Path(__file__).parent / "model_profiles/drkernel_v1.json"


class ResponseError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def extract_response(raw):
    """Select a whole raw module or exactly one closed Python fence; never execute."""
    source = raw.strip()
    if not source:
        raise ResponseError("empty_response", "The model returned no source")
    # Parse raw Python first so Markdown inside Python strings stays intact.
    try:
        ast.parse(source)
    except SyntaxError:
        pass
    else:
        return source, "raw_python"
    blocks = []
    opened = None
    lines = []
    for line in raw.splitlines():
        marker = re.fullmatch(r" {0,3}(`{3,}|~{3,})([^\r\n]*)", line)
        if opened is None:
            if marker:
                fence, label = marker.groups()
                opened = (fence, label.strip().lower())
                lines = []
        elif marker and marker[1][0] == opened[0][0] and len(marker[1]) >= len(opened[0]) and not marker[2].strip():
            blocks.append((opened[1], "\n".join(lines)))
            opened = None
        else:
            lines.append(line)
    if opened is not None:
        raise ResponseError("unclosed_fence", "Unclosed code fence; response may be truncated")
    if len(blocks) > 1:
        raise ResponseError("ambiguous_response", "Multiple code blocks; refusing to select or concatenate them")
    if not blocks:
        raise ResponseError("invalid_response", "Expected raw Python or one complete Python code fence; source may be incomplete")
    label, source = blocks[0]
    if label not in ("", "python", "py", "python3"):
        raise ResponseError("unsupported_fence", "Code fence must be Python or unlabeled")
    if not source.strip():
        raise ResponseError("empty_response", "The code fence is empty")
    return source.strip(), "single_python_fence"


def effective_eos_ids(configured_eos, tokenizer):
    """Include Qwen's assistant message terminator, not just its text EOS.

    Dr. Kernel-8B's generation config uses <|endoftext|>, but its chat template
    closes assistant turns with <|im_end|>. Both must stop generation.
    """
    if configured_eos is None:
        ids = []
    elif isinstance(configured_eos, int) and not isinstance(configured_eos, bool):
        ids = [configured_eos]
    elif isinstance(configured_eos, (tuple, list)):
        ids = list(configured_eos)
    else:
        raise ResponseError("invalid_eos_config", "Unexpected model EOS token configuration")
    if any(type(value) is not int or value < 0 for value in ids):
        raise ResponseError("invalid_eos_config", "EOS token IDs must be nonnegative integers")

    message_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if (type(message_end) is not int or message_end < 0 or
            message_end == getattr(tokenizer, "unk_token_id", None)):
        raise ResponseError(
            "missing_message_end_token",
            "Pinned chat tokenizer did not resolve <|im_end|>; refusing generation",
        )
    # Preserve the model's configured EOS values, add the actual assistant stop,
    # and remove duplicates. Use this exact list both for generate and metadata.
    return list(dict.fromkeys([*ids, message_end]))


def stopping_metadata(token_ids, eos_token_id, max_new_tokens):
    eos_ids = ([eos_token_id] if isinstance(eos_token_id, int) else eos_token_id) or []
    stop_positions = [i for i, token in enumerate(token_ids) if token in eos_ids]
    ended_with_eos = bool(stop_positions and stop_positions[-1] == len(token_ids) - 1)
    # An internal EOS means generation ignored a stop and may include fabricated
    # subsequent conversation turns; never promote that response as candidate.
    continued_after_eos = bool(stop_positions and stop_positions[0] != len(token_ids) - 1)
    return dict(generated_tokens=len(token_ids), eos_token_ids=list(eos_ids),
                first_eos_position=stop_positions[0] if stop_positions else None,
                continued_after_eos=continued_after_eos,
                ended_with_eos=ended_with_eos,
                finish_reason=("continued_after_eos" if continued_after_eos else
                               "eos" if ended_with_eos else
                               "length" if len(token_ids) >= max_new_tokens else "unknown"))


def write_metadata(output, record):
    (output / "generation.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8")


def save_response(output, raw, record):
    """Persist evidence before extraction; a static pass is not approval."""
    (output / "response.txt").write_bytes(raw.encode("utf-8"))
    record.update(response_sha256=digest(raw.encode("utf-8")), stage="extraction")
    write_metadata(output, record)
    if record["finish_reason"] == "length":
        raise ResponseError("token_limit", "Generation reached the token limit without EOS; retry with a larger budget and fresh output directory")
    if record["finish_reason"] == "continued_after_eos":
        raise ResponseError("continued_after_eos", "Generated text continued beyond an assistant end token; rejecting simulated conversation turns")
    source, method = extract_response(raw)
    record.update(extraction=method, stage="structural_validation")
    validate_source(source)
    data = (source + "\n").encode("utf-8")
    (output / "candidate.py").write_bytes(data)
    record.update(source_sha256=digest(data), status="static_pass", stage="complete")
    write_metadata(output, record)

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
    p.add_argument("--parent", type=Path, help="legacy: exactly <run>/candidate.py")
    p.add_argument("--feedback", type=Path, help="legacy: exactly <run>/native_result.json")
    p.add_argument("--parent-run", type=Path,
                   help="reviewed native run with an independently audited GPU receipt")
    a = p.parse_args(argv)
    pin = profile()
    if a.action == "profile":
        print(json.dumps(pin, indent=2)); return 0
    if a.action == "download":
        print(download_snapshot(pin, local_files_only=False)); return 0
    if not 1 <= a.max_new_tokens <= 4096:
        p.error("max-new-tokens must be 1..4096")
    if bool(a.parent) != bool(a.feedback):
        p.error("legacy repair requires both --parent and --feedback")
    if a.parent_run and a.parent:
        p.error("Use --parent-run OR the legacy pair, not both")
    if a.parent:
        if (a.parent.name != "candidate.py" or a.feedback.name != "native_result.json"
                or a.parent.parent != a.feedback.parent):
            p.error("legacy repair must reference candidate.py and native_result.json in the same run")
        a.parent_run = a.parent.parent
    try:
        a.output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(f"Cannot create fresh output directory: {error}", file=sys.stderr)
        return 2
    record = dict(profile=pin, task=a.task, quantization="runtime NF4", seed=9173,
                  max_new_tokens=a.max_new_tokens, executed=False,
                  status="started", stage="setup", messages=[], lineage=None)
    write_metadata(a.output, record)
    try:
        generate_response(a, pin, record)
    except (Exception, KeyboardInterrupt) as error:
        record.update(status="failed", error=dict(
            code=getattr(error, "code", type(error).__name__), message=str(error)))
        if isinstance(error, SyntaxError):
            record["error"].update(lineno=error.lineno, offset=error.offset)
        write_metadata(a.output, record)
        print(f"Generation failed ({record['error']['code']}): {error}. "
              f"Diagnostics: {a.output / 'generation.json'}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 2
    print(a.output / "candidate.py")
    return 0


def download_snapshot(pin, *, local_files_only):
    from huggingface_hub import snapshot_download
    return snapshot_download(pin["model"], revision=pin["revision"],
        local_files_only=local_files_only,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "README.md"])


def generate_response(a, pin, record):
    # Fail closed *before* allocating GPU/model resources if the parent receipt
    # is fabricated, stale, revoked, mismatched or merely an infrastructure error.
    context = None
    if getattr(a, "parent_run", None):
        from .native_repair import prepare_repair
        context = prepare_repair(a.parent_run, a.task)
    snapshot = download_snapshot(pin, local_files_only=True)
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
    messages = context["messages"] if context else [{"role": "user", "content": prompt(a.task)}]
    lineage = context["lineage"] if context else None
    record.update(messages=messages, lineage=lineage, stage="generation")
    write_metadata(a.output, record)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    if inputs.input_ids.shape[1] + a.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Repair context exceeds model window; no silent truncation")
    eos_ids = effective_eos_ids(model.generation_config.eos_token_id, tok)
    record["effective_eos_token_ids"] = eos_ids
    write_metadata(a.output, record)
    torch.manual_seed(9173)
    with torch.inference_mode():
        outputs = model.generate(**inputs, do_sample=False,
                                 max_new_tokens=a.max_new_tokens, eos_token_id=eos_ids)
    tokens = outputs[0, inputs.input_ids.shape[1]:]
    token_ids = tokens.tolist()
    # Record precisely the stop tokens supplied to model.generate.
    record.update(stopping_metadata(token_ids, eos_ids, a.max_new_tokens))
    record["stage"] = "decode"
    (a.output / "response_tokens.json").write_text(json.dumps(token_ids), encoding="utf-8")
    write_metadata(a.output, record)
    raw = tok.decode(tokens, skip_special_tokens=True)
    save_response(a.output, raw, record)

if __name__ == "__main__":
    raise SystemExit(main())

