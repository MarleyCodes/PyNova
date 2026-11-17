"""v52 frozen-four TRAIN-only generation. Inert responses; never imports candidate code.

Verifies the v52 GPU source-fixture freeze, exact 12-source handoff and
four source identities. Reuses the v47 experimental prompt-B protocol and
pinned NF4 local Dr. Kernel-8B snapshot. Does not evaluate or reward outputs.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import stat
import time
import zipfile

from training.v47_sft_dataset import PROMPT
from training.v47_generation_ab import (
    ADVICE, MARKER, MODEL, REVISION, digest, syntax_status, variant,
)

FREEZE_SHA = "33b85b8b314c74b8237010c039cc29c36b7e5d6d7f99578c5f263ed4613c1e2a"
DRAFT_SHA = "8921d89088b88b5a17c5d8488febbb1d53f6bae653df08d1bb4b0d5dc04e1ec8"
PACKET_SHA = "3be9450d01f10633d38d5b8ddadb0af6e60b2cdc0439476edc829a537352a70e"
SELECTION_SHA = "1751ab45790a1eed6669011cb403433082c2fc28ce10e145b7f1ad0d0ffb2835"
PACKET_MANIFEST_SHA = "e01075ce958740ae517df664e4d7e009a8a756832d773e72d7435d4da10f76d1"
TASKS = ("drkernel:6016", "drkernel:8430", "drkernel:7968", "drkernel:270")
MAX_SOURCE_BYTES = 100_000
SCHEMA = "pynova_v52_four_frozen_inert_generation_v1"


def safe_bytes(path: Path, limit: int) -> bytes:
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > limit:
        raise ValueError(f"Missing, symlinked or oversized input: {path}")
    return path.read_bytes()


def load_source_bundle(freeze_path: Path, packet_path: Path):
    freeze_blob = safe_bytes(freeze_path, 100_000)
    if digest(freeze_blob) != FREEZE_SHA:
        raise ValueError("Frozen source-fixture contract SHA drift")
    freeze = json.loads(freeze_blob)
    if (freeze.get("schema_version") != "pynova_v52_frozen_cuda_source_fixture_contract_v1"
            or freeze.get("contract_frozen") is not True
            or freeze.get("candidate_execution_authorized") is not False
            or freeze.get("candidate_executed") is not False
            or freeze.get("sft_training_eligible") is not False
            or freeze.get("trusted_gpu_replay_events_reconciled") != 64
            or freeze.get("original_draft_contract_sha256") != DRAFT_SHA
            or freeze.get("source_packet_sha256") != PACKET_SHA
            or tuple(freeze.get("task_ids", ())) != TASKS):
        raise ValueError("Freeze semantics or task IDs are not the approved source cohort")

    blob = safe_bytes(packet_path, 4 * 1024 * 1024)
    if digest(blob) != PACKET_SHA:
        raise ValueError("Frozen source packet archive drift")
    expected = {"v52/manifest.json", "v52/selection.json",
                "v52/contract-review-notes.md"}
    expected.update(f"v52/reference-drkernel-{n}.txt"
                    for n in ("1317", "2285", "2440", "270", "3048", "584",
                              "6016", "692", "7968", "8150", "8430", "8806"))
    with zipfile.ZipFile(packet_path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != expected or z.testzip():
            raise ValueError("Unexpected source packet contents")
        if any(stat.S_ISLNK(v.external_attr >> 16)
               or v.file_size > MAX_SOURCE_BYTES for v in z.infolist()):
            raise ValueError("Packet member is symlink or oversized")
        manifest_blob = z.read("v52/manifest.json")
        selection_blob = z.read("v52/selection.json")
        if (digest(manifest_blob) != PACKET_MANIFEST_SHA
                or digest(selection_blob) != SELECTION_SHA):
            raise ValueError("Source packet selection or manifest SHA drift")
        manifest = json.loads(manifest_blob)
        selection = json.loads(selection_blob)
        if manifest.get("n_tasks") != 12 or selection.get("n_tasks") != 12:
            raise ValueError("Expected original 12-source selection")
        by_id = {x["task_id"]: x for x in manifest["tasks"]}
        selected = {x["task_id"]: x for x in selection["tasks"]}
        if len(by_id) != 12 or len(selected) != 12 or set(by_id) != set(selected):
            raise ValueError("Duplicated or missing original source identities")
        sources = []
        for uid in TASKS:
            item, chosen = by_id[uid], selected[uid]
            name = f"v52/reference-drkernel-{uid.split(':')[1]}.txt"
            raw = z.read(name)
            if (item.get("source_file") != name.removeprefix("v52/")
                    or item.get("split") != "train"
                    or item.get("training_eligible") is not False
                    or chosen.get("reference_sha256") != digest(raw)
                    or item.get("source_sha256") != digest(raw)
                    or item.get("reference_sha256") != digest(raw)
                    or freeze["source_sha256_by_task"].get(uid) != digest(raw)):
                raise ValueError(f"Train-only source identity mismatch: {uid}")
            source = raw.decode("utf-8")
            ast.parse(source)  # Static parsing only; do not import or exec.
            prompt = variant(PROMPT + source, "B")
            if prompt.count(MARKER) != 1:
                raise ValueError("Unexpected reference prompt structure")
            sources.append({
                "task_id": uid,
                "source_sha256": digest(raw),
                "prompt": prompt,
                "prompt_sha256": digest(prompt.encode("utf-8")),
                "quartile": item["quartile"],
            })
    return sources


def initial_manifest(sources, max_new_tokens, max_context):
    if not (256 <= max_new_tokens <= 4096
            and max_new_tokens + 256 <= max_context <= 16384):
        raise ValueError("Unacceptable output/context limits")
    return {
        "schema_version": SCHEMA,
        "purpose": "frozen_v52_train_only_inert_model_generation",
        "model": MODEL, "model_revision": REVISION,
        "inference": "NF4_double_quant_bfloat16_compute_greedy",
        "prompt_arm": "B", "prompt_template_sha256": digest(PROMPT.encode()),
        "advice_sha256": digest(ADVICE.encode()),
        "freeze_sha256": FREEZE_SHA, "draft_contract_sha256": DRAFT_SHA,
        "packet_sha256": PACKET_SHA, "selection_sha256": SELECTION_SHA,
        "task_ids": list(TASKS),
        "tasks": [
            {key: row[key] for key in ("task_id", "source_sha256",
                                     "prompt_sha256", "quartile")}
            for row in sources
        ],
        "max_new_tokens": max_new_tokens, "max_context": max_context,
        "original_source_executed": False, "candidate_executed": False,
        "benchmark_executed": False, "candidate_execution_authorized": False,
        "training_eligible": False, "verified_correctness": False,
    }


def save_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def run(args):
    sources = load_source_bundle(args.freeze, args.packet)
    manifest = initial_manifest(sources, args.max_new_tokens, args.max_context)
    if args.check_only:
        print(json.dumps({
            "status": "four_source_freeze_and_prompt_hashes_verified",
            "model": MODEL, "revision": REVISION,
            "prompt_arm": "B", "tasks": manifest["tasks"],
            "original_source_executed": False,
            "candidate_executed": False,
        }, indent=2))
        return

    output = Path(args.output)
    if output.exists() or output.is_symlink():
        if not args.resume or not output.is_dir():
            raise ValueError("Choose a fresh output directory, or use --resume")
        saved_manifest = json.loads(safe_bytes(output / "manifest.json", 100_000))
        if saved_manifest != manifest:
            raise ValueError("Resume manifest settings have changed")
    else:
        if args.resume or not output.parent.is_dir():
            raise ValueError("Resume requires existing run; parent must exist")
        output.mkdir()
        (output / "prompts").mkdir()
        (output / "responses").mkdir()
        save_json(output / "manifest.json", manifest)
        for row in sources:
            (output / "prompts" / (row["task_id"].replace(":", "-") + ".txt")
             ).write_bytes(row["prompt"].encode("utf-8"))
    import fcntl
    lock = (output / ".lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    entries = {}
    results_file = output / "results.jsonl"
    if results_file.exists():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            uid = entry["task_id"]
            if uid in entries or uid not in TASKS:
                raise ValueError("Duplicate/unapproved resumed task")
            response = safe_bytes(output / "responses" / (uid.replace(":", "-") + ".txt"), 1_000_000)
            if (digest(response) != entry["response_sha256"]
                    or entry.get("candidate_executed") is not False
                    or entry.get("training_eligible") is not False):
                raise ValueError("Resumed candidate text SHA/status drift")
            entries[uid] = entry
    for row in sources:
        filename = row["task_id"].replace(":", "-") + ".txt"
        text = safe_bytes(output / "prompts" / filename, 100_000)
        if digest(text) != row["prompt_sha256"]:
            raise ValueError("Resumed prompt SHA drift")
    stored = {p.name for p in (output / "responses").glob("*")}
    approved = {uid.replace(":", "-") + ".txt" for uid in entries}
    if stored != approved:
        raise ValueError("Unexpected/orphan candidate response; refusing resume")
    if len(entries) == 4:
        print("All four inert generations already recorded; nothing to run")
        return

    # Local-only pinned snapshot. Model performs inference; output code stays inert text.
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    if (not torch.cuda.is_available()
            or torch.cuda.get_device_capability(0) != (12, 0)
            or "RTX 5080" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Expected CUDA RTX5080 (compute capability 12.0)")
    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True,
                                               trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        device_map={"": 0}, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ))
    model.eval()
    configured = model.generation_config.eos_token_id
    eos = [configured] if isinstance(configured, int) else list(configured or [])
    assistant_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(assistant_end, int) or assistant_end == tokenizer.unk_token_id:
        raise ValueError("Pinned tokenizer missing assistant-end token")
    eos = list(dict.fromkeys(eos + [assistant_end]))
    print(json.dumps({"event": "model_loaded", "gpu": torch.cuda.get_device_name(0),
                      "remaining": len(TASKS) - len(entries), "prompt_arm": "B"}),
          flush=True)

    for row in sources:
        uid = row["task_id"]
        if uid in entries:
            continue
        t0 = time.monotonic()
        raw = ""
        finish = "error"
        generated_tokens = 0
        prompt_tokens = 0
        error = None
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False, add_generation_prompt=True,
            )
            tokens = tokenizer(text, return_tensors="pt")
            prompt_tokens = tokens.input_ids.shape[1]
            if prompt_tokens + args.max_new_tokens > min(
                    model.config.max_position_embeddings, args.max_context):
                finish = "context_overflow"
            else:
                with torch.inference_mode():
                    generated = model.generate(
                        **tokens.to("cuda"), do_sample=False,
                        max_new_tokens=args.max_new_tokens, eos_token_id=eos,
                        pad_token_id=(tokenizer.pad_token_id
                                      if tokenizer.pad_token_id is not None
                                      else eos[0]),
                    )
                response_ids = generated[0, prompt_tokens:].tolist()
                generated_tokens = len(response_ids)
                finish = ("eos" if response_ids and response_ids[-1] in eos else
                          "length" if generated_tokens >= args.max_new_tokens else
                          "unknown")
                raw = tokenizer.decode(response_ids, skip_special_tokens=True)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:400]}"
        status = ("runtime_error" if error else
                  "context_overflow" if finish == "context_overflow" else
                  "token_limit" if finish == "length" else syntax_status(raw))
        response_blob = raw.encode("utf-8")
        (output / "responses" / (uid.replace(":", "-") + ".txt")
         ).open("xb").write(response_blob)
        entry = {
            "task_id": uid, "source_sha256": row["source_sha256"],
            "prompt_sha256": row["prompt_sha256"],
            "response_sha256": digest(response_blob),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "status": status, "finish": finish,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "error": error,
            "original_source_executed": False,
            "candidate_executed": False, "benchmark_executed": False,
            "candidate_execution_authorized": False,
            "training_eligible": False, "verified_correctness": False,
        }
        with results_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
            stream.flush()
        entries[uid] = entry
        save_json(output / "summary.json", {
            "schema_version": SCHEMA,
            "generated": len(entries), "planned": len(TASKS),
            "statuses": dict(Counter(e["status"] for e in entries.values())),
            "candidate_executed": False, "training_eligible": False,
            "verified_correctness": False, "benchmark_executed": False,
        })
        print(json.dumps({"event": "candidate_text_saved", **entry}), flush=True)
        if error:
            print("Model inference error; stopping without retry", flush=True)
            break
    print(json.dumps({
        "event": "final", "generated": len(entries), "planned": 4,
        "output": str(output), "training_eligible": False,
        "candidate_executed": False,
    }), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if not args.check_only and args.output is None:
        p.error("--output is required for generation")
    if args.check_only and args.resume:
        p.error("--check-only cannot be resumed")
    run(args)


if __name__ == "__main__":
    main()
