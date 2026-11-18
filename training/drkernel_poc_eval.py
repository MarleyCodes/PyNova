"""Matched frozen DrKernel vs adapter generations and Dataset-receipt scoring.

Generation is inert text, not candidate execution. Dataset independently runs
the *same frozen task-specific GPU correctness tests* for both arms and supplies
exact-source-linked execution receipts. No checkpoint is selected using final.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from training.drkernel_poc_contract import (
    SPLITS, json_object, load, regular, relative_path, sha,
)
from training.drkernel_poc_train import load_model, snapshot_path, tokenizer_for
from training.v47_generation_ab import MODEL, REVISION, syntax_status

VERSION = "pynova_drkernel_sft_paired_eval_v1"
NEW_TOKENS = 4096
CONTEXT = 8192
SEED = 20261117
STATUSES = ("passed", "compile_failure", "incorrect_output", "runtime_failure", "static_safety_rejection")
ARMS = ("base", "adapter")


def read_train(run: Path, audit: dict) -> tuple[dict, str]:
    from training.drkernel_poc_contract import sha as digest
    report_file = Path(run) / "report.json"
    raw = regular(report_file, 200000)
    item = json_object(raw)
    target = Path(run) / "adapter" / "adapter_model.safetensors"
    if (item.get("status") != "trained_full_cohort"
            or item.get("feasibility_only", False) != audit.get("feasibility_only", False)
            or item.get("model") != MODEL or item.get("revision") != REVISION
            or item.get("dataset_manifest_sha256") != audit["manifest_sha256"]
            or item.get("dataset_splits_sha256") != audit["split_sha256"]
            or item.get("adapter_save_reload_exact") is not True
            or item.get("dev_used_for_training") is not False
            or item.get("final_used_for_training_or_checkpoint_selection") is not False
            or not target.is_file() or target.is_symlink()
            or digest(regular(target, 512 * 1024 * 1024)) != item.get("adapter_sha256")):
        raise ValueError("Training report/adapter not complete or source-bound")
    return item, sha(raw)


def selection_valid(file: Path, audit: dict, train: dict) -> dict:
    value = json_object(regular(file, 200000))
    if (value.get("schema_version") != "pynova_drkernel_dev_selection_v1"
            or value.get("source_split") != "dev"
            or value.get("selected_arm") not in ARMS
            or value.get("dataset_manifest_sha256") != audit["manifest_sha256"]
            or value.get("adapter_sha256") != train["adapter_sha256"]
            or value.get("final_was_not_inspected_for_selection") is not True
            or value.get("selection_policy") !=
            "single_pilot_adapter_only_if_net_correctness_wins_positive"):
        raise ValueError("Missing or mismatched DEV-only checkpoint selection")
    name = value.get("dev_result_filename")
    if (not isinstance(name, str) or not name.endswith(".json")
            or name.startswith(".") or "/" in name or "\\\\" in name):
        raise ValueError("DEV selection must name a same-directory frozen report")
    report_raw = regular(file.parent / name, 2 * 1024 * 1024)
    dev_report = json_object(report_raw)
    if (sha(report_raw) != value.get("dev_result_sha256")
            or dev_report.get("split") != "dev"
            or dev_report.get("dataset_manifest_sha256") != audit["manifest_sha256"]
            or dev_report.get("adapter_sha256") != train["adapter_sha256"]
            or dev_report.get("feasibility_only") != bool(audit.get("feasibility_only", False))
            or dev_report.get("n_paired") != audit["split_counts"]["dev"]
            or type(dev_report.get("wins")) is not int
            or type(dev_report.get("regressions")) is not int):
        raise ValueError("DEV selection report missing or mutated")
    computed = ("adapter" if dev_report["wins"] > dev_report["regressions"]
                else "base")
    if value["selected_arm"] != computed:
        raise ValueError("Selection decision contradicts frozen DEV results")
    return value


def safe_filename(uid: str) -> str:
    return uid.replace(":", "-") + ".txt"


def output_manifest(split: str, arm: str, audit: dict, train: dict,
                    report_hash: str, rows: list[dict]):
    return {
        "schema_version": VERSION,
        "phase": "inert_generation_only",
        "split": split, "arm": arm,
        "feasibility_only": bool(audit.get("feasibility_only", False)),
        "model": MODEL, "revision": REVISION,
        "trained_run_report_sha256": report_hash,
        "adapter_sha256": train["adapter_sha256"],
        "dataset_manifest_sha256": audit["manifest_sha256"],
        "split_file_sha256": audit["split_sha256"][split],
        "prompt_policy": "v47_prompt_B",
        "prompt_sha256": {r["task_id"]: r["prompt_sha256"] for r in rows},
        "evaluation_contract_sha256": {
            r["task_id"]: r["evaluation_contract_sha256"] for r in rows
        },
        "decoding": {"do_sample": False, "max_new_tokens": NEW_TOKENS,
                     "max_context": CONTEXT, "seed": SEED,
                     "use_chat_template": True,
                     "quantization": "NF4_double_quant_bfloat16"},
        "generated_code_executed": False, "training_eligible": False,
        "correctness_verified": False,
    }


def generate(args):
    import torch
    from peft import PeftModel
    from training.drkernel_poc_train import load_model, tokenizer_for, snapshot_path
    audit, parts = load(args.dataset, require_budget=not args.feasibility)
    if args.feasibility and audit["schema_version"] != "pynova_modelnew_correctness_sft_delivery_v1":
        raise ValueError("Feasibility-only is limited to Dataset PR53 frozen 1/1/2 split")
    train, train_hash = read_train(args.trained_run, audit)
    if args.split == "final":
        if args.dev_selection is None:
            raise ValueError("Final heldout generation requires prior DEV selection")
        selection_valid(args.dev_selection, audit, train)
    items = parts[args.split]
    manifest = output_manifest(args.split, args.arm, audit, train, train_hash, items)
    dest = args.output
    if dest.exists() or dest.is_symlink():
        if not args.resume or not dest.is_dir():
            raise ValueError("Output already exists; use --resume")
        if json_object(regular(dest / "manifest.json", 200000)) != manifest:
            raise ValueError("Generation resume manifest changed")
    else:
        if args.resume or not dest.parent.is_dir():
            raise ValueError("Resume target missing or parent not prepared")
        dest.mkdir()
        (dest / "responses").mkdir()
        with (dest / "manifest.json").open("x") as f:
            f.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    records = {}
    file = dest / "results.jsonl"
    if file.exists():
        for line in regular(file).splitlines():
            item = json_object(line)
            uid = item.get("task_id")
            if uid in records or uid not in manifest["prompt_sha256"]:
                raise ValueError("Corrupt/duplicate generated task")
            raw = regular(dest / "responses" / safe_filename(uid), 1024*1024)
            if (sha(raw) != item.get("response_sha256")
                    or item.get("prompt_sha256") != manifest["prompt_sha256"][uid]):
                raise ValueError("Resumed source identity changed")
            records[uid] = item
    observed = {p.name for p in (dest / "responses").iterdir()}
    expected = {safe_filename(uid) for uid in records}
    if observed != expected:
        raise ValueError("Orphan response file, refusing overwrite")
    if len(records) == len(items):
        print(json.dumps({"event": "already_complete", "count": len(records)}))
        return

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise ValueError("Expected RTX 5080 CUDA")
    root, _ = snapshot_path()
    tokenizer = tokenizer_for(root)
    torch.manual_seed(SEED)
    model = load_model(root)
    if args.arm == "adapter":
        model = PeftModel.from_pretrained(
            model, str(args.trained_run / "adapter"), local_files_only=True,
            is_trainable=False,
        )
    model.config.use_cache = True
    model.eval()
    stop = model.generation_config.eos_token_id
    eos = [stop] if isinstance(stop, int) else list(stop or [])
    end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(end_token, int) and end_token != tokenizer.unk_token_id:
        eos = list(dict.fromkeys(eos + [end_token]))
    if not eos:
        raise ValueError("No pinned termination token")

    for task in items:
        uid = task["task_id"]
        if uid in records:
            continue
        txt = tokenizer.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=False, add_generation_prompt=True,
        )
        x = tokenizer(txt, return_tensors="pt")
        prompt_len = int(x.input_ids.shape[1])
        outcome = "context_overflow"
        text = ""
        generated_tokens = 0
        error = None
        if prompt_len + NEW_TOKENS <= CONTEXT:
            try:
                with torch.inference_mode():
                    y = model.generate(
                        **x.to("cuda"), do_sample=False,
                        max_new_tokens=NEW_TOKENS,
                        eos_token_id=eos,
                        pad_token_id=(tokenizer.pad_token_id
                                      if tokenizer.pad_token_id is not None
                                      else eos[0]),
                    )
                ids = y[0, prompt_len:].tolist()
                generated_tokens = len(ids)
                text = tokenizer.decode(ids, skip_special_tokens=True)
                outcome = ("token_limit" if generated_tokens >= NEW_TOKENS
                           and (not ids or ids[-1] not in eos)
                           else syntax_status(text))
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
                outcome = "inference_failure"
        raw = text.encode("utf-8")
        with (dest / "responses" / safe_filename(uid)).open("xb") as f:
            f.write(raw)
        record = {
            "task_id": uid, "arm": args.arm, "split": args.split,
            "prompt_sha256": task["prompt_sha256"],
            "evaluation_contract_sha256": task["evaluation_contract_sha256"],
            "response_sha256": sha(raw),
            "status": outcome,
            "prompt_tokens": prompt_len,
            "generated_tokens": generated_tokens,
            "error": error,
            "generated_code_executed": False,
            "correctness_verified": False,
        }
        with file.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
            f.flush()
        records[uid] = record
        print(json.dumps({"event": "inert_response_saved",
                          "task_id": uid, "arm": args.arm, "status": outcome,
                          "completed": len(records), "total": len(items)}),
              flush=True)
        if error:
            print("Stopping on model inference failure; --resume after review", flush=True)
            break
    print(json.dumps({"event": "generation_end", "complete": len(records),
                      "planned": len(items), "split": args.split,
                      "arm": args.arm, "candidate_execution": False}), flush=True)


def load_generation(directory: Path, split: str, arm: str, audit: dict,
                    training: dict, train_hash: str, rows: list[dict]):
    manifest = json_object(regular(directory / "manifest.json", 200000))
    if manifest != output_manifest(split, arm, audit, training, train_hash, rows):
        raise ValueError("Before/after generation settings or data provenance differ")
    raw = regular(directory / "results.jsonl")
    results = [json_object(line) for line in raw.splitlines()]
    if len(results) != len(rows):
        raise ValueError("Missing generation rows; paired evaluation is incomplete")
    found = {}
    for r in results:
        uid = r.get("task_id")
        if (uid in found or uid not in manifest["prompt_sha256"]
                or r.get("arm") != arm or r.get("split") != split
                or r.get("prompt_sha256") != manifest["prompt_sha256"][uid]
                or r.get("evaluation_contract_sha256") !=
                manifest["evaluation_contract_sha256"][uid]
                or r.get("generated_code_executed") is not False):
            raise ValueError("Unpaired/altered generated record")
        blob = regular(directory / "responses" / safe_filename(uid), 1024 * 1024)
        if sha(blob) != r.get("response_sha256"):
            raise ValueError("Generated text changed")
        found[uid] = r
    if set(found) != set(manifest["prompt_sha256"]):
        raise ValueError("Unknown/missing generated task")
    return found, sha(raw)


def load_verified_results(root: Path, split: str, generated: dict,
                          contract_by_task: dict, staged=None):
    """Require independent Dataset GPU receipts OR narrowly reviewed static veto.

    Static source vetoes are not GPU test results and never claim to be.
    """
    data = regular(root / "results.jsonl")
    rows = [json_object(line) for line in data.splitlines()]
    output = {}
    for row in rows:
        uid, arm = row.get("task_id"), row.get("arm")
        key = (uid, arm)
        if key in output or arm not in ARMS or uid not in generated[arm]:
            raise ValueError("Duplicated/unknown Dataset GPU evaluation result")
        original = generated[arm][uid]
        if (row.get("response_sha256") != original["response_sha256"]
                or row.get("prompt_sha256") != original["prompt_sha256"]
                or row.get("evaluation_contract_sha256") != contract_by_task[uid]
                or row.get("status") not in STATUSES):
            raise ValueError("Evaluation changed candidate, prompt, or test contract")
        p = relative_path(root, row.get("receipt_file"))
        raw = regular(p, 2 * 1024 * 1024)
        if sha(raw) != row.get("receipt_sha256"):
            raise ValueError("Dataset candidate execution receipt SHA mismatch")
        proof = json_object(raw)
        if row["status"] == "static_safety_rejection":
            if (split != "dev" or staged is None
                    or arm not in staged):
                raise ValueError("Static veto only supported for the reviewed DEV sources")
            from training.drkernel_poc_static_veto import (
                verify_stage, make_receipt,
            )
            candidate, analysis, stage_sha = verify_stage(
                staged[arm], arm, original, contract_by_task[uid], split)
            expected_proof = make_receipt(
                arm, original, contract_by_task[uid],
                candidate, analysis, stage_sha)
            if proof != expected_proof:
                raise ValueError("Static safety receipt failed independent AST/source re-verification")
            output[key] = "static_safety_rejection"
            continue
        if (proof.get("schema_version") != "pynova_dataset_candidate_evaluation_v1"
                or proof.get("split") != split
                or proof.get("task_id") != uid or proof.get("arm") != arm
                or proof.get("raw_response_sha256") != original["response_sha256"]
                or proof.get("evaluation_contract_sha256") != contract_by_task[uid]
                or proof.get("status") != row["status"]
                or type(proof.get("cases_attempted")) is not int
                or proof["cases_attempted"] < 1
                or not all(isinstance(proof.get(k), str)
                           and len(proof[k]) == 64
                           and all(c in "0123456789abcdef" for c in proof[k])
                           for k in ("approved_candidate_sha256",
                                     "worker_sha256", "worker_execution_sha256"))
                or proof.get("approved_candidate_sha256") !=
                proof.get("extracted_candidate_sha256")):
            raise ValueError("Dataset execution receipt does not bind this response")
        if proof["status"] == "passed" and proof.get("cases_failed") != 0:
            raise ValueError("False GPU correctness pass")
        output[key] = row["status"]
    expected = {(uid, arm) for arm in ARMS for uid in generated[arm]}
    if set(output) != expected:
        raise ValueError("Incomplete/extra paired GPU verification receipts")
    return output, sha(data)


def paired_summary(results: dict, task_ids: list[str], bootstrap_seed=20261117):
    outcomes = Counter()
    buckets = {"base": Counter(), "adapter": Counter()}
    improvements = []
    for uid in task_ids:
        b, a = results[(uid, "base")], results[(uid, "adapter")]
        buckets["base"][b] += 1
        buckets["adapter"][a] += 1
        outcome = ("win" if a == "passed" and b != "passed" else
                   "regression" if b == "passed" and a != "passed" else
                   "both_pass" if a == "passed" else "both_fail")
        outcomes[outcome] += 1
        improvements.append(int(a == "passed") - int(b == "passed"))
    n = len(task_ids)
    if not n:
        raise ValueError("No paired tasks")
    wins, regressions = outcomes["win"], outcomes["regression"]
    discordant = wins + regressions
    # Exact two-sided McNemar, conditional on the discordant pairs.
    p = (min(1., 2. * sum(math.comb(discordant, i)
                         for i in range(min(wins, regressions) + 1))
             / (2 ** discordant)) if discordant else 1.)
    rng = random.Random(bootstrap_seed)
    draws = [sum(rng.choices(improvements, k=n)) / n for _ in range(10000)]
    draws.sort()
    return {
        "n_paired": n, "correctness": {
            arm: {"passed": buckets[arm]["passed"],
                  "denominator": n,
                  "rate": buckets[arm]["passed"] / n,
                  "compile_failures": buckets[arm]["compile_failure"],
                  "incorrect_outputs": buckets[arm]["incorrect_output"],
                  "runtime_failures": buckets[arm]["runtime_failure"],
                  "pre_execution_safety_rejections": buckets[arm]["static_safety_rejection"],
                  "gpu_executed_outcome_count": (
                      n - buckets[arm]["static_safety_rejection"])}
            for arm in ARMS
        },
        "wins": wins, "regressions": regressions,
        "both_pass": outcomes["both_pass"], "both_fail": outcomes["both_fail"],
        "paired_rate_difference": statistics.mean(improvements),
        "paired_bootstrap_95_percent": [draws[249], draws[9749]],
        "mcnemar_exact_two_sided_p": p,
        "individual_task_outcomes": [
            {"task_id": uid,
             "base": results[(uid, "base")],
             "adapter": results[(uid, "adapter")],
             "paired_outcome": ("win" if results[(uid, "base")] != "passed"
                                and results[(uid, "adapter")] == "passed"
                                else "regression" if results[(uid, "base")] == "passed"
                                and results[(uid, "adapter")] != "passed"
                                else "both_pass" if results[(uid, "base")] == "passed"
                                else "both_fail")}
            for uid in task_ids
        ],
        "measure": "single_generation_executable_correctness_with_pre_execution_safety_veto",
        "static_veto_is_not_a_GPU_correctness_test": True,
        "no_model_improvement_inferred_from_training_loss": True,
    }


def analyze(args):
    audit, rows = load(args.dataset, require_budget=not args.feasibility)
    if args.feasibility and audit["schema_version"] != "pynova_modelnew_correctness_sft_delivery_v1":
        raise ValueError("Feasibility-only is limited to Dataset PR53 frozen 1/1/2 split")
    train, train_hash = read_train(args.trained_run, audit)
    items = rows[args.split]
    generated = {}
    hashes = {}
    for arm, path in (("base", args.base), ("adapter", args.adapter)):
        generated[arm], hashes[arm] = load_generation(
            path, args.split, arm, audit, train, train_hash, items)
    contracts = {r["task_id"]: r["evaluation_contract_sha256"] for r in items}
    stages = ({"base": args.stage_base, "adapter": args.stage_adapter}
              if args.stage_base is not None and args.stage_adapter is not None
              else None)
    verified, data_sha = load_verified_results(
        args.evidence, args.split, generated, contracts, staged=stages)
    report = paired_summary(verified, [x["task_id"] for x in items])
    report.update({
        "schema_version": VERSION,
        "split": args.split,
        "dataset_manifest_sha256": audit["manifest_sha256"],
        "adapter_sha256": train["adapter_sha256"],
        "training_report_sha256": train_hash,
        "base_generation_results_sha256": hashes["base"],
        "adapter_generation_results_sha256": hashes["adapter"],
        "evaluation_results_sha256": data_sha,
        "all_evaluation_results_static_veto": all(
            status == "static_safety_rejection" for status in verified.values()),
        "dataset_gpu_evaluation_results_sha256": (
            None if all(status == "static_safety_rejection"
                        for status in verified.values()) else data_sha),
        "same_prompt_policy_both_arms": True,
        "identical_inference_quantization_and_budgets": True,
        "candidate_execution_performed_by_training": False,
        "model_configurations_attempted": train.get("attempts", []),
        "feasibility_only": bool(audit.get("feasibility_only", False)),
        "cannot_claim_population_level_improvement": bool(audit.get("feasibility_only", False)),
        "final_was_not_inspected_for_selection": args.split == "dev",
    })
    if args.split == "final":
        if args.dev_selection is None:
            raise ValueError("Cannot score final before DEV checkpoint selection")
        selected = selection_valid(args.dev_selection, audit, train)
        report["dev_selected_arm"] = selected["selected_arm"]
        report["dev_selection_sha256"] = sha(regular(args.dev_selection, 200000))
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("Comparison output already exists")
    if args.split == "dev" and (
            args.output.with_name("dev_selection.json").exists()
            or args.output.with_name("dev_selection.json").is_symlink()):
        raise ValueError("DEV selection artifact already exists")
    with args.output.open("x") as f:
        f.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.split == "dev":
        file = args.output.with_name("dev_selection.json")
        if file.exists() or file.is_symlink():
            raise ValueError("DEV selection record already exists")
        selection = {
            "schema_version": "pynova_drkernel_dev_selection_v1",
            "source_split": "dev", "selected_arm": (
                "adapter" if report["wins"] > report["regressions"] else "base"),
            "selection_policy": "single_pilot_adapter_only_if_net_correctness_wins_positive",
            "dataset_manifest_sha256": audit["manifest_sha256"],
            "adapter_sha256": train["adapter_sha256"],
            "dev_result_sha256": sha(regular(args.output, 2 * 1024 * 1024)),
            "dev_result_filename": args.output.name,
            "final_was_not_inspected_for_selection": True,
        }
        with file.open("x") as f:
            f.write(json.dumps(selection, indent=2, sort_keys=True) + "\n")
        report["dev_selection_file"] = str(file)
    print(json.dumps({
        "split": args.split,
        "correctness": report["correctness"],
        "wins": report["wins"], "regressions": report["regressions"],
        "paired_rate_difference": report["paired_rate_difference"],
        "paired_bootstrap_95_percent": report["paired_bootstrap_95_percent"],
        "exact_mcnemar_p": report["mcnemar_exact_two_sided_p"],
        "report": str(args.output),
    }, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("generate", "analyze"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--trained-run", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "final"), required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dev-selection", type=Path)
    p.add_argument("--feasibility", action="store_true",
                   help="Allow only Dataset PR53 frozen 1/1/2 exploratory diagnostic")
    p.add_argument("--base", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--evidence", type=Path)
    p.add_argument("--stage-base", type=Path,
                   help="Exact staged baseline source for independent static-veto verification")
    p.add_argument("--stage-adapter", type=Path,
                   help="Exact staged adapter source for independent static-veto verification")
    args = p.parse_args(argv)
    if args.phase == "generate":
        if args.arm is None:
            p.error("--arm required for generate")
        generate(args)
    else:
        if args.base is None or args.adapter is None or args.evidence is None:
            p.error("--base, --adapter, --evidence required for analysis")
        analyze(args)


if __name__ == "__main__":
    main()
