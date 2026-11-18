#!/usr/bin/env python3
"""PY//NOVA coldstart v2 recovery from immutable v1 records (no code execution).

Recovers colon-separated server metrics even when upstream JSON lacks commas.
Never treats the last response, speedup alone, or an infrastructure timeout as
a successful direct/repair target. Emits append-only versioned exports.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import sqlite3

SCHEMA = "pynova_corpus_linked_v1"
KEYS = {"status", "compiled", "correctness", "speedup", "decoy_kernel",
        "reference_runtime", "kernel_runtime", "error_message"}
DECODER = json.JSONDecoder()
HEADER = re.compile(r"server\s+feedback\s*(?:\([^)\n]*\))?\s*:\s*\{", re.I)

def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()

def records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def emit(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":"), sort_keys=True) + "\n")

def recover(raw):
    """Parse selected *top-level* JSON primitives, respecting braces/strings.

    The source often omits commas between otherwise valid JSON key/value
    pairs. Reading with a JSON decoder for each primitive preserves values
    without evaluating Python, guessing booleans, or searching nested logs.
    """
    if not isinstance(raw, str):
        return {}, "missing"
    m = HEADER.search(raw)
    if not m:
        return {}, "unrecognized_marker"
    s = raw[m.end()-1:]
    fields = {}
    conflict = False
    depth = 0
    quote = False
    escaped = False
    closed = False
    i = 0
    while i < len(s):
        ch = s[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = False
            i += 1
            continue
        if ch == '"':
            if depth == 1:
                match = re.match(r'"([A-Za-z_][A-Za-z_0-9]*)"\s*:\s*', s[i:])
                if match and match.group(1) in KEYS:
                    key = match.group(1)
                    start = i + match.end()
                    try:
                        value, _ = DECODER.raw_decode(s[start:])
                    except json.JSONDecodeError:
                        value = None
                    if value is not None:
                        if key in fields and fields[key] != value:
                            conflict = True
                        fields[key] = value
            quote = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                closed = True
                break
            if depth < 0:
                break
        i += 1
    if not closed:
        return fields, "unterminated_feedback"
    if conflict:
        return fields, "conflicting_top_level_fields"
    return fields, "recovered_explicit_metrics" if fields else "no_top_level_metrics"

def outcome(fields, parse_status):
    status = fields.get("status")
    compiled = fields.get("compiled")
    correct = fields.get("correctness")
    decoy = fields.get("decoy_kernel")
    compiled = compiled if type(compiled) is bool else None
    correct = correct if type(correct) is bool else None
    if parse_status != "recovered_explicit_metrics":
        compiled = correct = None
    speed = fields.get("speedup")
    speed = float(speed) if isinstance(speed, (int,float)) and not isinstance(speed,bool) and abs(speed) < 1e12 else None
    positive = (parse_status == "recovered_explicit_metrics"
                and status == "completed" and compiled is True
                and correct is True and decoy is not True)
    if status in {"timeout", "pending", "queued"}:
        triage = "infrastructure_or_queuing"
    elif status in {"no_code", "invalid_format"}:
        triage = "generation_or_extraction"
    elif correct is False:
        triage = "candidate_or_environment_undetermined"
    elif compiled is False:
        triage = "compilation_or_environment_undetermined"
    else:
        triage = "not_attributable_or_none"
    return {
        "status": status, "compile": compiled, "runtime": None,
        "numerical_correctness": correct,
        "performance": {"speedup": speed, "unit": "ratio",
                        "hardware_portable": False} if speed is not None else None,
        "decoy_kernel": decoy,
        "failure_attribution": triage,
        "upstream_explicit_success": positive,
        "parse_status": parse_status,
    }

def self_test():
    success = ('Preamble\nServer feedback (status/metrics/errors):\n{\n'
               '  "task_id": "job"\n  "status": "completed"\n'
               '  "compiled": true\n  "correctness": true\n'
               '  "decoy_kernel": false\n  "speedup": 0.5\n'
               '  "metadata": {"correctness": false, "compiled": false}\n'
               '}\nReturn improved ModelNew.')
    f, p = recover(success)
    assert p == "recovered_explicit_metrics" and f["correctness"] is True
    assert outcome(f, p)["upstream_explicit_success"]
    failure = success.replace('"correctness": true', '"correctness": false', 1)
    f, p = recover(failure)
    assert outcome(f, p)["numerical_correctness"] is False
    assert not outcome(f, p)["upstream_explicit_success"]
    timeout = ('Server feedback (status/metrics/errors):\n{\n'
               '  "status": "timeout"\n  "error_message": "queue expired"\n}\n')
    f, p = recover(timeout)
    assert outcome(f,p)["failure_attribution"] == "infrastructure_or_queuing"
    assert outcome(f,p)["numerical_correctness"] is None
    incomplete = success[:-32]
    f, p = recover(incomplete)
    assert p == "unterminated_feedback"
    assert not outcome(f,p)["upstream_explicit_success"]
    decoy = success.replace('"decoy_kernel": false', '"decoy_kernel": true')
    f,p = recover(decoy)
    assert not outcome(f,p)["upstream_explicit_success"]
    plain = 'Server feedback:\n{"status":"completed","compiled":true,"correctness":true}'
    f,p = recover(plain)
    assert outcome(f,p)["upstream_explicit_success"]
    print("Parser self-test: 6 cases passed")

def run(args):
    root = args.root.expanduser().resolve()
    base = root / "processed/sources/coldstart"
    paths = {name: base / (name + ".jsonl.gz")
             for name in ("trajectories","candidates","feedback")}
    for p in [root / "processed/manifest.json", root / "index.sqlite", *paths.values()]:
        if not p.is_file():
            raise FileNotFoundError(str(p))
    out = args.output.expanduser().resolve()
    if out.exists():
        raise FileExistsError("Refusing existing output: " + str(out))
    db = sqlite3.connect("file:" + str(root / "index.sqlite") + "?mode=ro", uri=True)
    blocked = {x[0] for x in db.execute("SELECT DISTINCT parent_id FROM blocked")}
    ready = {x[0] for x in db.execute("SELECT parent_id FROM parents WHERE contract_ready=1")}
    db.close()
    out.mkdir(parents=True)
    (out / "processed/sources/coldstart").mkdir(parents=True)
    (out / "processed/train").mkdir(parents=True)
    source = out / "processed/sources/coldstart"
    train = out / "processed/train"
    count = Counter()
    seen = set()
    per_parent_mode = Counter()
    audit_pool = defaultdict(list)
    rng = random.Random(20261118)
    audit_seen = Counter()
    source_files = {
        "candidate": source / "recovered_candidates.jsonl.gz",
        "feedback": source / "recovered_feedback.jsonl.gz",
        "direct": train / "sft_direct_coldstart.jsonl",
        "repair": train / "sft_repair_coldstart.jsonl",
    }
    from contextlib import ExitStack
    with ExitStack() as stack:
        f = {key: stack.enter_context(
            gzip.open(path, "xt", encoding="utf-8") if key in ("candidate","feedback")
            else path.open("x", encoding="utf-8")
        ) for key,path in source_files.items()}
        trajectory_iter = iter(records(paths["trajectories"]))
        trajectory = None
        previous_trajectory_id = None
        for tid, group in itertools.groupby(records(paths["candidates"]),
                                            key=lambda r: r["trajectory_id"]):
            if tid == previous_trajectory_id:
                raise ValueError("Noncontiguous candidate trajectories")
            previous_trajectory_id = tid
            for trajectory in trajectory_iter:
                if trajectory["trajectory_id"] == tid:
                    break
            else:
                raise ValueError("Candidate trajectory not found in original order: " + tid)
            msgs = trajectory["messages"]
            assistant_pos = [i for i,m in enumerate(msgs)
                             if isinstance(m,dict) and m.get("role") == "assistant"]
            prev_id = prev_feedback_id = None
            for rec in group:
                count["all_candidates"] += 1
                ix = rec["round_index"]
                if ix >= len(assistant_pos):
                    raise ValueError("Assistant round absent in original trajectory")
                pos = assistant_pos[ix]
                if msgs[pos].get("content") != rec.get("raw_generated_text"):
                    raise ValueError("Original assistant text mismatches source candidate")
                raw = rec.get("feedback_raw_text")
                expected_raw = (msgs[pos+1].get("content")
                    if pos+1 < len(msgs) and msgs[pos+1].get("role") == "user"
                    else None)
                if raw != expected_raw:
                    raise ValueError("Next-user feedback attribution mismatch")
                if rec.get("preceding_candidate_id") != prev_id or rec.get("preceding_feedback_id") != prev_feedback_id:
                    raise ValueError("Broken predecessor/feedback chain in v1 records")
                cid = rec["candidate_id"]
                if raw is not None:
                    expected_fid = hashlib.sha256(json.dumps([cid,raw],sort_keys=True,
                              separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
                    if expected_fid != rec.get("feedback_id"):
                        raise ValueError("Feedback not hash-bound to candidate")
                fields, parse_status = recover(raw)
                metrics = outcome(fields, parse_status)
                code = rec.get("source_python_text")
                if isinstance(code, str) and code and digest(code.encode("utf-8")) != rec.get("source_sha256"):
                    raise ValueError("Stored candidate source does not match its SHA-256")
                static = bool((rec.get("static_checks") or {}).get("complete_static"))
                label = ("explicit_compiled_correct" if metrics["upstream_explicit_success"]
                         else ("reported_incorrect" if metrics["numerical_correctness"] is False
                               else ("infrastructure_or_queuing" if metrics["failure_attribution"] == "infrastructure_or_queuing"
                                     else "unverified_or_other_failure")))
                verified = bool(metrics["upstream_explicit_success"] and static and isinstance(code,str) and len(code)>100)
                bound = {
                    "schema":SCHEMA, "record_type":"upstream_candidate_recovered_v2",
                    "source":"coldstart", "parent_id":rec["parent_id"],
                    "origin_id":rec["origin_id"], "trajectory_id":tid,
                    "candidate_id":cid, "round_index":ix,
                    "preceding_candidate_id":prev_id,
                    "preceding_feedback_id":prev_feedback_id,
                    "feedback_id":rec.get("feedback_id"), "feedback_parse_status":parse_status,
                    "source_sha256":rec.get("source_sha256"),
                    "raw_generated_text":rec.get("raw_generated_text"),
                    "source_python_text":code, "static_checks":rec.get("static_checks"),
                    "execution_outcome":metrics, "upstream_outcome":label,
                    "source_exposure":"drkernel_8b_training",
                    "local_gpu_correctness_verified":False,
                    "reviewer_subscores":None, "reviewer_identity":None,
                    "rubric_version":"pynova_review_5axis_v1",
                    "risk_triage":None,
                }
                emit(f["candidate"], bound)
                count["outcome_" + label] += 1
                count["feedback_" + parse_status] += 1
                if raw is not None:
                    emit(f["feedback"], {
                        "schema":SCHEMA,"record_type":"upstream_execution_feedback_recovered_v2",
                        "parent_id":rec["parent_id"],"candidate_id":cid,
                        "feedback_id":rec["feedback_id"],"trajectory_id":tid,
                        "round_index":ix,"raw_text":raw,"parsed_top_level_fields":fields,
                        "parse_status":parse_status,"execution_outcome":metrics,
                        "not_a_reviewer_rating":True,
                    })
                mode = "direct" if ix == 0 else "repair"
                if verified:
                    count["upstream_explicit_success_static"] += 1
                    if rec["parent_id"] in blocked:
                        count["sft_excluded_heldout_parent"] += 1
                    elif rec["parent_id"] not in ready:
                        count["sft_excluded_incomplete_contract"] += 1
                    elif rec.get("source_split") != "train":
                        count["sft_excluded_nontrain_source"] += 1
                    elif ix > 0 and (prev_id is None or prev_feedback_id is None):
                        count["sft_excluded_missing_repair_context"] += 1
                    elif pos == 0:
                        count["sft_excluded_missing_original_prompt"] += 1
                    elif (rec["parent_id"],rec["source_sha256"]) in seen:
                        count["sft_excluded_duplicate_code"] += 1
                    elif per_parent_mode[(rec["parent_id"],mode)] >= args.cap:
                        count["sft_excluded_parent_mode_cap"] += 1
                    else:
                        training = {
                            "schema":SCHEMA, "record_type":"upstream_correctness_sft_v2",
                            "source":"coldstart","sft_mode":mode,
                            "parent_id":rec["parent_id"],"origin_id":rec["origin_id"],
                            "candidate_id":cid,"trajectory_id":tid,
                            "preceding_candidate_id":prev_id if ix else None,
                            "preceding_feedback_id":prev_feedback_id if ix else None,
                            "evidence_feedback_id":rec["feedback_id"],
                            "messages":[*msgs[:pos], {"role":"assistant","content":code}],
                            "original_context_preserved":True,
                            "source_sha256":rec["source_sha256"],
                            "upstream_success":True, "local_gpu_correctness_verified":False,
                            "evidence_level":"upstream_explicit_compiled_correct_not_local_revalidation",
                            "source_exposure":"drkernel_8b_training",
                            "review_status":"unreviewed",
                            "reference_prompt_source":"exact_original_trajectory_context",
                        }
                        emit(f[mode],training)
                        seen.add((rec["parent_id"],rec["source_sha256"]))
                        per_parent_mode[(rec["parent_id"],mode)] += 1
                        count["sft_selected_" + mode] += 1
                stratum = (mode,label,"static_ok" if static else "static_failed")
                audit_seen[stratum] += 1
                sample = {"candidate_id":cid,"parent_id":rec["parent_id"],
                          "round_index":ix,"mode":mode,"outcome":label,
                          "static_complete":static,"review_status":"unreviewed",
                          "evidence_feedback_id":rec.get("feedback_id")}
                pool = audit_pool[stratum]
                if len(pool) < args.audit_per_stratum:
                    pool.append(sample)
                else:
                    r = rng.randrange(audit_seen[stratum])
                    if r < args.audit_per_stratum:
                        pool[r] = sample
                prev_id,prev_feedback_id = cid,rec.get("feedback_id")
                if count["all_candidates"] % 25000 == 0:
                    print("Recovered candidates:",count["all_candidates"],flush=True)
    with (train / "stratified_coldstart_qa_queue.jsonl").open("x") as f:
        for stratum in sorted(audit_pool):
            for rec in audit_pool[stratum]:
                emit(f,rec)
    manifest = {
        "schema":SCHEMA,
        "version":"pynova_coldstart_feedback_recovery_v2",
        "source":"hkust-nlp/drkernel-coldstart-8k",
        "upstream_model_exposure":"drkernel_8b_training",
        "source_pin_sha256":file_sha(root / "raw/coldstart/pin.json"),
        "v1_manifest_sha256":file_sha(root / "processed/manifest.json"),
        "v1_candidate_records_sha256":file_sha(paths["candidates"]),
        "v1_trajectory_records_sha256":file_sha(paths["trajectories"]),
        "v1_feedback_records_sha256":file_sha(paths["feedback"]),
        "max_per_parent_per_mode":args.cap,
        "counts":dict(sorted(count.items())),
        "selected_distinct_parent_modes":len(per_parent_mode),
        "selected_distinct_parents":len({p for p,_ in per_parent_mode}),
        "source_files":{k:{"path":str(p.relative_to(out)),"sha256":file_sha(p)}
                        for k,p in source_files.items()},
        "manual_qa_queue":"processed/train/stratified_coldstart_qa_queue.jsonl",
        "limitations":[
            "Upstream reported numerical correctness is not local revalidation",
            "No execution of upstream candidate source",
            "Recovery parser only reads top-level fields, ignores nested diagnostics",
            "Infrastructure timeouts never imply candidate failure or success",
            "Existing ancestry grouping and holdout exclusions intentionally unchanged",
            "Manual stratified semantic QA remains mandatory before default SFT promotion",
        ],
        "not_generated_on_policy":True,
        "training_performed":False,
    }
    manifest["source_files"]["qa_queue"] = {
        "path":manifest["manual_qa_queue"],
        "sha256":file_sha(train / "stratified_coldstart_qa_queue.jsonl")}
    with (out / "manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2,sort_keys=True)
        f.write("\n")
    print("=== COLDSTART FEEDBACK RECOVERY V2 ===")
    for k,v in sorted(count.items()):
        print(k+":",v)
    print("Selected distinct train parents:",manifest["selected_distinct_parents"])
    print("Output:",out)
    print("No upstream code executed or prior evidence modified.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.home()/"pynova-corpus-v1")
    p.add_argument("--output",type=Path,default=Path.home()/"pynova-corpus-v2"/"coldstart-recovery-001")
    p.add_argument("--cap",type=int,default=8)
    p.add_argument("--audit-per-stratum",type=int,default=25)
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        if not 1 <= args.cap <= 20 or not 1 <= args.audit_per_stratum <= 100:
            p.error("caps out of bounds")
        run(args)

if __name__ == "__main__":
    main()
