#!/usr/bin/env python3
"""PY//NOVA full combined SFT: immutable-source QA and lossless assistant-token windowing.

Checks all 10,788 combined SFT examples, protects Makora DEV/FINAL reference
parents, records exclusions, and packs every assistant target token of every
accepted row into <=1536-token causal LM windows. No generated Python imported
or executed. The windowing DISCARDs earlier context outside each window; it
DOES NOT drop any target token. This is a trade-off, not full-context SFT.
Outputs are exploratory, NOT correctness-verified training releases.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

MODEL="hkust-nlp/drkernel-8b"
REVISION="990fe42cd4970686b50d9e84f25043270618ed7f"
VERSION="pynova_full_sft_qa_windowpack_v1"
SFT=("sft/combined_direct.jsonl","sft/combined_repair.jsonl")
BANNED_IMPORTS={"os","sys","subprocess","socket","requests","urllib","ctypes",
 "importlib","shutil","pathlib","pickle","multiprocessing"}
BANNED_CALLS={"eval","exec","compile","open","__import__","input"}
HEX=re.compile(r"^[a-f0-9]{64}$")

def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()

def digest_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def each_jsonl(p):
    with p.open(encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            if line.strip():
                row=json.loads(line)
                if not isinstance(row,dict):
                    raise ValueError(f"Invalid JSONL row in {p}:{i}")
                yield i,row

def save_new(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")

def print_json(item):
    print(json.dumps(item,sort_keys=True,ensure_ascii=False),flush=True)

def code_check(source):
    """Pure AST checks, NOT a proof of runnable or numerically correct code."""
    try:tree=ast.parse(source)
    except (SyntaxError,RecursionError,ValueError,MemoryError):
        return "unparseable_python"
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="ModelNew"]
    if len(classes)!=1:
        return "missing_unique_ModelNew"
    if not any(isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))
               and x.name=="forward" for x in classes[0].body):
        return "missing_ModelNew_forward"
    found_jit=False
    for x in ast.walk(tree):
        if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)):
            for dec in x.decorator_list:
                if isinstance(dec,ast.Attribute) and dec.attr=="jit":
                    found_jit=True
                elif isinstance(dec,ast.Call) and isinstance(dec.func,ast.Attribute) \
                     and dec.func.attr=="jit":
                    found_jit=True
        if isinstance(x,ast.Import):
            for alias in x.names:
                if alias.name.split(".")[0] in BANNED_IMPORTS:
                    return "unsafe_import"
        if isinstance(x,ast.ImportFrom) and x.module \
                and x.module.split(".")[0] in BANNED_IMPORTS:
            return "unsafe_import"
        if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) \
                and x.func.id in BANNED_CALLS:
            return "unsafe_builtin_call"
    if not found_jit:
        return "missing_triton_jit"
    # A grid launch is *not* proof of semantic correctness. Some correct
    # examples launch kernels in separate functions. Do not gate on this.
    return "basic_static_pass"

def group_for(row,filename):
    meta=row["metadata"]
    if filename.endswith("combined_repair.jsonl"):
        if meta.get("sft_mode")!="repair":
            raise ValueError("Repair row mode mismatch")
        return "coldstart_repair"
    if meta.get("sft_mode")!="direct":
        raise ValueError("Direct row mode mismatch")
    if meta.get("source_collection")=="makora_only_v1" \
            or meta.get("source")=="makora":
        return "makora"
    if meta.get("source")=="coldstart":
        return "coldstart_direct"
    raise ValueError("Unknown source provenance")

def manifest_check(root,makora):
    if not root.is_dir() or not makora.is_dir() or \
            root.is_symlink() or makora.is_symlink():
        raise ValueError("Original release directory missing/symlinked")
    m=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    ma=json.loads((makora/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema_version")!="pynova_dual_source_qlora_candidate_v1" \
       or m.get("training_approved") is not False \
       or m.get("original_release_files_modified") is not False:
        raise ValueError("Unexpected combined source release")
    if ma.get("schema_version")!="pynova_makora_training_release_v1":
        raise ValueError("Unexpected Makora source release")
    for name in SFT:
        label=name.split("/")[-1].replace(".jsonl","")
        spec=m["output_files"][label]
        p=root/name
        if spec["path"]!=name or p.is_symlink() or \
                digest_file(p)!=spec["sha256"]:
            raise ValueError(f"Source SFT sha256/path mismatch {name}")
    if sum(m["output_files"][x]["rows"] for x in
           ("combined_direct","combined_repair"))!=m["combined_candidate_rows"]:
        raise ValueError("Unexpected source row count")
    hold={}
    for name in ("dev","final"):
        file=f"makora_train_{name}_reference_tasks.jsonl"
        path=makora/file
        if path.is_symlink() or digest_file(path)!=ma["files"][file]["sha256"]:
            raise ValueError(f"Heldout sha256 mismatch: {file}")
        hold[name]={row["parent_task_id"].split(":",1)[-1]
                    for _,row in each_jsonl(path)}
        if len(hold[name])!=ma["files"][file]["rows"]:
            raise ValueError("Duplicate heldout parent identity")
    if hold["dev"] & hold["final"]:
        raise ValueError("DEV/FINAL overlap")
    return m,hold

def load_tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoConfig
    root=Path(snapshot_download(MODEL,revision=REVISION,local_files_only=True))
    cfg=AutoConfig.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    if root.name!=REVISION or cfg.model_type!="qwen3":
        raise ValueError("Pinned model revision/architecture mismatch")
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,
                                     trust_remote_code=False)
    if not tok.chat_template:raise ValueError("Pinned tokenizer has no chat template")
    return tok,digest_bytes(tok.chat_template.encode())

def check_messages(msgs):
    if not isinstance(msgs,list) or len(msgs)<2 \
       or not isinstance(msgs[-1],dict) or msgs[-1].get("role")!="assistant" \
       or not isinstance(msgs[-2],dict) or msgs[-2].get("role")!="user":
        return "invalid_chat_turn_sequence"
    for msg in msgs:
        if not isinstance(msg,dict) or msg.get("role") not in \
            ("system","developer","user","assistant") \
           or not isinstance(msg.get("content"),str) or not msg["content"]:
            return "invalid_chat_message"
    return None

def tokenized(tok,msgs):
    prefix=tok.apply_chat_template(msgs[:-1],tokenize=True,
                                   add_generation_prompt=True)
    full=tok.apply_chat_template(msgs,tokenize=True,
                                 add_generation_prompt=False)
    if not isinstance(prefix,list) or not isinstance(full,list) \
       or full[:len(prefix)]!=prefix or len(full)-len(prefix)<8:
        raise ValueError("Qwen3 template assistant boundary invalid")
    return full,len(prefix)

def sliding_windows(full,prefix,max_seq,assistant_span):
    """Exactly-once assistant token labels; original left context is clipped."""
    if not (0 < prefix < len(full) and 0 < assistant_span < max_seq):
        raise ValueError("Invalid window configuration")
    for begin in range(prefix,len(full),assistant_span):
        end=min(len(full),begin+assistant_span)
        start=max(0,end-max_seq)
        tokens=full[start:end]
        loss_start=begin-start
        if not 0<=loss_start<len(tokens)<=max_seq:
            raise ValueError("Window assistant label invariants failed")
        yield {
            "input_ids":tokens,
            "prefix_length":loss_start,
            "assistant_tokens":end-begin,
            "original_assistant_start":begin-prefix,
            "original_assistant_end":end-prefix,
            "left_context_dropped_tokens":start,
            "left_context_tokens":loss_start,
        }

def qa_prepare(args):
    root=args.data.expanduser().resolve()
    makora=args.makora.expanduser().resolve()
    out=args.output.expanduser().resolve()
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise FileExistsError("Output must be a new directory under existing parent")
    m,hold=manifest_check(root,makora)
    tok,tok_sha=load_tokenizer()
    out.mkdir()
    good=out/"accepted_examples.jsonl"
    bad=out/"quarantined_examples.jsonl"
    chunks=out/"tokenized_train_windows.jsonl"
    counts=Counter()
    rejects=Counter()
    sources=Counter()
    chunks_by=Counter()
    tokens_by=Counter()
    prompts_by=Counter()
    dropped_ctx_windows=Counter()
    targets_seen=Counter()
    parent_counts=Counter()
    uniq_msg=set()
    with good.open("x",encoding="utf-8") as yes, \
         bad.open("x",encoding="utf-8") as no, \
         chunks.open("x",encoding="utf-8") as pack:
        for filename in SFT:
            scanned_file=0
            for idx,row in each_jsonl(root/filename):
                scanned_file+=1
                counts["scanned"]+=1
                meta=row.get("metadata")
                if not isinstance(meta,dict):
                    raise ValueError(f"Corrupt source metadata {filename}:{idx}")
                group=group_for(row,filename)
                sources[group]+=1
                parent=meta.get("canonical_reference_ast_sha256")
                if not isinstance(parent,str) or not HEX.fullmatch(parent):
                    raise ValueError("Source ancestry identity corrupt")
                if parent in hold["dev"] or parent in hold["final"]:
                    raise ValueError("Heldout leakage discovered in combined source")
                msgs=row.get("messages")
                cause=check_messages(msgs)
                if cause is None:
                    target=msgs[-1]["content"]
                    if digest_bytes(target.encode())!=meta.get("target_sha256"):
                        raise ValueError("Source hash changed since release")
                    cause=code_check(target)
                    if cause=="basic_static_pass":cause=None
                if cause is None:
                    msg_sha=digest_bytes(json.dumps(msgs,ensure_ascii=False,
                                                   sort_keys=True).encode())
                    if (parent,msg_sha) in uniq_msg:
                        cause="duplicate_identical_parent_conversation"
                    else:uniq_msg.add((parent,msg_sha))
                if cause:
                    rejects[cause]+=1
                    no.write(json.dumps({
                        "file":filename,"row_number":idx,"group":group,
                        "parent_ast_sha256":parent,
                        "target_sha256":meta.get("target_sha256"),
                        "reason":cause},sort_keys=True)+"\n")
                    continue
                full,prefix=tokenized(tok,msgs)
                count=0
                target_tokens=len(full)-prefix
                key=f"{filename}:{idx}"
                seen=0
                for window in sliding_windows(full,prefix,args.max_seq,args.assistant_span):
                    window.update({
                        "source_row_id":key,
                        "source_group":group,
                        "parent_ast_sha256":parent,
                        "target_sha256":meta["target_sha256"],
                        "source_chat_sha256":msg_sha,
                        "original_full_sequence_tokens":len(full),
                        "original_prompt_tokens":prefix,
                        "original_target_tokens":target_tokens,
                        "source_target_complete_across_windows":True,
                    })
                    pack.write(json.dumps(window,sort_keys=True,
                                          separators=(",",":"))+"\n")
                    chunks_by[group]+=1
                    tokens_by[group]+=window["assistant_tokens"]
                    seen+=window["assistant_tokens"]
                    if window["left_context_dropped_tokens"]:
                        dropped_ctx_windows[group]+=1
                    count+=1
                if seen!=target_tokens:
                    raise ValueError("Target label coverage mismatch")
                counts["accepted"]+=1
                parent_counts[parent]+=1
                targets_seen[group]+=target_tokens
                prompts_by[group]+=prefix
                yes.write(json.dumps({
                    "source_row_id":key,"source_group":group,
                    "parent_ast_sha256":parent,
                    "source_chat_sha256":msg_sha,
                    "target_sha256":meta["target_sha256"],
                    "messages_count":len(msgs),
                    "prompt_tokens":prefix,"assistant_target_tokens":target_tokens,
                    "complete_assistant_target_covered":True,
                    "training_chunks":count,
                    "source_label_locally_gpu_verified":meta.get(
                        "local_gpu_correctness_verified",False
                    ),
                },sort_keys=True)+"\n")
                if counts["scanned"]%1000==0:
                    print_json({"event":"qa_progress","rows_scanned":counts["scanned"],
                      "accepted":counts["accepted"],"rejected":sum(rejects.values()),
                      "packed_windows":sum(chunks_by.values())})
            expected=m["output_files"][filename.split("/")[-1].replace(".jsonl","")]["rows"]
            if scanned_file!=expected:
                raise ValueError("Unexpected per-file row count")
    if counts["scanned"]!=m["combined_candidate_rows"] or \
            counts["accepted"]+sum(rejects.values())!=counts["scanned"] or \
            sum(tokens_by.values())!=sum(targets_seen.values()):
        raise ValueError("Source completeness/QA accounting failed")
    if counts["accepted"]<1000:
        raise ValueError("Too few static-valid examples to proceed")
    report={
        "schema_version":VERSION,
        "status":"experimentally_prepared_not_training_approved",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "base_model":MODEL,"model_revision":REVISION,
        "source_manifest_sha256":digest_file(root/"manifest.json"),
        "makora_manifest_sha256":digest_file(makora/"manifest.json"),
        "source_raw_rows":counts["scanned"],
        "accepted_rows":counts["accepted"],
        "quarantined_rows":sum(rejects.values()),
        "quarantine_reasons":dict(rejects),
        "original_group_counts":dict(sources),
        "accepted_by_group":dict(Counter(
            row["source_group"] for _,row in each_jsonl(good)
        )),
        "packed_windows_by_group":dict(chunks_by),
        "total_packed_windows":sum(chunks_by.values()),
        "assistant_target_tokens_by_group":dict(targets_seen),
        "assistant_label_tokens_saved_by_group":dict(tokens_by),
        "original_prompt_tokens_by_group":dict(prompts_by),
        "windows_with_left_context_clipped_by_group":dict(dropped_ctx_windows),
        "max_window_tokens":args.max_seq,
        "assistant_chunk_tokens":args.assistant_span,
        "context_truncation_policy":"contiguous_tail_window_outside_prior_context; every accepted assistant target token trained exactly once",
        "complete_target_token_coverage":True,
        "all_accepted_examples_have_at_least_one_chunk":True,
        "complete_original_prompt_context_not_preserved":True,
        "static_quality_not_numerical_correctness":True,
        "generated_code_executed":False,
        "source_label_correctness_unverified":True,
        "makora_dev_final_parent_overlap":0,
        "number_of_distinct_accepted_parents":len(parent_counts),
        "most_repeated_parent_row_counts":sorted(parent_counts.values(),reverse=True)[:10],
        "chat_template_sha256":tok_sha,
        "files":{p.name:{"sha256":digest_file(p),
                         "rows":sum(1 for _ in each_jsonl(p))}
                 for p in (good,bad,chunks)},
        "training_approved":False,
        "next_step":"Experimental QLoRA with explicit acknowledgment and heldout eval",
    }
    save_new(out/"qa_manifest.json",report)
    print("=== PY//NOVA FULL CORPUS QA REPORT ===",flush=True)
    for key in ("source_raw_rows","accepted_rows","quarantined_rows",
                "quarantine_reasons","accepted_by_group","total_packed_windows",
                "packed_windows_by_group","assistant_target_tokens_by_group",
                "windows_with_left_context_clipped_by_group"):
        print_json({key:report[key]})
    print("Prepared pack:",chunks,flush=True)
    print("Quality gate: static only, no generated code executed.",flush=True)

def self_test():
    import torch  # library import only, not any candidate code
    code=("import torch\nimport triton\n"
          "@triton.jit\ndef kern(A): return\n"
          "class ModelNew(torch.nn.Module):\n"
          " def forward(self,x): return x\n")
    assert code_check(code)=="basic_static_pass"
    assert code_check("class ModelNew: pass")=="missing_ModelNew_forward"
    assert code_check("import subprocess\n"+code)=="unsafe_import"
    seq=list(range(31))
    chunks=list(sliding_windows(seq,8,12,5))
    assert sum(x["assistant_tokens"] for x in chunks)==23
    assert [x["original_assistant_start"] for x in chunks]==[0,5,10,15,20]
    assert all(len(x["input_ids"])<=12 for x in chunks)
    assert all(x["assistant_tokens"]==len(x["input_ids"])-x["prefix_length"] for x in chunks)
    assert [t for x in chunks for t in x["input_ids"][x["prefix_length"]:]] == seq[8:]
    for bad_prefix,bad_max,bad_span in ((0,12,5),(31,12,5),(8,12,12),(8,12,0)):
        try:
            list(sliding_windows(seq,bad_prefix,bad_max,bad_span))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid window configuration not rejected")
    print("Full-corpus QA/window pack self-test: 9 checks passed")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--data",type=Path,
                    default=Path.home()/"pynova-corpus-v2/combined-qlora-candidate-001")
    ap.add_argument("--makora",type=Path,
                    default=Path.home()/"pynova-corpus-v1/releases/makora-only-v1")
    ap.add_argument("--output",type=Path)
    ap.add_argument("--max-seq",type=int,default=1536)
    ap.add_argument("--assistant-span",type=int,default=768)
    args=ap.parse_args()
    if args.self_test:self_test()
    else:
        if args.output is None or not 768<=args.max_seq<=4096 \
           or not 128<=args.assistant_span<=args.max_seq-256:
            ap.error("Specify new --output, context <=4096 and >=256 context tokens")
        qa_prepare(args)
