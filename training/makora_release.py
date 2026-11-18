"""Makora-only *release builder* from existing Dataset-downloaded files.

NEVER calls Hugging Face, never starts/changes Dataset ingestion and never
imports or executes candidate Python. Only accepts operator-selected, stable
local train/test artifacts. The upstream test partition is never SFT input.
"""
from __future__ import annotations

import argparse
import ast
import builtins
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path
import re

VERSION = "pynova_makora_training_release_v1"
UPSTREAM = "makora-ai/triton-gpu-latency"
MAX_CANDIDATES_PER_PARENT = 10
SOURCE_SIZE_LIMIT = 400_000


def digest(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8*1024*1024), b""):
            h.update(buf)
    return h.hexdigest()


def stable(path: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError("Input must be existing nonsymlink Dataset artifact: "+str(path))


def input_rows(path: Path):
    stable(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        if not {"x", "y"} <= set(pf.schema_arrow.names):
            raise ValueError("Parquet must have original Makora x/y columns")
        for batch in pf.iter_batches(batch_size=256):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if line.strip():
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        raise ValueError(f"Non-object row at {path}:{lineno}")
                    yield obj
    else:
        raise ValueError("Only existing JSONL or Parquet artifacts supported")


def raw_program(row):
    # Dataset may retain the original combined Makora program under either key.
    for k in ("x", "program", "original_program"):
        value = row.get(k)
        if isinstance(value, str):
            return value
    return None


def upstream_latency(row):
    # Do not count separate perf labels as measured local success.
    return row.get("y") if "y" in row else row.get("upstream_latency")


def lineno(n):
    decorators = getattr(n, "decorator_list", ())
    return min([n.lineno]+[d.lineno for d in decorators])


def verify_candidate_dependencies(candidate: str) -> None:
    """Fail closed when module globals needed by ModelNew are missing.

    Uses stdlib symtable only. This is static completeness, not verified
    importability, GPU safety or numerical correctness.
    """
    import symtable
    # ast.parse accepts certain compile-time-invalid Python, including
    # duplicate function argument names. Treat each such Makora row as a
    # source rejection, NOT a fatal corpus-ingestion failure.
    try:
        module=symtable.symtable(candidate,"<inert candidate>","exec")
    except SyntaxError as exc:
        reason=("candidate_duplicate_argument_name"
                if "duplicate argument" in (exc.msg or "")
                else "candidate_invalid_symbol_table")
        raise ValueError(reason) from exc
    except (ValueError, RecursionError, MemoryError) as exc:
        raise ValueError("candidate_invalid_symbol_table") from exc
    defined={s.get_name() for s in module.get_symbols()
             if s.is_assigned() or s.is_imported() or s.is_namespace()}
    safe=set(dir(builtins)) | {"__name__","__file__","__package__"}
    missing=set()
    def inspect(scope):
        for symbol in scope.get_symbols():
            if (symbol.is_global() and symbol.is_referenced()
                    and symbol.get_name() not in defined
                    and symbol.get_name() not in safe):
                missing.add(symbol.get_name())
        for child in scope.get_children():
            inspect(child)
    inspect(module)
    if missing:
        raise ValueError("missing_candidate_global_dependencies:"+",".join(
            sorted(missing)[:12]))
    if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
           and n.func.id in {"exec","eval","compile","__import__"}
           for n in ast.walk(ast.parse(candidate))):
        raise ValueError("candidate_uses_dynamic_code_execution")


def source_parts(raw):
    """Conservative AST partition at original Model+helpers boundary.

    Duplicates original imports into both modules; never injects an optimized
    definition into the reference prompt. Fails closed on interleaved content.
    """
    if not isinstance(raw, str) or not 100 <= len(raw) <= SOURCE_SIZE_LIMIT:
        raise ValueError("invalid_program_length")
    try:
        tree = ast.parse(raw)
    except (SyntaxError, RecursionError, ValueError, MemoryError):
        raise ValueError("combined_program_syntax")
    names = Counter(n.name for n in tree.body
                    if isinstance(n, (ast.ClassDef, ast.FunctionDef)))
    if (names["Model"] != 1 or names["ModelNew"] != 1
            or names["get_inputs"] != 1 or names["get_init_inputs"] != 1):
        raise ValueError("missing_unique_model_or_input_helpers")
    core = [n for n in tree.body if isinstance(n, (ast.FunctionDef,ast.ClassDef))
            and n.name in {"Model", "get_inputs", "get_init_inputs"}]
    optimized = next(n for n in tree.body
                     if isinstance(n, ast.ClassDef) and n.name == "ModelNew")
    boundary = max(n.end_lineno for n in core)
    if lineno(optimized) <= boundary:
        raise ValueError("interleaved_reference_candidate")
    before = [n for n in tree.body if lineno(n) <= boundary
              and not isinstance(n, (ast.Import, ast.ImportFrom))]
    after = [n for n in tree.body if lineno(n) > boundary
             and not isinstance(n, (ast.Import, ast.ImportFrom))]
    if any(getattr(n, "end_lineno", 0) > boundary for n in before):
        raise ValueError("interleaved_top_level_source")
    if any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in before):
        raise ValueError("candidate_leaks_into_reference")
    if not any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in after):
        raise ValueError("candidate_missing_after_helpers")
    # Avoid import-time execution and multiline comment cut errors: collect AST
    # spans rather than split at first/second 'import triton'.
    imported = [n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    lines = raw.splitlines(keepends=True)
    def emit(nodes):
        ordered = sorted({id(n):n for n in nodes}.values(), key=lineno)
        return "\n\n".join("".join(lines[lineno(n)-1:n.end_lineno]).strip("\n")
                           for n in ordered).strip()+"\n"
    ref = emit(imported + before)
    candidate = emit(imported + after)
    if "ModelNew" in {n.name for n in ast.walk(ast.parse(ref))
                      if isinstance(n, ast.ClassDef)}:
        raise ValueError("target_leaked_into_prompt")
    if not any(isinstance(n, ast.ClassDef) and n.name=="Model"
               for n in ast.parse(ref).body):
        raise ValueError("reference_missing_Model")
    src = ast.parse(candidate)
    models = [n for n in src.body if isinstance(n,ast.ClassDef)
              and n.name=="ModelNew"]
    if len(models)!=1 or not any(isinstance(n,ast.FunctionDef)
                                 and n.name=="forward"
                                 for n in models[0].body):
        raise ValueError("candidate_missing_ModelNew_forward")
    jit_names=set()
    for n in src.body:
        if isinstance(n,ast.FunctionDef) and any(
            isinstance(d,ast.Attribute) and d.attr=="jit"
            and isinstance(d.value,ast.Name) and d.value.id=="triton"
            for d in n.decorator_list):
            jit_names.add(n.name)
    # Only count launches reachable from ModelNew.forward through direct
    # helper calls. A dummy unused @jit is never a positive SFT candidate.
    helpers={n.name:n for n in src.body if isinstance(n,ast.FunctionDef)}
    for n in models[0].body:
        if isinstance(n,ast.FunctionDef):
            helpers["self."+n.name]=n
    def reachable_launch(node, visited):
        for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
            f=call.func
            if (isinstance(f,ast.Subscript) and
                    isinstance(f.value,ast.Name) and f.value.id in jit_names):
                return True
            direct=(f.id if isinstance(f,ast.Name) else
                    "self."+f.attr if isinstance(f,ast.Attribute)
                    and isinstance(f.value,ast.Name) and f.value.id=="self"
                    else None)
            if direct and direct in helpers and direct not in visited:
                if reachable_launch(helpers[direct],visited|{direct}):
                    return True
        return False
    forward=next(n for n in models[0].body
                 if isinstance(n,ast.FunctionDef) and n.name=="forward")
    if not jit_names or not reachable_launch(forward,{"self.forward"}):
        raise ValueError("missing_active_triton_jit_launch")
    for n in src.body:
        if isinstance(n,ast.Expr) and not isinstance(n.value,ast.Constant):
            raise ValueError("candidate_top_level_side_effect")
    verify_candidate_dependencies(candidate)
    if "<<<" in raw or "cuda_runtime.h" in raw:
        raise ValueError("native_cuda_cpp_outside_scope")
    return ref, candidate


def reference_identity(ref):
    """Ignore candidate-added imports; compare task definitions structurally."""
    tree=ast.parse(ref)
    core=[n for n in tree.body
          if isinstance(n,(ast.ClassDef,ast.FunctionDef))
          and n.name in {"Model","get_inputs","get_init_inputs"}]
    if len(core)!=3:
        raise ValueError("Missing original task/model helpers for identity")
    norm="|".join(ast.dump(n,annotate_fields=True,include_attributes=False)
                  for n in core)
    return digest(norm.encode())


def near_identity(ref):
    """Conservative family key: forward operator tree with constants erased."""
    tree=ast.parse(ref)
    model=next(n for n in tree.body
               if isinstance(n,ast.ClassDef) and n.name=="Model")
    forward=next(n for n in model.body
                 if isinstance(n,ast.FunctionDef) and n.name=="forward")
    class StripConstants(ast.NodeTransformer):
        def visit_Constant(self,node):
            if isinstance(node.value,(int,float,complex,str)):
                return ast.copy_location(ast.Constant(value="<literal>"),node)
            return node
    core=StripConstants().visit(ast.fix_missing_locations(ast.parse(
        ast.unparse(forward)))).body[0]
    return digest(ast.dump(core,annotate_fields=True,include_attributes=False).encode())


def family(reference):
    tree=ast.parse(reference)
    funcs=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)
           and n.name=="forward"]
    if not funcs:
        return "other"
    calls=[]
    for node in ast.walk(funcs[0]):
        if isinstance(node,ast.Call):
            f=node.func
            if isinstance(f,ast.Attribute):
                calls.append(f.attr.lower())
            elif isinstance(f,ast.Name):
                calls.append(f.id.lower())
    names=set(calls)
    for label, keys in [
        ("attention", {"scaled_dot_product_attention","multi_head_attention_forward"}),
        ("convolution", {"conv1d","conv2d","conv3d","convolution","conv_transpose2d"}),
        ("matmul", {"matmul","mm","bmm","einsum","linear","addmm"}),
        ("normalization", {"layer_norm","batch_norm","group_norm","instance_norm"}),
        ("softmax", {"softmax","log_softmax"}),
        ("reduction", {"sum","mean","amax","amin","max","min","prod","argmax"}),
        ("activation", {"gelu","silu","relu","sigmoid","tanh","softplus"}),
        ("elementwise", {"add","mul","div","sub","exp","log","sin","cos","sqrt"})]:
        if names & keys:
            return label
    return "other"


def write_json(f, row):
    f.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n")


def pin_overlaps(files):
    maps, counts = {}, {}
    for label, path in files:
        stable(path)
        ids=set()
        for row in input_rows(path):
            ref=row.get("python_reference_text") or row.get("reference_python_text")
            if ref is None:
                raw=raw_program(row)
                if raw:
                    try:
                        ref,_ = source_parts(raw)
                    except ValueError:
                        continue
            if not isinstance(ref,str):
                continue
            try:
                ids.add(reference_identity(ref))
            except (SyntaxError,ValueError):
                continue
        maps[label]=ids
        counts[label]=len(ids)
    return maps, counts


def select_audit(items, cap=200):
    """Deterministic, family-stratified audit: distinct parents first.

    Once every represented parent has one candidate, fill the queue from
    other SHA-distinct candidates. Never mutate input or use outcome data.
    """
    strata=defaultdict(list)
    for x in items:
        strata[x["family"]].append(x)
    for v in strata.values():
        v.sort(key=lambda x:digest(
            (x["parent_task_id"]+"|"+x["target_sha256"]).encode()))
    selected=[]
    chosen=set()
    per_parent=Counter()
    for distinct_first in (True,False):
        while len(selected)<cap:
            progressed=False
            for fam in sorted(strata):
                batch=strata[fam]
                choice=None
                for j,item in enumerate(batch):
                    if item["target_sha256"] in chosen:
                        continue
                    if distinct_first and per_parent[item["parent_task_id"]]:
                        continue
                    if per_parent[item["parent_task_id"]] >= MAX_CANDIDATES_PER_PARENT:
                        continue
                    choice=j
                    break
                if choice is not None:
                    x=batch.pop(choice)
                    selected.append(x)
                    chosen.add(x["target_sha256"])
                    per_parent[x["parent_task_id"]]+=1
                    progressed=True
                    if len(selected)==cap:
                        break
            if not progressed:
                break
    return selected


def preflight_files(root: Path):
    names=[
        "manifest.json", "HANDOFF.md", "quality_audit_report.json",
        "processed/train/sft_direct.jsonl",
        "processed/train/sft_repair_targets.jsonl",
        "processed/train/rl_tasks.jsonl",
        "processed/train/evaluation_exclusions.jsonl",
        "processed/train/stratified_audit_queue.jsonl",
        "index.sqlite",
    ]
    return [{"path":name,"exists":(root/name).is_file(),
             "bytes":(root/name).stat().st_size if (root/name).is_file() else None}
            for name in names]


def inspect(args):
    root=args.dataset_root.expanduser()
    if not root.is_dir():
        raise ValueError("Existing Dataset root not found: "+str(root))
    report={"dataset_root":str(root.resolve()), "artifacts":preflight_files(root),
            "makora_candidates": [], "no_download_or_ingestion":True}
    sources=root/"processed/sources/makora"
    if sources.is_dir():
        report["makora_candidates"]=[
            {"file":str(p.relative_to(root)), "bytes":p.stat().st_size}
            for p in sorted(sources.rglob("*"))
            if p.is_file() and p.suffix in (".jsonl",".parquet",".json")][:80]
    raw=root/"raw"
    if raw.is_dir():
        report["raw_candidates"]=[
            {"file":str(p.relative_to(root)), "bytes":p.stat().st_size}
            for p in sorted(raw.rglob("*"))
            if p.is_file() and p.suffix in (".jsonl",".parquet")][:80]
    for name in ["manifest.json","quality_audit_report.json"]:
        p=root/name
        if p.is_file():
            try:
                doc=json.loads(p.read_text(encoding="utf8"))
                report[name.replace(".json","_keys")]=list(doc)[:75]
                report[name.replace(".json","_status")]={
                    k:doc.get(k) for k in ("status","state","completed","source_revision")
                    if k in doc}
            except (OSError,ValueError):
                report[name.replace(".json","_parse_error")]=True
    for name in ["processed/train/sft_direct.jsonl",
                 "processed/train/rl_tasks.jsonl"]:
        p=root/name
        if p.is_file():
            with p.open(encoding="utf8") as f:
                for line in f:
                    if line.strip():
                        try:
                            row=json.loads(line)
                            report[name+"_first_row_keys"]=list(row)[:90]
                        except ValueError:
                            report[name+"_first_row_parse_error"]=True
                        break
    print(json.dumps(report,indent=2))
    return report


def build(args):
    from training.drkernel_poc_train import snapshot_path, tokenizer_for
    from training.drkernel_poc_contract import build_prompt, tokenize_target
    if not 1 <= args.max_solutions_per_parent <= MAX_CANDIDATES_PER_PARENT:
        raise ValueError("Maximum candidate solutions per task is 1..10")
    if not 1 <= args.audit_cases <= 200:
        raise ValueError("Audit selection must be 1..200 candidates")
    if not args.source_revision or not re.fullmatch("[0-9a-f]{40}",args.source_revision):
        raise ValueError("Dataset upstream revision must be exact pinned 40-hex SHA")
    train,test=args.train_input.expanduser(),args.test_input.expanduser()
    for p in (train,test):
        stable(p)
    if train.resolve()==test.resolve():
        raise ValueError("Makora upstream TEST must remain separate")
    train_hash=file_hash(train); test_hash=file_hash(test)
    if (train_hash!=args.train_sha256 or test_hash!=args.test_sha256):
        raise ValueError("Original Dataset artifacts changed or were not pinned")
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("Release output exists, never overwrite")
    if not args.output.parent.is_dir():
        raise ValueError("Create release parent directory first")
    overlap_files=[]
    for raw in args.overlap:
        label,sep,path=raw.partition("=")
        if not sep or label not in ("coldstart","drkernel_rl","existing_eval","validation"):
            raise ValueError("Overlap must be label=/exact/path")
        overlap_files.append((label,Path(path).expanduser()))
    overlaps, overlap_counts=pin_overlaps(overlap_files)
    # Compute upstream TEST ancestry. Do not export test solutions as training.
    test_ids=set()
    test_count=Counter()
    for row in input_rows(test):
        test_count["raw"]+=1
        raw=raw_program(row)
        if raw:
            try:
                # Test ancestry is defined by the *reference*, even if its
                # candidate is malformed or lacks a working ModelNew.
                # Do not gate contamination checks on solution validity.
                test_ids.add(reference_identity(raw))
                test_count["parseable"]+=1
            except (ValueError, SyntaxError, RecursionError, MemoryError):
                test_count["unparseable"]+=1
    # Tokenizer is the actual local released DrKernel-8B snapshot.
    tokroot,_=snapshot_path()
    tok=tokenizer_for(tokroot)
    args.output.mkdir()
    state=Counter()
    reasons=Counter()
    groups=defaultdict(dict)
    seen_solutions=defaultdict(set)
    seen_solution_asts=defaultdict(set)
    near_groups={}
    references={}
    evidence=args.output/"candidate_evidence.jsonl"
    with evidence.open("x",encoding="utf8") as e:
        for i,row in enumerate(input_rows(train)):
            state["raw_candidates"]+=1
            raw=raw_program(row)
            latency=upstream_latency(row)
            success=(type(latency) in (int,float) and
                     math.isfinite(latency) and latency > 0)
            if success:
                state["upstream_latency_nonnull"]+=1
            info={"upstream_row_index":i,"upstream_split":"train",
                  "upstream_latency":latency if success else None,
                  "upstream_latency_present":success,
                  "raw_program_sha256":digest(raw.encode()) if
                    isinstance(raw,str) else None,
                  "raw_program_chars":len(raw) if isinstance(raw,str) else None,
                  "local_gpu_verified":False}
            try:
                ref,src=source_parts(raw)
                ref_sha=reference_identity(ref)
                src_sha=digest(src.encode())
                info.update(parent_task_id="makora:"+ref_sha,
                            reference_ast_sha256=ref_sha,
                            target_sha256=src_sha)
                category=family(ref)
                near=near_identity(ref)
                info["family"]=category
                info["near_duplicate_group_sha256"]=near
                if ref_sha in test_ids:
                    raise ValueError("overlap_upstream_test")
                matched=[label for label,values in overlaps.items()
                         if ref_sha in values]
                info["overlap_sources"]=matched
                info["exposure_status"]=(
                    "known_overlap" if matched else
                    "unresolved_unchecked" if
                    set(("coldstart","drkernel_rl","existing_eval","validation"))
                    - set(overlaps) else "not_detected_by_ast_matching")
                if matched:
                    raise ValueError("known_overlap_external_or_eval")
                if not success:
                    raise ValueError("upstream_latency_missing_or_invalid")
                if src_sha in seen_solutions[ref_sha]:
                    raise ValueError("duplicate_solution_exact")
                syntax_hash=digest(ast.dump(ast.parse(src),
                    include_attributes=False).encode())
                if syntax_hash in seen_solution_asts[ref_sha]:
                    raise ValueError("duplicate_solution_ast")
                seen_solutions[ref_sha].add(src_sha)
                seen_solution_asts[ref_sha].add(syntax_hash)
                info["solution_ast_sha256"]=syntax_hash
                # Stable candidate selection by within-parent positive latency.
                item={"task_id":"makora:"+ref_sha,
                      "parent_task_id":"makora:"+ref_sha,
                      "task_group_id":"makora-near:"+near,
                      "split":"train", "reference_python_text":ref,
                      "reference_sha256":digest(ref.encode()),
                      "target_source":src,"target_sha256":src_sha,
                      "family":category,"upstream_latency":latency,
                      "source_revision":args.source_revision,
                      "evidence_status":"upstream_latency_unverified",
                      "local_gpu_verified":False}
                # Keep only the 10 fastest upstream-latency candidates per
                # reference. Preserve all row-level provenance in evidence.
                group=groups[ref_sha]
                if len(group) < args.max_solutions_per_parent:
                    group[src_sha]=item
                else:
                    worst=max(group,key=lambda k:(
                        group[k]["upstream_latency"],group[k]["target_sha256"]))
                    if (latency,src_sha)<(
                            group[worst]["upstream_latency"],worst):
                        del group[worst]
                        group[src_sha]=item
                near_groups[ref_sha]=near
                references[ref_sha]=ref
                info["status"]="upstream_eligible_static_pass"
                state["upstream_eligible_static_pass"]+=1
            except (ValueError,SyntaxError,TypeError) as err:
                msg=str(err)
                info["status"]="excluded"
                info["reason"]=msg
                reasons[msg]+=1
            write_json(e,info)
            if i and i%50000==0:
                print(json.dumps({"processed":i,"eligible":state["upstream_eligible_static_pass"]}),
                      flush=True)
    # Detect in-flight modifications even if the operator supplied an old hash.
    if file_hash(train)!=train_hash or file_hash(test)!=test_hash:
        raise ValueError("Dataset import artifacts changed during release build")
    if (state["raw_candidates"]!=args.expected_train_rows
            or test_count["raw"]!=args.expected_test_rows):
        raise ValueError(
            "Dataset upstream partition incomplete or changed: "
            f"train={state['raw_candidates']}/{args.expected_train_rows}, "
            f"test={test_count['raw']}/{args.expected_test_rows}; "
            "preserve partial evidence and do not call it a training release")
    selected=[]
    for group,solutions in groups.items():
        ranked=sorted(solutions.values(),key=lambda x:(
            x["upstream_latency"],x["target_sha256"]))
        selected.extend(ranked[:args.max_solutions_per_parent])
    state["unique_reference_groups"]=len(groups)
    state["selected_pre_token_check"]=len(selected)
    state["unique_candidate_sources"]=sum(map(len,seen_solutions.values()))
    family_counts=Counter(x["family"] for x in selected)
    admitted=[]
    for x in selected:
        try:
            prompt=build_prompt(x["reference_python_text"])
            enc=tokenize_target(tok,{"task_id":x["task_id"],
                "prompt":prompt,"target_source":x["target_source"]},
                args.max_tokens)
            y=dict(x);y["prompt"]=prompt
            y["total_tokens"]=enc["total_tokens"]
            y["target_tokens"]=enc["target_tokens"]
            y["prefix_tokens"]=enc["prefix_tokens"]
            admitted.append(y)
        except (ValueError,TypeError,RuntimeError) as err:
            reasons["prompt_or_token_failure:"+type(err).__name__]+=1
    parents=sorted({x["parent_task_id"] for x in admitted})
    if not parents:
        raise ValueError("No fully complete Makora ModelNew solutions survived")
    # Take dev/final from upstream TRAIN ancestry only; reserve Makora upstream
    # TEST intact for external diagnostics and never use it as training material.
    reserved={}
    for parent in parents:
        # Assign every near-duplicate reference family to the same split.
        group_sha=near_groups[parent[len("makora:"):]]
        bucket=int(digest(("pynova_makora_v1/"+group_sha).encode())[:8],16)%20
        reserved[parent]="dev" if bucket==0 else "final" if bucket==1 else "train"
    train_rows=[x for x in admitted if reserved[x["parent_task_id"]]=="train"]
    dev_parents={p for p in parents if reserved[p]=="dev"}
    final_parents={p for p in parents if reserved[p]=="final"}
    rl_tasks={}
    admitted_train_parents={z["parent_task_id"] for z in train_rows}
    for x in admitted:
        if x["parent_task_id"] not in admitted_train_parents:
            continue
        rl_tasks.setdefault(x["parent_task_id"],{
            "task_id":x["task_id"],"parent_task_id":x["parent_task_id"],
            "task_group_id":x["task_group_id"],"split":"train",
            "reference_python_text":x["reference_python_text"],
            "reference_sha256":x["reference_sha256"],
            "input_provider":"source_helpers",
            "correctness_contract":{
                "task_id":x["task_id"],"sha256":None,
                "verifier":"dataset_common_modelnew_pending",
                "backend_requirements":{"must_execute_triton":True},
                "verification_status":"not_yet_instantiated"},
            "source":"makora", "upstream_split":"train"})
    output_names={}
    def dump(name,records):
        p=args.output/name
        with p.open("x",encoding="utf8") as f:
            for item in records:
                write_json(f,item)
        output_names[name]={"rows":len(records),"sha256":file_hash(p)}
    dump("sft_train.jsonl",train_rows)
    dump("rl_train_tasks.jsonl",list(rl_tasks.values()))
    dump("makora_train_dev_reference_tasks.jsonl",[
        {"parent_task_id":p,"split":"dev","reference_sha256":digest(references[p[7:]].encode())}
        for p in sorted(dev_parents)])
    dump("makora_train_final_reference_tasks.jsonl",[
        {"parent_task_id":p,"split":"final","reference_sha256":digest(references[p[7:]].encode())}
        for p in sorted(final_parents)])
    overlap_rows=[]
    with evidence.open(encoding="utf8") as f:
        for line in f:
            item=json.loads(line)
            if item.get("reason") in (
                "known_overlap_external_or_eval","overlap_upstream_test"):
                overlap_rows.append(item)
    dump("known_overlap_candidates.jsonl",overlap_rows)
    audit=select_audit(train_rows,args.audit_cases)
    dump("audit_selection.jsonl",[
        {"task_id":x["task_id"],"parent_task_id":x["parent_task_id"],
         "target_sha256":x["target_sha256"],
         "source_hash":x["reference_sha256"],"family":x["family"],
         "local_gpu_audit_status":"not_executed",
         "requires_exact_source_review":True}
        for x in audit])
    tok_lengths=[x["total_tokens"] for x in admitted]
    def quantile(p):
        arr=sorted(tok_lengths)
        return arr[min(len(arr)-1,int((len(arr)-1)*p))]
    manifest={
        "schema_version":VERSION,"owner":"Training",
        "dataset_owner":"Dataset",
        "upstream_dataset":UPSTREAM,
        "source_revision":args.source_revision,
        "upstream_input_sha256":{"train":train_hash,"test":test_hash},
        "upstream_partition_policy":"use_training_only; test_preserved_not_for_training",
        "upstream_test_raw_rows":test_count["raw"],
        "upstream_test_unique_parseable_groups":len(test_ids),
        "counts":dict(state),
        "accepted_train_pairs":len(train_rows),
        "accepted_train_parent_groups":len(rl_tasks),
        "reserved_dev_groups":len(dev_parents),
        "reserved_final_groups":len(final_parents),
        "operation_families":dict(family_counts),
        "near_duplicate_group_count":len(set(near_groups.values())),
        "near_duplicate_anctry_split_protected":True,
        "exclusion_reasons":dict(reasons),
        "known_overlap_candidate_count":len(overlap_rows),
        "overlap_audits_present":overlap_counts,
        "overlap_audits_missing":sorted(set((
            "coldstart","drkernel_rl","existing_eval","validation"))
            -set(overlaps)),
        "novelty_not_proven":True,
        "upstream_latency_not_independent_local_correctness":True,
        "all_sft_targets_local_gpu_verified":False,
        "tokenizer_revision":str(tokroot),
        "max_total_tokens":args.max_tokens,
        "token_lengths":{"count":len(tok_lengths),
                         "minimum":min(tok_lengths),"median":quantile(.5),
                         "p90":quantile(.9),"p99":quantile(.99),
                         "maximum":max(tok_lengths)},
        "stratified_audit_candidates":len(audit),
        "stratified_audit_frozen_before_execution":True,
        "gpu_execution_count":0,
        "reviewer_rl_reward_policy":"existing_v46_five_axis_unmixed",
        "execution_reward_policy":"not_selected",
        "files":output_names,
        "evidence_file_sha256":file_hash(evidence),
    }
    with (args.output/"manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps({"release":str(args.output),"accepted_train_pairs":len(train_rows),
                      "train_task_groups":len(rl_tasks),"audit_queue":len(audit),
                      "manifest":str(args.output/"manifest.json"),
                      "local_gpu_verified_targets":0},indent=2))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="action",required=True)
    inventory=commands.add_parser("inspect")
    inventory.add_argument("--dataset-root",type=Path,default=Path.home()/"pynova-corpus-v1")
    b=commands.add_parser("build")
    b.add_argument("--train-input",type=Path,required=True)
    b.add_argument("--test-input",type=Path,required=True)
    b.add_argument("--train-sha256",required=True)
    b.add_argument("--test-sha256",required=True)
    b.add_argument("--source-revision",required=True)
    b.add_argument("--expected-train-rows",type=int,default=544028)
    b.add_argument("--expected-test-rows",type=int,default=57024)
    b.add_argument("--output",required=True,type=Path)
    b.add_argument("--max-tokens",type=int,default=8192)
    b.add_argument("--max-solutions-per-parent",type=int,default=10)
    b.add_argument("--audit-cases",type=int,default=200)
    b.add_argument("--overlap",action="append",default=[])
    args=p.parse_args(argv)
    if args.action=="inspect":inspect(args)
    else:build(args)


if __name__=="__main__":
    main()
