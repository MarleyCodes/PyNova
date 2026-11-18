"""Export all 200 frozen Makora source pairs as inert JSONL for GitHub batch review.

This module NEVER imports, evaluates, compiles or executes source Python and
never authorizes GPU runs. Include original source only on an intentionally
published branch: source comes from Apache-2.0-labelled public dataset
makora-ai/triton-gpu-latency (which in turn includes KernelBench programs).
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import operator
from pathlib import Path

from training.makora_gpu_audit import case_data, verify_stage
from training.makora_release import file_hash

VERSION = "pynova_makora_frozen200_review_bundle_v1"
MAX_PROGRAM_BYTES = 400_000
CHUNK_SIZE = 10

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv}

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def literal(node, env):
    """Evaluate a tiny, safe, finite integer-only AST subset. No Python eval."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [literal(x, env) for x in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = literal(node.left,env), literal(node.right,env)
        if type(a) is not int or type(b) is not int:
            raise ValueError("Only int arithmetic can be resolved")
        if abs(a)>100_000_000 or abs(b)>100_000_000:
            raise ValueError("Unbounded arithmetic input")
        result = OPS[type(node.op)](a,b)
        if type(result) is not int or abs(result)>100_000_000:
            raise ValueError("Unbounded arithmetic result")
        return result
    raise ValueError("No static integer resolution")


def known_assignments(nodes,env):
    for node in nodes:
        if isinstance(node, ast.Assign):
            try:
                val=literal(node.value,env)
            except (ValueError, KeyError, ArithmeticError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    env[target.id]=val
                elif isinstance(target,(ast.Tuple,ast.List)) and (
                        isinstance(val,list) and len(val)==len(target.elts)):
                    for el,v in zip(target.elts,val):
                        if isinstance(el,ast.Name):env[el.id]=v


def infer_input_bytes(reference):
    """Only estimate torch.rand/randn/zeros/ones shapes when statically known."""
    tree=ast.parse(reference)
    env={}
    known_assignments(tree.body,env)
    helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef)
             and n.name=="get_inputs"]
    if len(helpers)!=1:
        return None
    known_assignments(helpers[0].body,env)
    calls=[n for n in ast.walk(helpers[0]) if isinstance(n,ast.Call)
           and isinstance(n.func,ast.Attribute)
           and isinstance(n.func.value,ast.Name)
           and n.func.value.id=="torch"
           and n.func.attr in ("rand","randn","zeros","ones")]
    if not calls:return None
    shapes=[]
    for call in calls:
        try:
            dims=[literal(v,env) for v in call.args]
            if len(dims)==1 and isinstance(dims[0],list):dims=dims[0]
            if not dims or any(type(x) is not int or x<0 or x>100000 for x in dims):
                return None
            elements=1
            for d in dims:
                elements*=d
                if elements>2**34:return None
            shapes.append({"shape":dims, "fp32_mib_estimate":round(
                elements*4/1048576,3)})
        except (ValueError,KeyError,ArithmeticError):
            return None
    return {"tensor_shapes":shapes,
            "total_fp32_mib_estimate":round(
                sum(x["fp32_mib_estimate"] for x in shapes),3),
            "estimate_scope":"input tensor constructors only; not dtype/outputs/peak VRAM"}


def function_name(node):
    if isinstance(node,ast.Name):return node.id
    if isinstance(node,ast.Attribute):
        s=function_name(node.value)
        return s+"."+node.attr if s else node.attr
    return ""


def source_profile(source,original=False):
    tree=ast.parse(source)
    symbols=[]
    for n in tree.body:
        if isinstance(n,ast.ClassDef):
            symbols.append(n.name)
    calls=Counter(function_name(n.func) for n in ast.walk(tree)
                  if isinstance(n,ast.Call))
    jit_count=0
    for n in ast.walk(tree):
        if isinstance(n,ast.FunctionDef):
            if any(function_name(d) in ("triton.jit","jit")
                   or (isinstance(d,ast.Call) and function_name(d.func)
                       in ("triton.jit","jit")) for d in n.decorator_list):
                jit_count+=1
    suspicious=[x for x in calls if x in ("exec","eval","open",
                "__import__","compile","os.system","subprocess.Popen")]
    return {
        "bytes":len(source.encode()), "lines":len(source.splitlines()),
        "top_level_classes":symbols,
        "function_defs":sum(isinstance(n,ast.FunctionDef)
                             for n in ast.walk(tree)),
        "triton_jit_functions":jit_count,
        "cuda_stream_constructors":calls["torch.cuda.Stream"],
        "cuda_event_constructors":calls["torch.cuda.Event"],
        "torch_conv_calls":sum(v for k,v in calls.items()
                              if "Conv" in k or k.endswith("conv2d")),
        "torch_module_alloc_calls":sum(v for k,v in calls.items()
                              if k in ("torch.empty","torch.empty_like",
                                       "torch.zeros","torch.zeros_like",
                                       "torch.randn","torch.rand")),
        "loops":sum(isinstance(n,(ast.For,ast.While))
                     for n in ast.walk(tree)),
        "obvious_dynamic_code_calls":sorted(suspicious),
        **({"input_estimate":infer_input_bytes(source)} if original else {}),
    }


def export(stage:Path, output:Path, handoff:Path):
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Output must be a fresh directory")
    fixed=verify_stage(stage)
    if fixed.get("candidates")!=200 or fixed.get("unique_parents")!=200:
        raise ValueError("Not the frozen 200 independent parent audit stage")
    frozen=handoff/"audit_handoff_manifest.json"
    frozen_record=json.loads(frozen.read_bytes())
    if (frozen_record.get("schema_version")!="pynova_makora_quality_audit_handoff_v1"
            or frozen_record.get("audit_inputs_sha256")
               !=fixed.get("source_audit_inputs_sha256")
            or file_hash(handoff/"audit_inputs.jsonl")
               !=fixed.get("source_audit_inputs_sha256")
            or file_hash(frozen)!=fixed.get("handoff_manifest_sha256")):
        raise ValueError("Stage does not match original frozen handoff")
    rows=[]
    totals=Counter()
    parents=set()
    for i in range(200):
        folder,meta=case_data(stage,i)
        reference=(folder/"reference.py").read_text(encoding="utf8")
        candidate=(folder/"candidate.py").read_text(encoding="utf8")
        if (len(reference.encode())>MAX_PROGRAM_BYTES
                or len(candidate.encode())>MAX_PROGRAM_BYTES):
            raise ValueError("Oversized source during review export")
        if (sha(reference.encode())!=meta["reference_sha256"]
                or sha(candidate.encode())!=meta["target_sha256"]):
            raise ValueError("Source bytes differ from frozen SHA")
        parents.add(meta["parent_task_id"])
        totals[meta["family"]]+=1
        profile={
            "reference":source_profile(reference,True),
            "candidate":source_profile(candidate,False),
        }
        rows.append({
            "audit_index":i,
            "task_id":meta["task_id"],
            "parent_task_id":meta["parent_task_id"],
            "family":meta["family"],
            "reference_sha256":meta["reference_sha256"],
            "target_sha256":meta["target_sha256"],
            "reference_risks":meta["reference_risks"],
            "candidate_risks":meta["candidate_risks"],
            "static_profile":profile,
            "source_execution_authorized":False,
            "source_review_status":"pending",
            "reference_source":reference,
            "candidate_source":candidate,
        })
    if len(parents)!=200 or len(rows)!=200:
        raise ValueError("200-case cohort collapsed or changed")
    output.mkdir()
    chunks=output/"chunks"
    chunks.mkdir()
    names=[]
    for k in range(0,len(rows),CHUNK_SIZE):
        name=f"chunk-{k//CHUNK_SIZE:02d}.jsonl"
        p=chunks/name
        with p.open("x",encoding="utf8") as f:
            for row in rows[k:k+CHUNK_SIZE]:
                f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,
                                   allow_nan=False)+"\n")
        names.append({"path":"chunks/"+name,"sha256":file_hash(p),
                      "first_index":k,"last_index":min(k+CHUNK_SIZE-1,199),
                      "rows":len(rows[k:k+CHUNK_SIZE])})
    index={
        "schema_version":VERSION,
        "cohort":"Makora frozen 200 source pairs; no generated code executed",
        "dataset":"makora-ai/triton-gpu-latency",
        "dataset_license_listing":"Apache-2.0 (refer to upstream for provenance)",
        "source_handoff_sha256":fixed["source_audit_inputs_sha256"],
        "source_stage_manifest_sha256":file_hash(stage/"stage_manifest.json"),
        "source_handoff_manifest_sha256":file_hash(frozen),
        "cases":len(rows),"distinct_parents":len(parents),
        "family_counts":dict(sorted(totals.items())),
        "execution_authorized":False,
        "executed":False,
        "chunks":names,
        "case_index":[{
            "index":r["audit_index"],
            "family":r["family"],
            "task_id":r["task_id"],
            "reference_sha256":r["reference_sha256"],
            "target_sha256":r["target_sha256"],
            "reference_risks":r["reference_risks"],
            "candidate_risks":r["candidate_risks"],
            "static_profile":r["static_profile"],
            "chunk":"chunks/chunk-"+f"{r['audit_index']//CHUNK_SIZE:02d}.jsonl",
        } for r in rows],
    }
    (output/"index.json").write_text(json.dumps(index,indent=2,sort_keys=True,
                                                allow_nan=False)+"\n",encoding="utf8")
    (output/"README.md").write_text(
        "# PY//NOVA — Makora frozen 200 batch review\n\n"
        "This is an **inert review-only source archive**. Never import or run"
        " these code strings from the repository or treat static screening as"
        " safety approval, GPU verification, or correctness.\n\n"
        "The 200 source pairs and exact SHA-256 identities come from"
        " \`makora-ai/triton-gpu-latency\` (listed Apache-2.0) and PyNova's"
        " frozen training-only audit handoff. They are redistributed for"
        " review and audit. Upstream may include underlying KernelBench"
        " programs; preserve upstream notices and attribution.\n\n"
        "Start with \`index.json\` for a cohort-wide static profile and"
        " \`chunks/chunk-00.jsonl\` through \`chunks/chunk-19.jsonl\` for"
        " exact source text. Input memory estimates omit outputs, temporary"
        " tensors, CUDA workspace, dynamic dtypes and GPU peak usage.\n\n"
        "No source is approved for execution; only the separate reviewed"
        " SHA-bound Docker evaluator may ever run candidates.\n",encoding="utf8")
    print(json.dumps({
        "status":"FROZEN_200_REVIEW_BUNDLE_READY_NO_EXECUTION",
        "output":str(output),"cases":len(rows),
        "unique_parents":len(parents),
        "chunks":len(names),
        "index_sha256":file_hash(output/"index.json"),
        "families":dict(sorted(totals.items())),
        "candidate_executed":False,
    },indent=2))
    return index


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--handoff",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    export(a.stage.expanduser(),a.output.expanduser(),a.handoff.expanduser())


if __name__=="__main__":
    main()
