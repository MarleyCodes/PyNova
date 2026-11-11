"""v0.39: explicit, evidence-tiered rewards for unexecuted kernel source.

Static analysis can only penalize suspicious source. It can NEVER assert
correctness or performance. All generated CUDA code remains inert source text.
"""
import ast
import builtins
from dataclasses import dataclass
import re

VERSION = "v39_static_proxy_no_execution_v1"
MAX_SOURCE_BYTES=1_048_576

PROBLEMATIC_CALLS = {
    "triton.tid": "nonexistent_triton_tid",
    "triton.sync_mem": "nonexistent_triton_sync",
    "tl.sync_mem": "nonexistent_tl_sync_mem",
}
UNSAFE_CALLS={
    "eval","exec","compile","__import__","subprocess.run",
    "subprocess.Popen","os.system","os.popen",
}


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        p=_dotted(node.value)
        return p+"."+node.attr if p else None
    return None


def _imports(tree):
    jit=set()
    triton_aliases={"triton"}
    tl_aliases={"tl"}
    for node in tree.body:
        if isinstance(node,ast.Import):
            for item in node.names:
                if item.name=="triton":
                    triton_aliases.add(item.asname or "triton")
                if item.name=="triton.language" and item.asname:
                    tl_aliases.add(item.asname)
        if isinstance(node,ast.ImportFrom):
            if node.module=="triton":
                jit.update((x.asname or x.name) for x in node.names
                           if x.name=="jit")
                tl_aliases.update((x.asname or x.name) for x in node.names
                                  if x.name=="language")
    return jit,triton_aliases,tl_aliases


def assess(source):
    """AST-only feedback; no Python import, eval, call, or code compilation."""
    issues=[]
    if not isinstance(source,str) or not source:
        issues.append("missing_source")
        return _result(issues,False,False,False)
    try:
        raw=source.encode("utf8")
        if len(raw)>MAX_SOURCE_BYTES:
            issues.append("oversize_source")
            return _result(issues,False,False,False)
        tree=ast.parse(source)
    except (UnicodeError,SyntaxError,ValueError):
        issues.append("invalid_python_syntax")
        return _result(issues,False,False,False)
    direct,tritons,tl_aliases=_imports(tree)
    jits=set()
    candidates=[]
    for node in tree.body:
        if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            continue
        if node.name=="candidate":
            candidates.append(node)
        for decor in node.decorator_list:
            target=decor.func if isinstance(decor,ast.Call) else decor
            name=_dotted(target)
            if (name in direct or
                    any(name==x+".jit" for x in tritons)):
                jits.add(node.name)
            if any(name==x+".autotune" for x in tritons):
                if not isinstance(decor,ast.Call):
                    issues.append("autotune_missing_required_config")
                if node.name=="candidate":
                    issues.append("autotune_applied_to_candidate_wrapper")
    if not jits:
        issues.append("no_triton_jit")
    if not candidates:
        issues.append("no_candidate_entrypoint")
    elif len(candidates)!=1:
        issues.append("multiple_candidate_entrypoints")
    else:
        candidate=candidates[0]
        if isinstance(candidate,ast.AsyncFunctionDef):
            issues.append("async_candidate")
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            name=_dotted(node.func)
            if not name:
                continue
            if name in UNSAFE_CALLS:
                issues.append("high_risk_host_call")
            if any(name==f"{alias}.tid" for alias in tritons):
                issues.append("nonexistent_triton_tid")
            if any(name==f"{alias}.sync_mem" for alias in tl_aliases):
                issues.append("nonexistent_tl_sync_mem")
            if any(name==f"{alias}.broadcast" for alias in tl_aliases):
                if any(k.arg=="shape" for k in node.keywords):
                    issues.append("invalid_tl_broadcast_shape_keyword")
        if isinstance(node,ast.FunctionDef) and node.name in jits:
            # Triton tensors are SSA-like: x[:, i] = ... is not a
            # valid way to populate lanes from another tensor.
            if any(isinstance(target,ast.Subscript) for target in
                   (n for child in ast.walk(node)
                    if isinstance(child,(ast.Assign,ast.AnnAssign))
                    for n in (child.targets if isinstance(child,ast.Assign)
                              else [child.target]))):
                issues.append("tensor_subscript_assignment_in_jit")
            if any(isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Subscript)
                   for n in ast.walk(node)):
                issues.append("tensor_subscript_augassign_in_jit")
    # Static JIT declaration is NOT evidence of a launched kernel.
    return _result(issues,True,bool(jits),bool(candidates))


def _result(issues,python_ok,jit_detected,candidate_detected):
    distinct=sorted(set(issues))
    if not python_ok:
        score=-1.
    elif "no_candidate_entrypoint" in distinct:
        score=-.75
    elif "no_triton_jit" in distinct:
        score=-.60
    else:
        severe=[x for x in distinct if x not in (
            "no_candidate_entrypoint","no_triton_jit")]
        score=-min(.50,.12*len(severe))
    return {
        "policy":VERSION,
        "static_proxy_reward":round(score,6),
        "structurally_clean":not distinct,
        "python_syntax":python_ok,
        "triton_jit_declared":jit_detected,
        "candidate_declared":candidate_detected,
        "warnings_or_failures":distinct,
        "gpu_correctness":None,
        "gpu_correctness_evidence":"NOT_MEASURED",
        "gpu_performance":None,
        "performance_evidence":"NOT_MEASURED",
        "reviewed_generated_source":False,
        "executed_generated_source":False,
        "training_reward_is_verified_correctness":False,
        "warning":"A zero structural penalty does NOT imply executable or correct kernel.",
    }


def evidence_ladder(*, static_result, gpu_receipt=None):
    """Label evidence stages. Never promote unverified receipts to RL rewards.

    Caller must separately validate source and suite identity through
    autokernel.general_container_runner; independently supplied receipt
    dictionaries are NOT trusted proof of correctness.
    """
    if static_result.get("policy")!=VERSION:
        raise ValueError("Unknown structural reward policy")
    if gpu_receipt is not None:
        return {
            "stage":"unverified_gpu_receipt_requires_host_validation",
            "structural":static_result,
            "gpu_correctness":None,
            "gpu_performance":None,
            "can_use_for_verified_gpu_rl":False,
        }
    return {
        "stage":"static_structure_only",
        "structural":static_result,
        "gpu_correctness":None,
        "gpu_performance":None,
        "can_use_for_verified_gpu_rl":False,
    }
