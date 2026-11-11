"""v0.40 CPU-only recovery of original DR.Kernel Python specification texts.

The v0.34 curated JSONLs stored ONLY SHA-256 task hashes of upstream
original_python_code, not the actual source. Rehydrate those exact strings
from the original pinned Hugging Face DR.Kernel revision. Align by both
upstream uuid/index and independent task_key hash. NEVER import or execute
any downloaded Python. Recovered references remain UNTRUSTED until manually
reviewed and calibrated; this cannot create correctness RL rewards.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from autokernel.data_curation import SOURCES, task_key
from training.v39_corpus import _iterate, _audit_input, verify as verify_v39

VERSION="v40_inert_upstream_reference_recovery_v1"
SHA=re.compile(r"[0-9a-f]{64}\Z")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path,row):
    path=Path(path)
    with path.open("x",encoding="utf8") as handle:
        json.dump(row,handle,indent=2,sort_keys=True,allow_nan=False)
        handle.write("\n")


def source_manifest(corpus):
    corpus=Path(corpus)
    meta=json.loads((corpus/"manifest.json").read_text(encoding="utf8"))
    if meta.get("version")=="autokernel_curated_sft_v1":
        orig,records=_audit_input(corpus)
    elif meta.get("version")=="v39_full_corpus_group_split_v1":
        orig=verify_v39(corpus)
        records=[r for part in ("train","validation","test")
                 for r in _iterate(corpus/(part+".jsonl"))]
    else:
        raise ValueError("Unknown full-corpus manifest version")
    source=orig.get("source_revisions",{}).get("drkernel",{})
    if source.get("repo")!=SOURCES["drkernel"]["repo"]:
        raise ValueError("Missing expected pinned DR.Kernel source repository")
    sha=source.get("revision")
    if not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{40}",sha):
        raise ValueError("Missing immutable pinned Hugging Face revision")
    expected={}
    for split in ("train","validation","test"):
        for row in _iterate(corpus/(split+".jsonl")):
            if row["source"]!="drkernel":
                continue
            key=row.get("id")
            if (not isinstance(key,str) or not key.startswith("drkernel:")
                    or key in expected or not SHA.fullmatch(
                        row.get("task_group_id",""))):
                raise ValueError("Missing/duplicate DR.Kernel original identity")
            expected[key]={
                "task_group_id":row["task_group_id"],
                "current_split":split,
                "answer_sha256":row.get("answer_sha256"),
            }
    if not expected:
        raise ValueError("No retained DR.Kernel examples in full corpus")
    return source,expected,orig


def recover(corpus,output,*,dataset_rows=None):
    """Stream immutable upstream data; dataset_rows is TEST-ONLY inert iterable.

    Revision is ALWAYS pinned when fetching a live dataset. No candidate
    code execution. Expected records must be matched exactly once.
    """
    output=Path(output)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Recovery output directory must be new")
    source,expected,original_manifest=source_manifest(corpus)
    if dataset_rows is None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Use .venv-dataset Python: pip install datasets pyarrow huggingface_hub"
            ) from exc
        dataset_rows=load_dataset(
            source["repo"],split="train",revision=source["revision"],
            streaming=True)
    recovered={}
    stats=Counter()
    for index,row in enumerate(dataset_rows):
        stats["upstream_rows_examined"]+=1
        if not isinstance(row,dict):
            stats["upstream_invalid_row"]+=1
            continue
        uuid=row.get("uuid")
        key="drkernel:"+str(uuid if type(uuid) is int else index)
        if key not in expected:
            continue
        if key in recovered:
            raise ValueError("Repeated upstream identity "+key)
        source_text=row.get("original_python_code")
        if (not isinstance(source_text,str)
                or not 24<=len(source_text)<=1_000_000):
            raise ValueError("Matched upstream reference missing/oversize: "+key)
        if task_key(source_text)!=expected[key]["task_group_id"]:
            raise ValueError("Upstream reference identity hash differs: "+key)
        recovered[key]={
            "version":VERSION,
            "upstream_id":key,
            "upstream_index":index,
            "source_revision":source["revision"],
            "source_reference_sha256":hashlib.sha256(
                source_text.encode("utf8")).hexdigest(),
            "task_group_id":expected[key]["task_group_id"],
            "split":expected[key]["current_split"],
            "python_reference_text":source_text,
            "reference_status":"inert_upstream_untrusted_not_executable",
            "independently_gpu_verified":False,
            "manual_semantics_reviewed":False,
        }
        stats["recovered_exact_task_hash"]+=1
    absent=set(expected)-set(recovered)
    if absent:
        raise ValueError(
            f"Could not align {len(absent)} retained DR.Kernel records "
            f"with pinned upstream snapshot; examples={sorted(absent)[:5]}")
    output.mkdir(exist_ok=False)
    path=output/"references.jsonl"
    with path.open("x",encoding="utf8") as handle:
        for key in sorted(recovered):
            handle.write(json.dumps(
                recovered[key],ensure_ascii=False,allow_nan=False)+"\n")
    result={
        "version":VERSION,
        "source_repo":source["repo"],
        "source_revision":source["revision"],
        "source_license_claim":source.get("license"),
        "input_corpus_manifest_sha256":_sha(Path(corpus)/"manifest.json"),
        "records_expected":len(expected),
        "records_recovered":len(recovered),
        "unique_reference_task_hashes":len({
            v["task_group_id"] for v in recovered.values()}),
        "retained_splits":{
            s:sum(v["split"]==s for v in recovered.values())
            for s in ("train","validation","test")},
        "recovery_stats":dict(stats),
        "references_jsonl_sha256":_sha(path),
        "reference_trust":"UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "candidate_source_executed":False,
        "reference_source_executed":False,
        "gpu_correctness_verification_performed":False,
        "training_rewards_issued":False,
        "operator_license_attribution_review_required":True,
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "next_step":"Manually audit selected references, construct fixed independent "
                    "test cases and calibrate trusted worker before GPU execution.",
    }
    _write(output/"manifest.json",result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    result=recover(a.corpus,a.output)
    print(json.dumps(result,indent=2,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
