"""No GPU, no candidate import: Makora upstream-partition/source-release tests."""
import ast
import json
from pathlib import Path

import pytest

from training import makora_release as mk

RAW = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, scale=1):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale

def get_inputs():
    return [torch.randn((2, 3))]

def get_init_inputs():
    return [1]

import triton
import triton.language as tl

@triton.jit
def _mul_kernel(X, Y, S: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(X + i, mask=i < N, other=0)
    tl.store(Y + i, a*S, mask=i < N)

class ModelNew(nn.Module):
    def __init__(self, scale=1):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        result = torch.empty_like(x)
        _mul_kernel[(triton.cdiv(x.numel(), 128),)](
            x, result, self.scale, x.numel(), 128)
        return result
""".strip()


def test_extract_complete_pytorch_and_modelnew_without_leakage():
    ref, candidate = mk.source_parts(RAW)
    assert "class Model(" in ref
    assert "def get_init_inputs" in ref
    assert "class ModelNew(" not in ref
    assert "def _mul_kernel" not in ref
    assert "class ModelNew(" in candidate
    assert "def _mul_kernel" in candidate
    assert "import triton.language as tl" in candidate
    assert len(list(ast.walk(ast.parse(ref)))) > 0
    assert len(list(ast.walk(ast.parse(candidate)))) > 0


def test_malformed_modelnew_or_missing_launch_never_sft_positive():
    with pytest.raises(ValueError, match="missing_active_triton_jit_launch"):
        mk.source_parts(RAW.replace(
            "_mul_kernel[(triton.cdiv(x.numel(), 128),)](",
            "_mul_kernel(",
        ))
    with pytest.raises(ValueError, match="missing_unique"):
        mk.source_parts(RAW.replace("class ModelNew", "class OtherModel"))


def test_no_import_boundary_splitting():
    s = RAW.replace("import triton\n", "import triton\nimport torch\n")
    ref, candidate=mk.source_parts(s)
    assert "class ModelNew" not in ref
    assert "import torch" in candidate


def test_ast_parent_dedup_and_family_classifier():
    ref, _=mk.source_parts(RAW)
    assert mk.reference_identity(ref) == mk.reference_identity(ref.replace(
        "return x * self.scale", "return x*self.scale"))
    assert mk.family(ref) in ("other","elementwise")


def test_freeze_stratified_audit_no_candidate_execution():
    source=[]
    for i in range(300):
        source.append({
            "task_id":f"m:{i}","parent_task_id":f"m:{i}",
            "target_sha256":f"{i:064x}",
            "family":("matmul" if i % 2 else "reduction"),
        })
    selection=mk.select_audit(source, cap=200)
    assert len(selection)==200
    assert len({x["parent_task_id"] for x in selection})==200
    assert mk.select_audit(source, cap=200)==selection


def test_local_import_inspection_does_not_modify_artifacts(tmp_path):
    root=tmp_path/"pynova-corpus-v1"
    p=root/"processed/train"
    p.mkdir(parents=True)
    (p/"sft_direct.jsonl").write_text(
        json.dumps({"schema_version":"pynova_corpus_linked_v1",
                    "prompt":"example","target":"example"})+"\n")
    (root/"manifest.json").write_text(
        json.dumps({"schema_version":"pynova_corpus_linked_v1","status":"in_progress"}))
    class A:
        dataset_root=root
    before=(p/"sft_direct.jsonl").read_bytes()
    r=mk.inspect(A())
    assert r["no_download_or_ingestion"] is True
    assert r["manifest_status"]["status"]=="in_progress"
    assert (p/"sft_direct.jsonl").read_bytes()==before
    assert "sft_direct.jsonl" in str(r["artifacts"])



def test_makora_sft_requires_real_source_id_and_local_audit_before_gpu(tmp_path):
    from training import makora_sft as trainer
    root=tmp_path/"release"
    root.mkdir()
    ref,src=mk.source_parts(RAW)
    task={
        "task_id":"m:abc","parent_task_id":"m:abc",
        "target_source":src,"target_sha256":mk.digest(src.encode()),
        "reference_python_text":ref,"reference_sha256":mk.digest(ref.encode()),
        "split":"train","evidence_status":"upstream_latency_unverified",
        "local_gpu_verified":False,
    }
    f=root/"sft_train.jsonl"
    f.write_text(json.dumps(task)+"\n")
    (root/"manifest.json").write_text(json.dumps({
        "schema_version":mk.VERSION,
        "upstream_dataset":mk.UPSTREAM,
        "accepted_train_pairs":1,
        "files":{"sft_train.jsonl":{"sha256":mk.file_hash(f)}},
    }))
    meta,rows,parents=trainer.verified_release(root)
    assert len(rows)==1 and parents["m:abc"]==1
    with pytest.raises(ValueError,match="not yet delivered"):
        trainer.read_audit(root,None,True)
    task["local_gpu_verified"]=True
    f.write_text(json.dumps(task)+"\n")
    (root/"manifest.json").write_text(json.dumps({
        "schema_version":mk.VERSION,
        "upstream_dataset":mk.UPSTREAM,
        "accepted_train_pairs":1,
        "files":{"sft_train.jsonl":{"sha256":mk.file_hash(f)}},
    }))
    with pytest.raises(ValueError,match="Invalid source identity"):
        trainer.verified_release(root)



def test_unused_jit_definition_does_not_earn_sft_label():
    code=RAW.replace(
        "_mul_kernel[(triton.cdiv(x.numel(), 128),)](\n"
        "            x, result, self.scale, x.numel(), 128)",
        "# no GPU call; only torch eager path")
    with pytest.raises(ValueError, match="missing_active_triton_jit_launch"):
        mk.source_parts(code)



def test_audit_selection_fills_200_without_pretending_200_distinct_tasks():
    items=[]
    for parent in range(50):
        for variant in range(10):
            items.append({
                "parent_task_id":f"p{parent}",
                "task_id":f"p{parent}",
                "target_sha256":f"{parent*10+variant:064x}",
                "family":"matmul" if parent%2 else "reduction",
            })
    selected=mk.select_audit(items,200)
    assert len(selected)==200
    assert len({r["parent_task_id"] for r in selected})==50
    assert len({r["target_sha256"] for r in selected})==200
    assert len({r["parent_task_id"] for r in selected[:50]})==50



def test_reject_missing_candidate_dependency_and_dynamic_code():
    with pytest.raises(ValueError,match="missing_candidate_global_dependencies"):
        mk.source_parts(RAW.replace(
            "result = torch.empty_like(x)", "result = other_library.empty_like(x)"))
    with pytest.raises(ValueError,match="candidate_uses_dynamic_code_execution"):
        mk.source_parts(RAW.replace(
            "result = torch.empty_like(x)",
            "exec('pass')\n        result = torch.empty_like(x)"))


def test_duplicate_kernel_argument_rejected_without_aborting_corpus():
    # Real Makora failure: ast.parse() accepts duplicate parameters but
    # symtable.symtable() (compiler symbol analysis) raises SyntaxError.
    malformed = RAW.replace(
        "def _mul_kernel(X, Y, S: tl.constexpr, N: tl.constexpr, B: tl.constexpr):",
        "def _mul_kernel(X, Y, D, D, S: tl.constexpr, N: tl.constexpr, B: tl.constexpr):",
    )
    assert malformed != RAW
    ast.parse(malformed)
    assert mk.reference_identity(malformed) == mk.reference_identity(RAW)

    results = []
    for source in (malformed, RAW):
        try:
            results.append(("admitted", mk.source_parts(source)))
        except ValueError as exc:
            results.append(("excluded", str(exc)))
    assert results[0] == ("excluded", "candidate_duplicate_argument_name")
    assert results[1][0] == "admitted"
    assert "class ModelNew" in results[1][1][1]


def test_test_split_reference_overlap_survives_invalid_target():
    invalid = RAW.replace(
        "def _mul_kernel(X, Y, S: tl.constexpr, N: tl.constexpr, B: tl.constexpr):",
        "def _mul_kernel(X, Y, D, D, S: tl.constexpr, N: tl.constexpr, B: tl.constexpr):",
    )
    # The target cannot be accepted for SFT; its *reference* must still
    # exclude matching train parents from a contaminated training split.
    train_ref, _ = mk.source_parts(RAW)
    test_id = mk.reference_identity(invalid)
    assert mk.reference_identity(train_ref) == test_id
    with pytest.raises(ValueError, match="candidate_duplicate_argument_name"):
        mk.source_parts(invalid)
