"""CPU-only contract tests for full-corporal Dataset-owned direct Triton SFT.

No actual model download, no GPU operations and no candidate source import.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training import drkernel_bulk_contract as corpus
from training import drkernel_bulk_tokens as tokens
from training import drkernel_bulk_train as trainer
from training import drkernel_bulk_memory as memory
from training.v47_generation_ab import MODEL, REVISION


TARGET = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def compute(x, y, N: tl.constexpr):
    i = tl.arange(0, 128)
    v = tl.load(x+i, i<N, other=0)
    tl.store(y+i, v, i<N)

class ModelNew(nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        compute[(triton.cdiv(x.numel(), 128),)](x, out, x.numel())
        return out
"""


def emit(path, rows):
    raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def dataset(tmp_path, n=2, corrupt=False, overlap=False):
    root = tmp_path / "dataset"
    root.mkdir()
    train = []
    for i in range(n):
        train.append({
            "pair_id": f"train-{i}", "task_id": f"native-{i}",
            "task_ancestry_id": f"parent:{i}",
            "ancestry_groups": [f"parent:{i}", f"source:{i}"],
            "source_dataset": ("hkust-nlp/drkernel-coldstart-8k" if i % 2 == 0
                               else "makora-ai/triton-gpu-latency"),
            "source_revision": "pinned-upstream-commit",
            "label_quality": ("upstream_reported" if i % 2 == 0
                              else "locally_gpu_verified"),
            "evidence_sha256": "a"*64,
            "target_sha256": corpus.sha(TARGET.encode()),
            "messages": [
                {"role": "user", "content": "Implement a complete Triton "
                 "ModelNew module using the given reference"},
                {"role": "assistant", "content": TARGET},
            ],
        })
    held = {
        "task_id": "dev0", "task_ancestry_id":
            ("parent:0" if overlap else "parent:dev"),
        "ancestry_groups": ["parent:0"] if overlap else ["parent:dev"],
        "source_dataset": "hkust-nlp/drkernel-coldstart-8k",
        "source_revision": "pinned-upstream-commit",
        "evaluation_overlap_checked": True,
        "prompt": "Implement a complete Triton ModelNew forward "
                  "matching this unoptimized reference implementation.",
    }
    final = {
        **held, "task_id": "final0",
        "task_ancestry_id": "parent:final",
        "ancestry_groups": ["parent:final"],
    }
    splits = {}
    for name, rows in (("train", train), ("dev", [held]), ("final", [final])):
        path = root / (name + ".jsonl")
        file_hash = emit(path, rows)
        splits[name] = {"file": path.name, "sha256": file_hash, "count": len(rows)}
    if corrupt:
        splits["train"]["sha256"] = "0"*64
    m = {
        "schema_version": corpus.SCHEMA,
        "owner": "Dataset",
        "checkpoint": {"model": MODEL, "revision": REVISION},
        "objective": "complete_direct_solution",
        "interface": corpus.INTERFACE,
        "split_policy": "task_ancestry_disjoint",
        "splits": splits,
    }
    (root / "manifest.json").write_text(json.dumps(m))
    return root


class FakeQwenTokenizer:
    chat_template = "pinned simulated Qwen template"
    def __len__(self):
        return 320
    eos_token_id = 1
    pad_token_id = 0
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True
        user = [42, 43, 44, 45]
        if len(messages) == 1:
            return user
        # Full assistant label includes simulated end-of-assistant turn
        return user + [i % 230 + 15 for i in
                       messages[-1]["content"].encode()] + [1]


FAKE_META = {
    "model_path_revision": REVISION,
    "model_type": "qwen3", "tokenizer_class": "FakeQwenTokenizer",
    "tokenizer_vocab_size": 320,
    "chat_template_sha256": corpus.sha(
        FakeQwenTokenizer.chat_template.encode()),
    "eos_token_id": 1, "pad_token_id": 0,
    "template_kwargs": {},
    "assistant_mask_strategy": "exact_chat_prefix_minus_100",
}


def test_manifest_audit_keeps_reported_and_locally_verified_separate(tmp_path):
    root = dataset(tmp_path)
    report = corpus.audit(root)
    assert report["split_rows"] == {"train": 2, "dev": 1, "final": 1}
    assert report["train_unique_pairs"] == 2
    assert report["split_unique_task_ancestors"]["train"] == 2
    assert report["train_label_quality"] == {
        "upstream_reported": 1, "locally_gpu_verified": 1}
    assert report["train_unique_target_sources"] == 1


def test_ancestry_leakage_hard_failure(tmp_path):
    with pytest.raises(ValueError, match="ancestry leakage"):
        corpus.audit(dataset(tmp_path, overlap=True))


def test_tampered_sha_hard_failure(tmp_path):
    with pytest.raises(ValueError, match="checksum mismatch"):
        corpus.audit(dataset(tmp_path, corrupt=True))


def test_target_requires_unique_full_modelnew():
    with pytest.raises(ValueError, match="one ModelNew"):
        corpus.validate_target(TARGET.replace("ModelNew", "OldModel"))


def test_no_kernbench_or_makora_as_unseen_final():
    with pytest.raises(ValueError, match="not unseen"):
        corpus.check_record({
            "task_id": "eval", "task_ancestry_id": "parent:eval",
            "ancestry_groups": ["parent:eval"],
            "source_dataset": "makora-ai/triton-gpu-latency",
            "source_revision": "pin",
            "evaluation_overlap_checked": True,
            "prompt": "Calculate a Triton ModelNew implementation of this model",
        }, "final")


def test_full_assistant_mask_only(monkeypatch, tmp_path):
    root = dataset(tmp_path)
    tok = FakeQwenTokenizer()
    row = next(corpus.rows(root / "train.jsonl"))
    ids, prefix, supervised = tokens.tokenize(tok, row)
    assert prefix == 4
    assert supervised == len(ids)-4
    assert supervised > 16
    assert ids[-1] == 1


def test_full_corpus_profile_reports_source_token_totals_and_no_truncation(
        monkeypatch, tmp_path):
    root = dataset(tmp_path)
    monkeypatch.setattr(tokens, "pinned_tokenizer",
                        lambda: (FakeQwenTokenizer(), FAKE_META))
    report_path = tmp_path / "profile"
    tokens.profile(SimpleNamespace(dataset=root, output=report_path))
    report = json.loads((report_path / "profile.json").read_text())
    assert report["training_pairs"] == 2
    assert report["training_unique_ancestry_tasks"] == 2
    assert report["solutions_truncated"] == 0
    assert report["total_assistant_loss_tokens"] > 0
    assert len(list(corpus.rows(report_path / "lengths.jsonl"))) == 2


def test_pack_refuses_tiny_samples_even_with_matching_profile(
        monkeypatch, tmp_path):
    root = dataset(tmp_path)
    monkeypatch.setattr(tokens, "pinned_tokenizer",
                        lambda: (FakeQwenTokenizer(), FAKE_META))
    profile_path = tmp_path / "profile"
    tokens.profile(SimpleNamespace(dataset=root, output=profile_path))
    with pytest.raises(ValueError, match="tiny"):
        tokens.pack(SimpleNamespace(
            dataset=root, profile=profile_path,
            output=tmp_path / "pack", max_seq_tokens=8192,
            min_pairs=1000, min_ancestors=500))


def test_pack_refuses_overlength_without_dropping(monkeypatch, tmp_path):
    root = dataset(tmp_path)
    monkeypatch.setattr(tokens, "pinned_tokenizer",
                        lambda: (FakeQwenTokenizer(), FAKE_META))
    profile_path = tmp_path / "profile"
    tokens.profile(SimpleNamespace(dataset=root, output=profile_path))
    with pytest.raises(ValueError, match="NO silent trimming"):
        tokens.pack(SimpleNamespace(
            dataset=root, profile=profile_path,
            output=tmp_path / "pack", max_seq_tokens=100,
            min_pairs=2, min_ancestors=2))


def test_pack_roundtrip_without_truncation(monkeypatch, tmp_path):
    root = dataset(tmp_path)
    monkeypatch.setattr(tokens, "pinned_tokenizer",
                        lambda: (FakeQwenTokenizer(), FAKE_META))
    profile_path = tmp_path / "profile"
    tokens.profile(SimpleNamespace(dataset=root, output=profile_path))
    output = tmp_path / "pack"
    tokens.pack(SimpleNamespace(
        dataset=root, profile=profile_path, output=output,
        max_seq_tokens=8192, min_pairs=2, min_ancestors=2))
    rows = list(corpus.rows(output / "tokenized-train.jsonl"))
    assert len(rows) == 2
    assert all(len(row["input_ids"]) >= row["prefix_length"]
               + row["assistant_loss_tokens"] for row in rows)
    assert all(row["assistant_loss_tokens"] > 16 for row in rows)


def test_bulk_training_cannot_start_with_tiny_dataset(monkeypatch, tmp_path):
    root = dataset(tmp_path)
    monkeypatch.setattr(tokens, "pinned_tokenizer",
                        lambda: (FakeQwenTokenizer(), FAKE_META))
    profile_path = tmp_path / "profile"
    tokens.profile(SimpleNamespace(dataset=root, output=profile_path))
    packed = tmp_path / "pack"
    tokens.pack(SimpleNamespace(
        dataset=root, profile=profile_path, output=packed,
        max_seq_tokens=8192, min_pairs=2, min_ancestors=2))
    args = SimpleNamespace(
        dataset=root, pack=packed, memory=tmp_path / "memory",
        min_pairs=1000, min_ancestors=500,
        epochs=1, accum=4, lr=6e-5, max_hours=24,
        execute_training=False, acknowledge_upstream_reported=False)
    (args.memory).mkdir()
    (args.memory / "memory_profile.json").write_text("{}")
    monkeypatch.setattr(trainer, "pinned_tokenizer",
                        lambda: (FakeQwenTokenizer(), FAKE_META))
    with pytest.raises(ValueError, match="tiny training run"):
        trainer.verify_preflight(args)
