"""CPU-only tests for pinned v52 generation. Never imports upstream source as code."""
import argparse
import ast
import json
from pathlib import Path
import zipfile

import pytest

from training import v52_frozen_four_generate as gen
from training.v47_sft_dataset import PROMPT
from training.v47_generation_ab import variant


def make_synthetic_bundle(tmp_path, monkeypatch):
    ids = [int(uid.split(":")[1]) for uid in gen.TASKS]
    all_ids = [1317, 2285, 2440, 270, 3048, 584,
               6016, 692, 7968, 8150, 8430, 8806]
    selected, manifest, content = [], [], {}
    for ix, n in enumerate(all_ids):
        source = (
            "import torch\n"
            "class Model(torch.nn.Module):\n"
            f"    def forward(self, x): return x + {n}\n"
            "def get_inputs(): return []\n"
            "def get_init_inputs(): return []\n"
        ).encode()
        sha = gen.digest(source)
        name = f"reference-drkernel-{n}.txt"
        content["v52/" + name] = source
        selected.append({"task_id": f"drkernel:{n}", "reference_sha256": sha})
        manifest.append({
            "task_id": f"drkernel:{n}", "source_file": name,
            "split": "train", "training_eligible": False,
            "reference_sha256": sha, "source_sha256": sha,
            "quartile": ix % 4,
        })
    mb = (json.dumps({"n_tasks": 12, "tasks": manifest}) + "\n").encode()
    sb = (json.dumps({"n_tasks": 12, "tasks": selected}) + "\n").encode()
    content["v52/manifest.json"] = mb
    content["v52/selection.json"] = sb
    content["v52/contract-review-notes.md"] = b"synthetic"
    packet = tmp_path / "packet.zip"
    with zipfile.ZipFile(packet, "x") as z:
        for name, raw in sorted(content.items()):
            z.writestr(name, raw)
    packet_sha = gen.digest(packet.read_bytes())
    monkeypatch.setattr(gen, "PACKET_SHA", packet_sha)
    monkeypatch.setattr(gen, "PACKET_MANIFEST_SHA", gen.digest(mb))
    monkeypatch.setattr(gen, "SELECTION_SHA", gen.digest(sb))
    freeze = {
        "schema_version": "pynova_v52_frozen_cuda_source_fixture_contract_v1",
        "contract_frozen": True,
        "candidate_execution_authorized": False,
        "candidate_executed": False, "sft_training_eligible": False,
        "trusted_gpu_replay_events_reconciled": 64,
        "original_draft_contract_sha256": gen.DRAFT_SHA,
        "source_packet_sha256": packet_sha,
        "task_ids": list(gen.TASKS),
        "source_sha256_by_task": {
            f"drkernel:{n}": gen.digest(content[f"v52/reference-drkernel-{n}.txt"])
            for n in ids
        },
    }
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(freeze) + "\n")
    monkeypatch.setattr(gen, "FREEZE_SHA", gen.digest(freeze_path.read_bytes()))
    return freeze_path, packet, content


def test_synthetic_frozen_source_packet_generates_four_unchanged_b_prompts(
        tmp_path, monkeypatch):
    freeze, packet, content = make_synthetic_bundle(tmp_path, monkeypatch)
    sources = gen.load_source_bundle(freeze, packet)
    assert [s["task_id"] for s in sources] == list(gen.TASKS)
    for row in sources:
        n = row["task_id"].split(":")[1]
        source = content[f"v52/reference-drkernel-{n}.txt"].decode()
        assert row["prompt"] == variant(PROMPT + source, "B")
        assert row["prompt_sha256"] == gen.digest(row["prompt"].encode())
        assert "ModelNew" in row["prompt"]  # requested output type, not candidate
    assert not list(tmp_path.glob("*.py"))


def test_check_only_does_not_create_generation_directory(tmp_path, monkeypatch):
    freeze, packet, _ = make_synthetic_bundle(tmp_path, monkeypatch)
    output = tmp_path / "not_created"
    gen.run(argparse.Namespace(
        freeze=freeze, packet=packet, output=output,
        check_only=True, resume=False,
        max_new_tokens=2048, max_context=8192,
    ))
    assert not output.exists()


def test_tampered_freeze_refused(tmp_path, monkeypatch):
    freeze, packet, _ = make_synthetic_bundle(tmp_path, monkeypatch)
    doc = json.loads(freeze.read_text())
    doc["candidate_execution_authorized"] = True
    freeze.write_text(json.dumps(doc) + "\n")
    monkeypatch.setattr(gen, "FREEZE_SHA", gen.digest(freeze.read_bytes()))
    with pytest.raises(ValueError, match="Freeze semantics"):
        gen.load_source_bundle(freeze, packet)


def test_changed_source_bytes_refused(tmp_path, monkeypatch):
    freeze, packet, content = make_synthetic_bundle(tmp_path, monkeypatch)
    content["v52/reference-drkernel-6016.txt"] += b"# unexpected edit\n"
    replacement = tmp_path / "changed.zip"
    with zipfile.ZipFile(replacement, "x") as z:
        for name, raw in sorted(content.items()):
            z.writestr(name, raw)
    monkeypatch.setattr(gen, "PACKET_SHA", gen.digest(replacement.read_bytes()))
    # Even a modified, independently re-hashed ZIP must be rejected by the
    # original freeze record, not silently treated as fresh training input.
    with pytest.raises(ValueError, match="Freeze semantics"):
        gen.load_source_bundle(freeze, replacement)


def test_manifest_disallows_candidate_execution_and_sft_labels():
    sources = [
        {"task_id": task, "source_sha256": "a"*64,
         "prompt_sha256": "b"*64, "quartile": i}
        for i, task in enumerate(gen.TASKS)
    ]
    record = gen.initial_manifest(sources, 2048, 8192)
    assert not record["candidate_executed"]
    assert not record["candidate_execution_authorized"]
    assert not record["training_eligible"]
    assert not record["verified_correctness"]
    assert record["prompt_arm"] == "B"
    assert record["model_revision"] == gen.REVISION


@pytest.mark.parametrize("tokens, context", [(128, 8192), (2048, 2000), (4097, 8192)])
def test_invalid_generation_bounds_refused(tokens, context):
    with pytest.raises(ValueError, match="output/context limits"):
        gen.initial_manifest([], tokens, context)


def test_symlinked_freeze_file_refused(tmp_path, monkeypatch):
    freeze, packet, _ = make_synthetic_bundle(tmp_path, monkeypatch)
    link = tmp_path / "freeze_link.json"
    link.symlink_to(freeze)
    with pytest.raises(ValueError, match="symlinked"):
        gen.load_source_bundle(link, packet)
