"""v0.23: pinned, selectable QLoRA checkpoint setup; no model downloads in tests."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from training.model_preflight import pin
from training.rl_pilot import resolve_checkpoint


def fake_snapshot(tmp_path, commit="a" * 40):
    path = tmp_path / "snapshots" / commit
    path.mkdir(parents=True)
    return path


def write_config(tmp_path, snapshot, model="Qwen/Qwen2.5-Coder-14B-Instruct",
                 revision=None):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "model": model,
        "revision": revision or snapshot.name,
        "snapshot": str(snapshot),
    }))
    return path


def test_resolve_checkpoint_keeps_exact_local_snapshot(tmp_path):
    snapshot = fake_snapshot(tmp_path)
    config = write_config(tmp_path, snapshot)
    assert resolve_checkpoint(config) == {
        "model": "Qwen/Qwen2.5-Coder-14B-Instruct",
        "revision": "a" * 40,
        "snapshot": str(snapshot),
    }


@pytest.mark.parametrize("bad_revision", ["main", "b" * 40, "abcd"])
def test_reject_unpinned_or_mismatched_revision(tmp_path, bad_revision):
    snapshot = fake_snapshot(tmp_path)
    config = write_config(tmp_path, snapshot, revision=bad_revision)
    with pytest.raises(ValueError):
        resolve_checkpoint(config)


def test_missing_snapshot_rejected_without_download(tmp_path):
    missing = tmp_path / "snapshots" / ("a" * 40)
    config = write_config(tmp_path, missing)
    with pytest.raises(ValueError, match="not present locally"):
        resolve_checkpoint(config)


def test_symlinked_config_rejected(tmp_path):
    snapshot = fake_snapshot(tmp_path)
    config = write_config(tmp_path, snapshot)
    link = tmp_path / "linked.json"
    link.symlink_to(config)
    with pytest.raises(ValueError, match="symlink"):
        resolve_checkpoint(link)


def test_pin_uses_resolved_commit_and_writes_new_config(tmp_path):
    snapshot = fake_snapshot(tmp_path)
    output = tmp_path / "checkpoints" / "fourteen.json"
    fake_hub = SimpleNamespace(
        HfApi=lambda: SimpleNamespace(
            model_info=lambda repo_id, revision: SimpleNamespace(sha="a" * 40)),
        snapshot_download=lambda repo_id, revision: str(snapshot),
    )
    with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
        record = pin(model_id="Qwen/Qwen2.5-Coder-14B-Instruct",
                     output=output, revision=None)
        assert record == resolve_checkpoint(output)
        with pytest.raises(ValueError, match="already exists"):
            pin(model_id="Qwen/Qwen2.5-Coder-14B-Instruct",
                output=output, revision=None)


def test_cli_passes_checkpoint_to_rollout_without_loading_model(tmp_path):
    from training import multitask_rl_static as module
    output = tmp_path / "rollout"
    config = tmp_path / "checkpoint.json"
    with patch.object(module, "rollout") as invoke:
        module.main([
            "rollout", "--task", "reduction_min_009", "--limit", "1",
            "--per-task", "2", "--output", str(output),
            "--checkpoint", str(config),
        ])
    assert invoke.call_args.kwargs["checkpoint_path"] == config


def test_cli_passes_checkpoint_to_update_without_loading_model(tmp_path):
    from training import multitask_rl_static as module
    output = tmp_path / "rollout"
    config = tmp_path / "checkpoint.json"
    with patch.object(module, "update") as invoke:
        module.main(["update", "--output", str(output),
                     "--checkpoint", str(config)])
    assert invoke.call_args.kwargs["checkpoint_path"] == config


def test_preflight_does_not_reset_uninitialized_cuda_allocator(tmp_path):
    """Fresh-process preflight must reach load_model without CUDA reset."""
    import torch
    from training.model_preflight import check

    class StopBeforeModelLoad(Exception):
        pass

    with (patch("training.model_preflight.resolve_checkpoint",
                return_value={"model": "Qwen/test"}) as resolved,
          patch("training.model_preflight.load_model",
                side_effect=StopBeforeModelLoad) as loader,
          patch.object(torch.cuda, "is_available", return_value=True),
          patch.object(torch, "manual_seed"),
          patch.object(torch.cuda, "reset_peak_memory_stats",
                       side_effect=AssertionError("Do not reset before CUDA init"))
          as reset):
        with pytest.raises(StopBeforeModelLoad):
            check(checkpoint_path=tmp_path / "config.json", tokens=1536,
                  output=tmp_path / "report.json")
    resolved.assert_called_once()
    loader.assert_called_once()
    reset.assert_not_called()


def _make_replay_sample(tmp_path, source, task_id="elementwise_sin_023"):
    from training.multitask_rl_static import POLICY, sha256
    root = tmp_path / "rollout"
    folder = root / "snapshots"
    folder.mkdir(parents=True)
    filename = f"snapshots/{task_id}-01.py"
    path = root / filename
    path.write_bytes(source.encode("utf-8"))
    sample = {
        "task_id": task_id, "sample_index": 1, "source_file": filename,
        "source_sha256": sha256(path), "tokens": [10, 11, 12, 13],
    }
    data = {
        "policy": POLICY, "task_ids": [task_id],
        "prompts": {task_id: {"prompt_ids": [10, 11]}},
        "samples": [sample],
    }
    return root, data


def test_replay_preserves_original_crlf_bytes(tmp_path):
    from training.multitask_rl_static import _verify_token_trajectories

    # Universal newline conversion was the source of a false integrity
    # failure; the recorded raw source bytes must be compared exactly.
    original = "import torch\r\nimport triton\n"
    output, data = _make_replay_sample(tmp_path, original)
    assert (output / data["samples"][0]["source_file"]).read_text() != original

    tokenizer = SimpleNamespace(
        decode=lambda tokens, skip_special_tokens:
            "import torch\r\nimport triton"
    )
    assert _verify_token_trajectories(output, data, tokenizer) == 1


def test_replay_detects_real_mismatch_and_names_sample(tmp_path):
    from training.multitask_rl_static import _verify_token_trajectories

    output, data = _make_replay_sample(tmp_path, "import torch\nwrong\n")
    tokenizer = SimpleNamespace(
        decode=lambda tokens, skip_special_tokens: "import torch\nright"
    )
    with pytest.raises(ValueError, match="elementwise_sin_023 sample 1"):
        _verify_token_trajectories(output, data, tokenizer)
