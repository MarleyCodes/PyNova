"""The bounded RL rollout can vary sampling while keeping exact provenance."""
import pytest

from training.rl_pilot import rollout_prompt, rollout


PARENT = """import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, y, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(x + idx, mask=idx < BLOCK, other=0.)
    tl.store(y + idx, z, mask=idx < BLOCK)

def candidate(x):
    y = torch.empty_like(x)
    kernel[(1,)](x, y, 128, num_warps=4)
    return y
"""


def test_warp_prompt_preserves_complete_source_and_train_only():
    prompt = rollout_prompt(PARENT, "warp_launch_only_v1")
    assert prompt.endswith(PARENT)
    assert "num_warps=1 or num_warps=2" in prompt
    assert "EXACTLY ONE change" in prompt
    assert "training workloads only" in prompt
    assert "reduction-validation-v2" not in prompt
    assert "held-out" not in prompt
    assert "with tl.atomic_add" not in prompt


def test_legacy_prompt_remains_unchanged():
    prompt = rollout_prompt(PARENT, "open_v1")
    assert prompt.startswith("Optimize this float32 CUDA row-sum kernel.")
    assert prompt.endswith(PARENT)
    assert "reduction-train-v2" in prompt


def test_warp_prompt_rejects_ambiguous_or_absent_warp_option():
    with pytest.raises(ValueError, match="exactly one"):
        rollout_prompt(PARENT.replace("num_warps=4", "num_warps=8"),
                       "warp_launch_only_v1")
    with pytest.raises(ValueError, match="exactly one"):
        rollout_prompt(PARENT + PARENT, "warp_launch_only_v1")
    with pytest.raises(ValueError, match="Unknown"):
        rollout_prompt(PARENT, "no_such_mode")


@pytest.mark.parametrize("bad_seed", [-1, 2**32, 1.25, True])
def test_sampling_seed_validation_before_any_io(tmp_path, bad_seed):
    with pytest.raises(ValueError, match="Sampling seed"):
        rollout(tmp_path / "batch", tmp_path / "no_parent",
                samples=1, seed=bad_seed)
    assert not (tmp_path / "batch").exists()
