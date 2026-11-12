"""v0.34 training corpus curation: CPU-only, no code execution or GPU."""
import json

import pytest

from autokernel import data_curation as c


def dr(uuid, code="import torch\n\ndef f(x):\n    return x + 1"):
    return {
        "uuid": uuid, "original_python_code": code, "final_speedup": 1.2,
        "messages": [
            {"role": "user", "content": "Please optimize this code."},
            {"role": "assistant", "content": "import triton\n@triton.jit\ndef f(x):\n    return x"},
        ],
    }


def sakana(i, *, speedup=1.3, correct=True):
    return {
        "Level_ID": 1, "Task_ID": 1, "Correct": correct,
        "PyTorch_Code_Functional": "import torch\n\ndef f(x): return torch.relu(x)",
        "CUDA_Code": f"#include <cuda.h>\n__global__ void optimize_{i}(float *p) {{ p[0] = {i}; }}",
        "CUDA_Runtime": 2.,
        "PyTorch_Compile_Runtime": 2. * speedup,
        "CUDA_Speedup_Compile": speedup,
    }


def test_drkernel_accepts_proper_sft_turns_without_reward():
    result, status = c.drkernel_record(dr(9), 0)
    assert status == "accepted"
    assert result["source"] == "drkernel"
    assert result["metadata"]["performance_reward_eligible"] is False
    assert result["metadata"]["local_correctness_verified"] is False
    assert [x["role"] for x in result["messages"]] == ["user", "assistant"]


def test_invalid_drkernel_roles_fail_closed():
    broken = dr(2)
    broken["messages"][1]["role"] = "system"
    assert c.drkernel_record(broken, 0)[1] == "bad_message"


def test_sakana_only_source_correct_and_relevantly_faster():
    assert c.sakana_record(sakana(1), 0)[1] == "accepted"
    assert c.sakana_record(sakana(2, correct=False), 0)[1] == "source_correctness_false"
    assert c.sakana_record(sakana(3, speedup=0.7), 0)[1] == "not_fast_enough"
    inconsistent = sakana(4)
    inconsistent["CUDA_Speedup_Compile"] = 50
    assert c.sakana_record(inconsistent, 0)[1] == "inconsistent_runtime_ratio"


def test_identical_task_fingerprint_ignores_python_formatting():
    assert c.task_key("x = 1\ny = x+1") == c.task_key("x=1\ny=x + 1")


def test_dedup_and_topk_per_problem():
    data = [c.sakana_record(sakana(i, speedup=1.2 + i * .01), i)[0]
            for i in range(5)]
    picked = c.select_examples(data, max_sakana_per_task=2)
    assert len(picked) == 2
    assert {row["id"] for row in picked} == {data[3]["id"], data[4]["id"]}


def test_writes_nonoverlapping_splits_and_provenance(tmp_path):
    output = tmp_path / "dataset"
    summary = c.curate_rows(
        {"drkernel": [dr(1)], "sakana_cuda": [sakana(1), sakana(2)]},
        output, revisions={"drkernel": {"revision": "a" * 40}},
        max_sakana_per_task=1)
    assert summary["retained_after_dedup_and_cap"] == 2
    assert summary["performance_reward_eligible"] is False
    assert summary["training_ready_without_additional_review"] is False
    assert summary["source_revisions"]["drkernel"]["revision"] == "a" * 40
    groups = []
    for split in ("train", "validation", "test"):
        examples = [json.loads(x) for x in (output / (split + ".jsonl")).read_text().splitlines()]
        assert len(examples) == summary["splits"][split]["examples"]
        groups.extend({row["task_group_id"] for row in examples})
    assert len(groups) == len(set(groups))
    with pytest.raises(ValueError, match="overwrite"):
        c.curate_rows({"drkernel": [dr(1)]}, output)


def test_untrusted_remote_code_is_never_executed(tmp_path):
    marker = tmp_path / "MUST_NOT_EXIST"
    malicious = f"import triton\nopen({str(marker)!r},'w').write('BAD')"
    row = dr(3)
    row["messages"][1]["content"] = malicious
    c.curate_rows({"drkernel": [row]}, tmp_path / "dataset")
    assert not marker.exists()


def test_stable_split_assignment():
    for i in range(100):
        assert c.split_for_group(str(i)) == c.split_for_group(str(i))
        assert c.split_for_group(str(i)) in {"train", "validation", "test"}
