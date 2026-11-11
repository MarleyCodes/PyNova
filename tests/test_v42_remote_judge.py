"""CPU-only tests for the remote opinion judge; no API call and no source execution."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from training.v42_remote_judge import (
    MODEL, judge, load_reference, parse_judgment,
)

GOOD = {
    "correctness_verdict": "likely_correct",
    "correctness_score": 9,
    "optimization_score": 7,
    "confidence": "medium",
    "issues": [],
    "explanation": "Output semantics appear preserved; no execution performed.",
}


class FakeClient:
    def __init__(self, *, result=None, status="completed"):
        self.calls = []
        self.result = result or GOOD
        self.status = status
        self.responses = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return NS(
            status=self.status,
            model=MODEL,
            output_text=json.dumps(self.result),
            usage=NS(input_tokens=321, output_tokens=123),
        )


def test_one_json_scoring_request_has_reference_and_candidate():
    client = FakeClient()
    result = judge(
        "def ref(x): return x * 2",
        "def candidate(x): return x + x",
        task_id="drkernel:0", split="train", client=client)
    assert result["judge"] == GOOD
    assert result["model_requested"] == MODEL
    assert result["verified_correctness"] is None
    assert result["measured_speedup"] is None
    assert result["local_source_executed"] is False
    assert result["remote_source_executed"] is False
    assert result["rl_reward_calibrated"] is False
    assert len(client.calls) == 1
    request = client.calls[0]
    assert request["model"] == "gpt-5.6-sol"
    assert request["reasoning"]["effort"] == "high"
    assert request["store"] is False
    assert request["text"]["format"]["strict"] is True
    assert request["max_output_tokens"] == 4000
    payload = json.loads(request["input"])
    assert payload["candidate_code_untrusted"].endswith("x + x")
    assert payload["reference_code_untrusted"].endswith("x * 2")


def test_untrusted_candidate_never_executed(tmp_path):
    marker = tmp_path / "must_not_exist"
    malicious = f"open({str(marker)!r}, 'w').write('bad')"
    result = judge("def ref(x): return x", malicious,
                   task_id="local_reference", client=FakeClient())
    assert result["judge"]["correctness_score"] == 9
    assert not marker.exists()


@pytest.mark.parametrize("value", [
    {**GOOD, "correctness_score": True},
    {**GOOD, "correctness_score": 11},
    {**GOOD, "confidence": "certain"},
    {**GOOD, "issues": "no issues"},
    {**GOOD, "phantom": 1},
    {"correctness_verdict": "likely_correct"},
])
def test_invalid_model_scores_are_rejected(value):
    with pytest.raises(ValueError):
        parse_judgment(json.dumps(value))


def test_incomplete_response_is_not_scored():
    with pytest.raises(RuntimeError, match="did not complete"):
        judge("reference", "candidate", task_id="drkernel:0",
              client=FakeClient(status="incomplete"))


def test_reference_reads_v40_manifest_and_hash(tmp_path):
    recovery = tmp_path / "recovered"
    recovery.mkdir()
    reference = "import torch\nclass Model:\n    def forward(self, x): return x\n"
    item = {
        "upstream_id": "drkernel:0", "split": "train",
        "python_reference_text": reference,
        "source_reference_sha256": hashlib.sha256(reference.encode()).hexdigest(),
        "reference_status": "inert_upstream_untrusted_not_executable",
    }
    records = recovery / "references.jsonl"
    records.write_text(json.dumps(item) + "\n")
    manifest = {
        "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "references_jsonl_sha256": hashlib.sha256(records.read_bytes()).hexdigest(),
    }
    (recovery / "manifest.json").write_text(json.dumps(manifest))
    text, split = load_reference(recovery, "drkernel:0")
    assert text == reference
    assert split == "train"
    records.write_text(records.read_text().replace("drkernel:0", "drkernel:1"))
    with pytest.raises(ValueError, match="manifest SHA"):
        load_reference(recovery, "drkernel:0")
