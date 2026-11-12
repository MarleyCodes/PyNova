"""CPU-only regression tests for hash-bound manual static reviews.

No candidate imports, torch inference, Docker, or remote model calls.
"""
import copy
import json

import pytest

from autokernel.native_contracts import digest, repair_feedback
from autokernel.native_static_review import (
    AXES, LIMITATIONS, accept, prepare, quality_from_axes,
)

SOURCE = (
    "class ModelNew:\n"
    "    def forward(self, x):\n"
    "        return x * x + 2 * x + 1\n"
)


def run_fixture(tmp_path, source=SOURCE):
    run = tmp_path / "run"
    run.mkdir()
    data = (source + "\n").encode()
    (run / "candidate.py").write_bytes(data)
    (run / "generation.json").write_text(json.dumps({
        "status": "static_pass",
        "task": "polynomial",
        "source_sha256": digest(data),
        "executed": False,
    }))
    return run


def review_fixture(run):
    state = prepare(run)
    request = json.loads((run / "review_request.json").read_text())
    review = {
        "rubric_version": request["rubric_version"],
        "rubric_sha256": request["rubric_sha256"],
        "request_sha256": state["request_sha256"],
        "task": "polynomial",
        "candidate_sha256": state["candidate_sha256"],
        "reference_sha256": state["reference_sha256"],
        "contract_sha256": state["contract_sha256"],
        "reviewer": {"model": "GPT-6", "mode": "manual_chatgpt_static"},
        "review_status": "scored",
        "axes": {
            "output_extraction": 2, "interface_structure": 3,
            "semantic_fidelity": 4, "backend_feasibility": 2,
            "optimization_reasoning": 1,
        },
        "evidence": {axis: "Source inspection at ModelNew.forward; advisory only."
                     for axis in AXES},
        "findings": [{
            "severity": "minor", "location": "ModelNew.forward",
            "issue": "No proof of runtime behavior from static source",
            "confidence": "high",
        }],
        "review_risk": "needs_manual_review",
        "review_limitations": LIMITATIONS.copy(),
        "verified_correctness": None,
        "measured_speedup": None,
        "approved_for_execution": False,
        "candidate_executed": False,
        "train_positive_target": False,
    }
    return review


def save_review(run, review):
    path = run / "review.json"
    path.write_text(json.dumps(review) + "\n")
    return path


def test_five_axis_weighted_formula_and_rejections():
    assert quality_from_axes({
        "output_extraction": 2, "interface_structure": 3,
        "semantic_fidelity": 5, "backend_feasibility": 3,
        "optimization_reasoning": 2,
    }) == 100.0
    assert quality_from_axes({
        "output_extraction": 2, "interface_structure": 2,
        "semantic_fidelity": 3, "backend_feasibility": 2,
        "optimization_reasoning": 1,
    }) == 66.166667
    with pytest.raises(ValueError):
        quality_from_axes({axis: True for axis in AXES})
    with pytest.raises(ValueError):
        quality_from_axes({"output_extraction": 2})


def test_prepare_is_inert_and_binds_source_contract(tmp_path):
    marker = tmp_path / "NEVER_EXECUTED"
    source = 'open(%r, "w").write("no")\n' % str(marker) + SOURCE
    run = run_fixture(tmp_path, source=source)
    summary = prepare(run)
    request = json.loads((run / "review_request.json").read_text())
    assert request["candidate_sha256"] == summary["candidate_sha256"]
    assert request["untrusted_candidate_source"] == source + "\n"
    assert "return x*x + 2*x + 1" in request["trusted_reference_source"]
    assert request["candidate_executed"] is False
    assert request["approved_for_execution"] is False
    assert not marker.exists()
    with pytest.raises(FileExistsError):
        prepare(run)


def test_accept_emits_advisory_receipt_and_compatible_repair_feedback(tmp_path):
    run = run_fixture(tmp_path)
    review = review_fixture(run)
    review["static_score_0_100"] = quality_from_axes(review["axes"])
    result = accept(run, save_review(run, review))
    receipt = json.loads((run / "native_static_review.json").read_text())
    feedback = json.loads((run / "static-repair-feedback.json").read_text())
    assert result["static_score_0_100"] == receipt["static_score_0_100"]
    assert receipt["static_proxy_only"] is True
    assert receipt["execution_rl_reward"] is None
    assert receipt["verified_correctness"] is None
    assert receipt["measured_speedup"] is None
    assert receipt["approved_for_execution"] is False
    assert feedback["status"] == "static_review_only"
    assert feedback["failure"]["executed"] is False
    assert feedback["correctness"] is None
    assert feedback["performance"] is None
    assert "advisory_static_code_review" in repair_feedback(
        (run / "static-repair-feedback.json").read_text()
    )
    with pytest.raises(ValueError, match="already exist"):
        accept(run, run / "review.json")


@pytest.mark.parametrize("tamper", [
    lambda r: r.update(candidate_sha256="0" * 64),
    lambda r: r.update(request_sha256="f" * 64),
    lambda r: r.update(rubric_sha256="f" * 64),
    lambda r: r.update(verified_correctness=True),
    lambda r: r.update(measured_speedup=2.0),
    lambda r: r.update(approved_for_execution=True),
    lambda r: r.update(train_positive_target=True),
    lambda r: r.update(candidate_executed=True),
    lambda r: r.update(review_limitations=[]),
    lambda r: r.update(review_risk="not_assessed"),
    lambda r: r.update(static_score_0_100=100),
    lambda r: r["axes"].update(semantic_fidelity=10),
    lambda r: r["axes"].update(semantic_fidelity=True),
    lambda r: r["evidence"].update(semantic_fidelity=""),
])
def test_rejects_malformed_or_fake_review_claims(tmp_path, tamper):
    run = run_fixture(tmp_path)
    review = review_fixture(run)
    tamper(review)
    with pytest.raises(ValueError):
        accept(run, save_review(run, review))
    assert not (run / "native_static_review.json").exists()
    assert not (run / "static-repair-feedback.json").exists()


def test_source_changed_since_prepare_rejected(tmp_path):
    run = run_fixture(tmp_path)
    review = review_fixture(run)
    (run / "candidate.py").write_text(SOURCE + "# changed\n")
    with pytest.raises(ValueError, match="identity"):
        accept(run, save_review(run, review))


def test_request_tamper_rejected_even_if_reviewer_matches_hash(tmp_path):
    run = run_fixture(tmp_path)
    review = review_fixture(run)
    p = run / "review_request.json"
    request = json.loads(p.read_text())
    request["trusted_contract"]["cases"] = []
    p.write_text(json.dumps(request))
    review["request_sha256"] = digest(p.read_bytes())
    with pytest.raises(ValueError, match="drift"):
        accept(run, save_review(run, review))


def test_unscorable_review_cannot_create_a_reward(tmp_path):
    run = run_fixture(tmp_path)
    review = review_fixture(run)
    review["review_status"] = "unscorable"
    review["axes"] = None
    review["evidence"] = None
    review["review_risk"] = "not_assessed"
    result = accept(run, save_review(run, review))
    assert result["static_score_0_100"] is None
    assert result["execution_rl_reward"] is None


def test_blocked_review_not_eligible_for_execution(tmp_path):
    run = run_fixture(tmp_path)
    review = review_fixture(run)
    review["review_risk"] = "blocked"
    review["findings"][0]["severity"] = "blocker"
    result = accept(run, save_review(run, review))
    assert result["risk"] == "blocked"
    receipt = json.loads((run / "native_static_review.json").read_text())
    assert receipt["approved_for_execution"] is False


def test_missing_generation_static_pass_rejected(tmp_path):
    run = run_fixture(tmp_path)
    metadata = json.loads((run / "generation.json").read_text())
    metadata["status"] = "failed"
    (run / "generation.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="statically valid"):
        prepare(run)
