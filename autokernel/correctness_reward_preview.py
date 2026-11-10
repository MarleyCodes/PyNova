"""v0.37 diagnostic correctness-reward policy proposal; NEVER enables RL.

No reward is issued from code syntax, a static gate, self-reported speedups,
absent receipts, or Docker infrastructure failures. This is a preview only:
training_eligible is always False until test calibration, anti-gaming, and
independent validation are explicitly approved.
"""
from dataclasses import dataclass, asdict

VERSION = "v37_correctness_reward_preview_v1"


@dataclass(frozen=True)
class RewardPreview:
    version: str
    status: str
    diagnostic_score: float | None
    score_available: bool
    training_eligible: bool
    reason: str
    correctness_fraction: float | None

    def to_dict(self):
        return asdict(self)


def preview_reward(receipt: dict | None) -> dict:
    """Conservative diagnostic score from an externally recorded GPU result.

    Caller must first verify record provenance, suite identity, source SHA,
    and the independent worker receipt. A score is NOT a validated reward.
    """
    if receipt is None or not isinstance(receipt, dict):
        return RewardPreview(
            VERSION, "not_evaluated", None, False, False,
            "No reviewed GPU correctness evidence", None).to_dict()

    status = receipt.get("status")
    correctness = receipt.get("correctness")
    if (receipt.get("record_type") != "general_gpu_correctness_receipt"
            or not isinstance(correctness, dict)
            or receipt.get("source_reviewed") is not True
            or receipt.get("gpu_launch_acknowledged") is not True):
        return RewardPreview(
            VERSION, "untrusted_evidence", None, False, False,
            "Missing explicit reviewed Docker evidence", None).to_dict()

    total = correctness.get("tests_total")
    passed = correctness.get("tests_passed")
    failed = correctness.get("tests_failed")
    if (type(total) is not int or not 1 <= total <= 256
            or type(passed) is not int or type(failed) is not int
            or not 0 <= passed <= total
            or not 0 <= failed <= total
            or passed + failed > total):
        return RewardPreview(
            VERSION, "invalid_evidence", None, False, False,
            "Inconsistent test counts", None).to_dict()

    if status in ("worker_failed", "infrastructure_failure"):
        return RewardPreview(
            VERSION, status, None, False, False,
            "Hardware, runner, timeout or harness failure is not a model penalty",
            None).to_dict()

    if status == "candidate_load_failed":
        if passed or failed:
            return RewardPreview(
                VERSION, "invalid_evidence", None, False, False,
                "Import failure cannot claim completed test cases", None).to_dict()
        return RewardPreview(
            VERSION, status, 0.0, True, False,
            "Candidate failed to import in Docker", 0.0).to_dict()

    if status == "correctness_passed":
        if (correctness.get("passed") is not True
                or passed != total or failed != 0):
            return RewardPreview(
                VERSION, "invalid_evidence", None, False, False,
                "Claimed full correctness lacks full case coverage", None).to_dict()
        return RewardPreview(
            VERSION, status, 1.0, True, False,
            "All versioned correctness cases passed; no speed reward",
            1.0).to_dict()

    if status == "correctness_failed":
        if (correctness.get("passed") is not False
                or failed < 1 or passed + failed < 1):
            return RewardPreview(
                VERSION, "invalid_evidence", None, False, False,
                "Claimed failure lacks a failing case", None).to_dict()
        rows = receipt.get("cases")
        if not isinstance(rows, list) or len(rows) != passed + failed:
            return RewardPreview(
                VERSION, "invalid_evidence", None, False, False,
                "No consistent per-case evidence", None).to_dict()
        if any(row.get("failure_stage") == "candidate_execution"
               for row in rows if row.get("passed") is False):
            return RewardPreview(
                VERSION, status, 0.0, True, False,
                "Kernel failed during compile/launch; further tests may be skipped",
                passed / total).to_dict()
        # A partial correctness signal, capped below the full 1.0 reward.
        score = round(0.8 * passed / total, 6)
        return RewardPreview(
            VERSION, status, score, True, False,
            "Partial per-case correctness only; not an RL reward",
            passed / total).to_dict()

    return RewardPreview(
        VERSION, "unknown_status", None, False, False,
        "Unrecognized correctness outcome", None).to_dict()
