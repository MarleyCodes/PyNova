"""Pure, prospective RL-v2 grouping and baseline policy. No model or GPU imports.

Groups with identical Python ASTs (ignoring whitespace and comments) receive
equal total weight. AST identity is NOT proof of mathematical equivalence.
Do not use these helpers on a batch sampled under reward policy v1.
"""
import ast
import hashlib
import math
import re
import statistics

FINGERPRINT_VERSION = "python_ast_v1"
MIN_GROUP_REWARD_GAP = 0.01
MAX_WITHIN_GROUP_SPREAD = 0.20
MIN_ADVANTAGE_SCALE = 0.05


def syntax_fingerprint(source: str) -> str:
    """Hash normalized Python syntax, or raw bytes for unparseable attempts."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "raw:" + hashlib.sha256(source.encode("utf-8")).hexdigest()
    normalized = ast.dump(tree, annotate_fields=True, include_attributes=False)
    return "ast:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def v2_weight_plan(scored_samples):
    """Compute per-trajectory weights for a centered, duplicate-aware loss.

    Only fully observed AST groups with consistent numeric evidence count.
    The batch mean and normalization are calculated across DISTINCT groups,
    rather than overweighting frequently generated near-identical code.
    Returns a skipped plan if the available evidence cannot rank two groups.
    """
    if not isinstance(scored_samples, list):
        raise ValueError("Scored samples must be a list")
    groups = {}
    for i, item in enumerate(scored_samples):
        if not isinstance(item, dict):
            raise ValueError("Malformed reward sample")
        fingerprint = item.get("syntax_fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch(
                r"(?:ast|raw):[a-f0-9]{64}", fingerprint):
            raise ValueError("Missing/invalid v2 syntax fingerprint")
        reward = item.get("reward")
        if not isinstance(reward, dict):
            raise ValueError("Missing sample reward")
        value = reward.get("value")
        if (value is not None and
                (type(value) not in (float, int) or
                 not math.isfinite(value) or not -1 <= value <= 1)):
            raise ValueError("Invalid numeric reward")
        groups.setdefault(fingerprint, []).append((i, value))

    accepted = {}
    rejected = []
    for fingerprint, members in groups.items():
        values = [value for _, value in members]
        if any(value is None for value in values):
            rejected.append({"fingerprint": fingerprint,
                             "size": len(members), "reason": "abstaining_duplicate"})
            continue
        if max(values) - min(values) > MAX_WITHIN_GROUP_SPREAD:
            rejected.append({"fingerprint": fingerprint,
                             "size": len(members), "reason": "inconsistent_duplicate_rewards"})
            continue
        accepted[fingerprint] = {
            "members": [i for i, _ in members],
            "mean_reward": statistics.mean(values),
        }

    result = {"policy": "v2_centered_unique_ast_v1",
              "fingerprint_version": FINGERPRINT_VERSION,
              "group_count": len(accepted),
              "excluded_groups": rejected, "groups": [
                  {"fingerprint": key, "size": len(group["members"]),
                   "mean_reward": group["mean_reward"]}
                  for key, group in accepted.items()
              ]}
    if len(accepted) < 2:
        return {**result, "status": "skipped",
                "reason": "fewer_than_two_reliable_distinct_groups",
                "weights": {}}

    averages = [g["mean_reward"] for g in accepted.values()]
    if max(averages) - min(averages) < MIN_GROUP_REWARD_GAP:
        return {**result, "status": "skipped",
                "reason": "no_distinguishable_group_reward",
                "weights": {}}
    baseline = statistics.mean(averages)
    scale = max(MIN_ADVANTAGE_SCALE, max(abs(x - baseline) for x in averages))
    weights = {}
    for group in accepted.values():
        advantage = (group["mean_reward"] - baseline) / scale
        for i in group["members"]:
            weights[i] = advantage / (len(accepted) * len(group["members"]))
    if not math.isclose(sum(weights.values()), 0., abs_tol=1e-12):
        raise ValueError("Centered group weights do not sum to zero")
    return {**result, "status": "ready", "reason": None,
            "baseline": baseline, "advantage_scale": scale,
            "weights": weights}
