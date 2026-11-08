"""Pure, descriptive paired-benchmark statistics; never executes candidate code.

Bootstrap intervals are descriptive: rounds may be correlated (clocks, thermals,
background load). This module deliberately NEVER marks a result as a verified
optimization or as eligible for training without independent replication.
"""

import math
import random
import statistics

ROUNDS = 9
MIN_GAIN = 0.03
MAX_RELATIVE_RANGE = 0.15


class InvalidMeasurements(ValueError):
    pass


def positive(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def percentile(sorted_values, fraction):
    if not sorted_values:
        raise InvalidMeasurements("empty measurements")
    loc = fraction * (len(sorted_values) - 1)
    a = int(loc)
    b = min(a + 1, len(sorted_values) - 1)
    t = loc - a
    return sorted_values[a] * (1 - t) + sorted_values[b] * t


def summarise_rounds(rounds):
    """Return a cautious, within-session *provisional* comparison.

    Each round must have two timing samples per candidate in an ABBA or BAAB
    sequence. Pair within a round to reduce environmental drift.
    """
    if not isinstance(rounds, list) or len(rounds) != ROUNDS:
        raise InvalidMeasurements(f"Expected exactly {ROUNDS} paired rounds")
    parent, child, log_ratio = [], [], []
    for i, row in enumerate(rounds):
        if not isinstance(row, dict):
            raise InvalidMeasurements("Malformed paired round")
        seq = row.get("order")
        expected = ("parent", "child", "child", "parent") if i % 2 == 0 else (
            "child", "parent", "parent", "child")
        if not isinstance(seq, list) or tuple(seq) != expected:
            raise InvalidMeasurements("Paired order differs from counterbalanced protocol")
        samples = row.get("timings_us")
        if not isinstance(samples, list) or len(samples) != 4 or not all(map(positive, samples)):
            raise InvalidMeasurements("Each round requires four finite positive microsecond timings")
        p = statistics.median(x for s, x in zip(seq, samples) if s == "parent")
        c = statistics.median(x for s, x in zip(seq, samples) if s == "child")
        parent.append(p)
        child.append(c)
        ratio_log = math.log(p) - math.log(c)
        if not math.isfinite(ratio_log) or abs(ratio_log) > 20:
            raise InvalidMeasurements("Implausible or unbounded paired speedup")
        log_ratio.append(ratio_log)
    # Median of within-round ratios, not ratio of two unrelated run medians.
    log_med = statistics.median(log_ratio)
    speedup = math.exp(log_med)
    # Simple nonparametric bootstrap of the round-level log-ratio median.
    # This has limited inferential validity when successive rounds are correlated.
    gen = random.Random(20261107)
    bmed = sorted(statistics.median(gen.choices(log_ratio, k=ROUNDS)) for _ in range(2000))
    low = math.exp(percentile(bmed, 0.025))
    high = math.exp(percentile(bmed, 0.975))
    pmed = statistics.median(parent)
    cmed = statistics.median(child)
    pspread = (max(parent) - min(parent)) / pmed
    cspread = (max(child) - min(child)) / cmed
    stable = max(pspread, cspread) <= MAX_RELATIVE_RANGE
    if not stable:
        outcome = "noisy_inconclusive"
    elif low > 1 + MIN_GAIN:
        outcome = "provisionally_faster"
    elif high < 1 / (1 + MIN_GAIN):
        outcome = "provisionally_slower"
    else:
        outcome = "inconclusive"
    return {
        "parent_median_us": pmed,
        "child_median_us": cmed,
        "paired_speedup_parent_over_child": speedup,
        "bootstrap_95pct_interval": [low, high],
        "parent_relative_range": pspread,
        "child_relative_range": cspread,
        "noise_gate_passed": stable,
        "outcome": outcome,
        "minimum_practical_gain": MIN_GAIN,
        "independent_replication_required": True,
        "method": "9 counterbalanced ABBA/BAAB rounds; descriptive bootstrap of paired log-ratio median",
    }
