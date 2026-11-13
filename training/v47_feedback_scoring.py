"""Training-side, non-promoting analysis of workload-conditioned GPU measurements.

This module ONLY analyzes already-normalized numeric rows. It does not import
generated code, inspect GPU receipts, authenticate external measurements, run
CUDA, select examples, export SFT targets, or emit a learnable RL reward.

The independent GPU verifier must own source/contract/harness/image checks and
any eventual promotion decision. No field emitted here establishes provenance
or training eligibility; return records are diagnostic even when complete.

Example row (NOT a trusted receipt):
  dict(n=1048576, dtype="float32", stride=1, run_id="independent-1",
       candidate_us=10.0, torch_compile_us=15.0, correct=True)

The optional profile weights are explicit task-policy choices, not inferred
from how many samples were collected. Repeated rows within a single run are
median-aggregated BEFORE profiles are weighted; repetitions are not
independent replications.
"""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import median


class FeedbackError(ValueError):
    pass


def _profile_key(item):
    n, stride, dtype = (item.get(k) for k in ("n", "stride", "dtype"))
    if type(n) is not int or n < 0:
        raise FeedbackError("Profile n must be a nonnegative integer")
    if type(stride) is not int or stride < 1:
        raise FeedbackError("Profile stride must be a positive integer")
    if dtype not in ("float32", "float16", "bfloat16"):
        raise FeedbackError("Unsupported profile dtype")
    return (n, stride, dtype)


def _positive_finite(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def score_workload_feedback(rows, workload, *, min_distinct_runs=2, clip_ratio=4.0):
    """Return read-only diagnostic statistics, NEVER approval or RL labels.

    rows: normalized candidate observations sourced from independently
          validated GPU receipts by a FUTURE trust-boundary adapter; callers
          should not feed raw user/candidate-provided JSON here.
    workload: explicit list of {n, stride, dtype, weight}, one per mandatory
              evaluation configuration. Every listed config is required.

    Any explicit failed correctness observation, including on profiles not
    present in workload, blocks performance interpretation. Absent profiles,
    missing run diversity, or invalid metrics also abstain. This scorer cannot
    authenticate run IDs: trust must be established before this function.
    """
    if type(min_distinct_runs) is not int or min_distinct_runs < 2:
        raise FeedbackError("Require >=2 genuinely independent runs")
    if not _positive_finite(clip_ratio) or clip_ratio < 1:
        raise FeedbackError("Invalid ratio clipping cap")
    specs = {}
    for row in workload:
        if not isinstance(row, dict):
            raise FeedbackError("Invalid workload record")
        key = _profile_key(row)
        weight = row.get("weight")
        if not _positive_finite(weight):
            raise FeedbackError("Workload weights must be positive and finite")
        if key in specs:
            raise FeedbackError("Duplicate workload profile")
        specs[key] = float(weight)
    if not specs:
        raise FeedbackError("At least one required workload profile needed")

    samples = defaultdict(lambda: defaultdict(list))
    incorrect = []
    count = 0
    for row in rows:
        if not isinstance(row, dict):
            raise FeedbackError("Invalid measurement row")
        key = _profile_key(row)
        correct = row.get("correct")
        run = row.get("run_id")
        if type(correct) is not bool:
            raise FeedbackError("Missing strict correctness result")
        if not isinstance(run, str) or not run.strip():
            raise FeedbackError("Missing independent run identifier")
        count += 1
        if not correct:
            incorrect.append(dict(n=key[0], stride=key[1], dtype=key[2],
                                  run_id=run))
            continue
        if key not in specs:
            continue
        c, t = row.get("candidate_us"), row.get("torch_compile_us")
        if not _positive_finite(c) or not _positive_finite(t):
            raise FeedbackError("Missing finite positive timings")
        samples[key][run].append(math.log(t/c))
    if incorrect:
        return dict(status="correctness_failed", training_eligible=False,
                    execution_rl_reward=None, workload_log_speedup=None,
                    profile_scores=[], failing_cases=incorrect,
                    observed_rows=count,
                    caveat="Receipt authenticity and semantic correctness must be checked upstream.")
    incomplete = [
        dict(n=k[0], stride=k[1], dtype=k[2],
             distinct_runs=len(samples[k]), minimum_required=min_distinct_runs)
        for k in specs if len(samples[k]) < min_distinct_runs
    ]
    if incomplete:
        return dict(status="insufficient_independent_coverage",
                    training_eligible=False, execution_rl_reward=None,
                    workload_log_speedup=None, profile_scores=[],
                    missing_coverage=incomplete, failing_cases=[], observed_rows=count,
                    caveat="Run IDs are unverified labels; real independence must be established upstream.")

    cap = math.log(clip_ratio)
    profiles = []
    total_weight = sum(specs.values())
    total_log = 0.0
    for key in sorted(specs):
        per_run = [median(observations) for observations in samples[key].values()]
        # One score per independent run, no matter how many repeated records.
        typical = median(per_run)
        clipped = max(-cap, min(cap, typical))
        weight = specs[key] / total_weight
        total_log += weight * clipped
        profiles.append(dict(n=key[0], stride=key[1], dtype=key[2],
                             weight=weight, independent_runs=len(per_run),
                             within_run_observations=sum(map(len, samples[key].values())),
                             median_run_log_speedup=typical,
                             median_run_speedup=math.exp(typical),
                             worst_run_speedup=math.exp(min(per_run)),
                             clipped_log_speedup=clipped))
    return dict(status="diagnostic_only", training_eligible=False,
                execution_rl_reward=None, workload_log_speedup=total_log,
                workload_geometric_speedup=math.exp(total_log),
                profile_scores=profiles, failing_cases=[], observed_rows=count,
                caveat=("Not a GPU attestation, RL reward or SFT promotion. "
                        "Required profiles, numeric inputs, run independence, "
                        "and source hashes must be authenticated by the independent verifier."))
