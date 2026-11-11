# v46 20-sample grouped experimental RL pilot

**Status: experimental, not production.** 5 independent train-only prompts × 4
stochastic Qwen2.5-Coder-7B completions each, scored independently by a static
source reviewer. Candidates and reference sources are **never executed** by this
pilot. Only one conservative optimizer step is permitted, and only if safely
reviewed, same-prompt candidates have distinct quality rewards. Benchmarks and
held-out comparisons are separate future steps.

## Prerequisites
RTX 5080 CUDA within WSL, the v45 local Python environment, pinned base
checkpoint and its local snapshot, verified v40 references/v41 inventory,
GitHub remote access, active branch feat/v46-grouped-20-rl-pilot.

## Generate + publish original policy trajectories
```bash
cd ~/projects/autokernel-v40
git fetch origin
git switch -c feat/v46-grouped-20-rl-pilot --track origin/feat/v46-grouped-20-rl-pilot
source ~/projects/autokernel/.venv/bin/activate
python -m pytest -q tests/test_v46_grouped_rl.py tests/test_v45_policy_rl.py
python -m training.v46_grouped_rl rollout --batch v46-group20-pilot1 --count 20 --max-new-tokens 1536 --publish
```

**Stop if rollout fails.** Don't manually edit the batch or copy an existing
adapter into an incomplete state. Use a new unique batch name if an interrupted
rollout cannot be safely resumed. The saved adapter in v46-local-state is
excluded from Git; keep it locally with the original tokens.

## GitHub static review handoff
Tell ChatGPT: "Review the GitHub batch v46-group20-pilot1 from branch
feat/v46-grouped-20-rl-pilot using docs/V46_EXPERIMENTAL_STATIC_REWARD.md.
Read the original and generated text for every candidate; do not run them.
Commit 20 exactly bound records as
training/v43-review-batches/v46-group20-pilot1/scores-v46-experimental.jsonl.
Include five integer axes, source evidence for each, risk triage, SHA identity,
and null verified correctness/speedup. Then audit the results."

**Required JSON fields per scoring record:**
```json
{
  "challenge_id": "01-drkernel-123",
  "diagnostic_quality_score": 42.0,
  "axes": {
    "output_extraction": 2,
    "interface_structure": 2,
    "semantic_fidelity": 3,
    "backend_feasibility": 0,
    "optimization_reasoning": 0
  },
  "execution_risk_status": "no_obvious_risk_identified",
  "execution_risk_findings": [],
  "evidence": {
    "output_extraction": "Specific code-based explanation",
    "interface_structure": "Specific code-based explanation",
    "semantic_fidelity": "Specific code-based explanation",
    "backend_feasibility": "Specific code-based explanation",
    "optimization_reasoning": "Specific code-based explanation"
  },
  "policy_id": "autokernel_v46_uncapped_static_quality_experiment_v1",
  "policy_sha256": "<exact SHA-256 of docs/V46_EXPERIMENTAL_STATIC_REWARD.md>",
  "task_id": "drkernel:123",
  "reference_sha256": "<from manifest>",
  "candidate_sha256": "<from manifest>",
  "verified_correctness": null,
  "measured_speedup": null,
  "candidate_executed": false
}
```
The numerical example is illustrative. To calculate real score, use all five
axes and documented weights; **no caps**. Do not silently assign
`no_obvious_risk_identified` to an unknown/unsafe candidate to force a step.
Risk is independent of code quality.

## Audit and bounded update after review is committed
```bash
cd ~/projects/autokernel-v40
git pull --ff-only
python -m training.v46_grouped_rl audit --batch v46-group20-pilot1
python -m training.v46_grouped_rl update --batch v46-group20-pilot1 --lr 0.000001
cat training/v46-local-state/v46-group20-pilot1/training_report.json
```
A `no_learning_signal` outcome is possible and correct when safety-eligible,
within-prompt rewards have no contrast. A changed adapter hash is evidence
only of a parameter update, not of higher correctness or performance.
```
