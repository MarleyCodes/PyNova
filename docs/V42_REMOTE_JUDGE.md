# AutoKernel v0.42 — GPT-5.6 remote static judge

**Goal:** replace the ongoing local correctness-validator expansion with a
small, API-based **heuristic code judge** so we can return to optimizing the
local Qwen model. This is an intentionally narrow prototype.

## What it does

- Sends an existing recovered DR.Kernel reference and a candidate's source
  text to the OpenAI Responses API model \`gpt-5.6-sol\` (high reasoning).
- Gets structured JSON with a likely-correct/likely-incorrect/uncertain
  verdict, correctness plausibility score (0–10), estimated optimization
  score (0–10), confidence and short issue explanations.
- Saves source SHA-256s, task identity, model ID, token counts and the score.
- **Does not** execute code locally or remotely, test correctness, benchmark
  speed, or approve an RL reward. The numeric scores are model opinions.
- Makes **one paid request per CLI invocation**; no background loops/batches.

GPT-5.6's requested API model is \`gpt-5.6-sol\`; \`gpt-5.6\` is an alias.
Requires API access and billing **separate from ChatGPT subscriptions**.

## One-candidate test (WSL)

\`\`\`bash
cd ~/projects/autokernel-v40
git fetch origin
git merge --ff-only origin/feat/v42-openai-remote-judge

source ~/projects/autokernel/.venv/bin/activate
python -m pip install openai
python -m pytest -q tests/test_v42_remote_judge.py

# Obtain an OpenAI API key from the OpenAI API Platform.
# Don't paste your key in chats or commit it to GitHub.
read -rsp 'OpenAI API key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY

# Score an existing candidate (replace with a source file from your runs).
mkdir -p training/v42-judgments
python -m training.v42_remote_judge \
  --task-id drkernel:0 \
  --recovery training/v40-references/recovered-20261111 \
  --candidate /absolute/path/to/candidate.py \
  --output training/v42-judgments/drkernel-0-first.json

unset OPENAI_API_KEY
\`\`\`

For simple self-authored code instead of a recovered record:

\`\`\`bash
python -m training.v42_remote_judge \
  --reference-file /path/to/reference.py \
  --candidate /path/to/candidate.py \
  --output training/v42-judgments/local-001.json
\`\`\`

The output path must not exist already. Failed/incomplete/refused API
responses yield **no score file**. The script has no CUDA dependency.

## Research interpretation

A strong code model can catch many bugs without a bespoke runtime validator,
but **cannot reliably verify** all equivalence or speed claims by inspection.
This is a surrogate preference or plausibility signal, not factual
correctness and not verified speedup. A training model can learn to exploit
the judge's preferences, so this cannot establish real-world progress.

Before promoting scores to RL reward:

1. Manually curate a small set of known-correct, known-wrong and
   uncertainty-inducing implementations, including state/shape errors.
2. Run the judge on that fixed set and inspect false positives (especially
   high scores for known-wrong code); revise the rubric only if needed.
3. Log results and API usage. Compare future trained models on independent,
   leakage-controlled held-out tasks. Keep any real GPU tests as occasional
   independent audits, not the central reward pipeline.

The recovered v0.34 splits are not verified semantic deduplication. Treat
any train/test claims cautiously until controlled splits are established.
