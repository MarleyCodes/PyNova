# AutoKernel v0.36: separate general Triton preflight from functional correctness

## Why this change

The historical AutoKernel static validator enforces the exact shape
used by AutoKernel's original generated candidate templates. It demands
specific imports, module structure, candidate(x), a module-level
@triton.jit, tl.program_id, tl.arange, and mask= arguments.
These are useful template invariants but NOT universal Triton
correctness requirements. A valid scalar-load kernel, alternative
import alias or multi-kernel design can be rejected even though it
may work.

The frozen v0.35 model comparison had 0/8 legacy-gate acceptances in
both arms. This is not the same as 0/8 GPU-correct kernels.
Separately, several generated programs have genuine API/math errors.

v0.36 fixes that experimental confound. It does not make the models
write correct code, and it does NOT weaken the existing
template/lineage approval checks by default.

## Validation levels

1. Syntax + callable task interface, general preflight
   (autokernel.general_validation.validate_general): checks size,
   UTF-8, Python AST, exactly one synchronous module-level candidate
   function with the correct catalog positional input names. Returns
   review_eligible, plus independent triton_evidence and diagnostic
   advisories. It does not require particular imports, tile sizes, masks,
   or kernel launch style. API warnings such as triton.tid() and torch
   inside a JIT kernel are advisories, not correctness rewards.
   AST checks never execute candidate source.
2. Eligibility for GPU review: a matched, intact source snapshot with
   the requisite candidate signature, detectable Triton JIT
   declaration, complete generation (when replaying v0.35), and an
   AutoKernel task supported by the existing GPU test worker.
   This is an invitation to human review, NOT authorization or
   proof of correctness.
3. Manual source review/approval: operator inspects the exact full
   source and confirms the matching SHA-256. An approval record binds
   task, snapshot, validation profile and hash; approval can be
   revoked. The historical canonical-template verification cannot be
   used to bypass manual review for general model-authored code.
4. GPU evaluation: only independently and explicitly acknowledged
   isolated Docker sessions can compile/execute that reviewed source.
   Run correctness tests against trusted PyTorch reference and distinct
   edge shapes before believing any performance results. Docker/GPU is
   NOT a strong security boundary against actively hostile code.
5. RL rewards (future): derive only from valid GPU evidence, never
   AST validity, model-reported speedups or preflight acceptance.
   Wrong output, runtime failure, and infrastructure failure must be
   distinguished. This branch creates NO training rewards.

## Audit existing frozen v0.35 outputs without model or GPU execution

The trained adapter and 16 generated outputs live in sibling
worktrees. First pull this branch into a new worktree:

    cd ~/projects/autokernel-v35
    git fetch origin
    git worktree add ../autokernel-v36 origin/feat/v36-general-triton-validator
    cd ../autokernel-v36

    ~/projects/autokernel/.venv/bin/python -m pytest -q \
      tests/test_v36_general_validation.py \
      tests/test_v35_compare.py \
      tests/test_v35_score.py

    bash scripts/v36_revalidate_v35.sh --audit

This automatically selects the latest frozen v0.35 experiment from
~/projects/autokernel-v35/training/v35-runs/. Set
V35_EXPERIMENT=/absolute/path/to/experiment to override it.

One short report shows each model's syntax, signature, general-review
eligibility, GPU review eligibility and advisory warning counts.
The full read-only re-score is in
training/v36-audits/audit-.../audit.json.

No candidate source is imported, compiled, executed, or approved,
and no new model inference is requested. Source SHA-256s are checked
against the original v0.35 result records. The old experiment
artifacts are left unchanged.

### Optional: prepare inert GPU-review requests

    bash scripts/v36_revalidate_v35.sh --prepare-review

This creates separate exact-hash, unapproved, nonexecutable review
records only for candidate/task pairs with a valid interface,
recognizable Triton JIT, complete generation and existing GPU worker
support. Those records do not count as correctness, do not imply
approval, and do not initiate execution. A reviewer must inspect and
approve each exact source and separately authorize a bounded Docker
GPU run.

The existing trusted GPU worker supports selected unary and
normalization/reduction tasks; it does not yet support all
multiargument matrix-multiplication benchmark tasks. No false
correctness labels are assigned to unsupported tasks.

## Opt-in general validation for NEW AutoKernel model generations

    cd ~/projects/autokernel-v36
    ~/projects/autokernel/.venv/bin/python -m autokernel \
      --task normalization_softmax_001 \
      --model qwen2.5-coder:7b-instruct \
      --validation-profile triton_general_v1 \
      --max-attempts 4

The default legacy_template_v1 gate and historical template search,
lineage records and RL-pilot workflows are unchanged. General mode
uses a less prescriptive task prompt and distinguishes hard entrypoint
errors from advisory implementation warnings. It refuses pure-PyTorch
fallbacks without recognizable JIT for review requests. It creates
blocked evaluation requests; it cannot approve or launch code itself.

## Scientific limitations

General preflight accepts code with the right Python interface even if
it computes the wrong answer or uses invalid Triton operations. This
is intentional: correctness is not established by a syntactic gate.
A program can also contain a fake JIT kernel while implementing the
task in PyTorch; detecting this reliably requires independent review
and runtime constraints, not merely an AST heuristic.

The v0.35 pilot's eight tasks are small, and DR.Kernel training-data
semantic overlap is not yet ruled out. Do not claim performance gains
from gaming-contended GPU timings or a small collection of generated
programs. Do not treat review_eligible as a substitute for measured
pass@1.

Large SFT datasets may improve the model, but quantity alone is not
proof of correctness and a low-rank QLoRA adapter does not rewrite
all pretrained parameters. Future training choices need independent
held-out functional evaluation.
