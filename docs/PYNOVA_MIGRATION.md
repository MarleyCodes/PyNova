# PY//NOVA — repository and CLI migration

**Date:** 2026-11-12  
**Old GitHub location:** `MarleyCodes/autokernel`  
**New canonical GitHub location:** [`MarleyCodes/PyNova`](https://github.com/MarleyCodes/PyNova)

GitHub reports the rename using the same repository identity. Prior branch names, pull requests and commits remain; GitHub may redirect old links, but use the new canonical remote in commands and new documentation.

## Update an existing WSL clone

**Do not discard local modifications.** In particular, the existing `training/v46_grouped_rl.py` change in the user's worktree has not been modified or overwritten by this rebrand.

```bash
cd ~/projects/autokernel-v40
git status --short
git remote set-url origin https://github.com/MarleyCodes/PyNova.git
git remote -v
git fetch origin
git switch feat/v46-grouped-20-rl-pilot
git pull --ff-only origin feat/v46-grouped-20-rl-pilot
source .venv-drkernel/bin/activate
python -m pynova profile
```

Keep the current on-disk directory name if other scripts, virtual environments or experiments refer to it. A GitHub repository rename does **not** require a filesystem-directory rename.

## Names, locations and compatibility

| Surface | New name | Kept for compatibility |
|---|---|---|
| Project and README | **PY//NOVA — Ignite the Machine** | Historical AutoKernel reports |
| GitHub repository | `MarleyCodes/PyNova` | Redirects from old repo may work |
| CLI | `python -m pynova` | `python -m autokernel` |
| Internal engine package | Later migration only | `autokernel/` |
| WSL workspace | May remain `autokernel-v40` | Existing absolute paths |
| RL policy IDs, hashes, pins | Unchanged | Original experiment identifiers |
| Old branch names | Unchanged | Reproducible Git references |

This is **branding and CLI compatibility**, not a retroactive migration of data formats, model weights, numerical results or historical identifiers.

## Status and safety

The pinned Dr. Kernel-8B checkpoint remains revision `990fe42cd4970686b50d9e84f25043270618ed7f`. Existing source approval and isolated GPU evaluation requirements remain unchanged. No generated candidate should be executed merely because the new CLI has returned a code file. The last recorded 4,096-token generation ended with `token_limit`; code-generation quality and RTX 5080 speedups remain unverified.

## Follow-up cleanup

When a future release is stable, update external badges, documentation links and GitHub repository settings (description, topics, social preview) to use PyNova. Avoid mass-renaming historical paths or branch names: those are referenced by prior experiments, CI records and manifests.
