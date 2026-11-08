# AutoKernel multi-candidate proposal search

Generate several independent **unapproved** kernel proposals from a parent with
a matching, manually reviewed GPU evaluation.

Each accepted proposal gets its own `autokernel_runs/run-*` directory, candidate
registry, lineage file and blocked evaluation request. A summary goes into an
ignored `autokernel_searches/search-*/manifest.json`.

## Run in WSL

```bash
cd ~/projects/autokernel
source .venv/bin/activate
python -m autokernel.search autokernel_runs/run-441r7sk0 \
  --candidates 3 --max-attempts 5 --extract-single-code-block
```

The controller rejects exact SHA-256 copies of the evaluated parent or previously
accepted search siblings **or previously approved candidates for the same task**.
Retry prompts vary their requested implementation strategy; a repeated response
does not receive an identical retry prompt. Each slot has its own attempt limit.
Exhausted slots are recorded as failures, while subsequent slots can still run.
A partial search exits nonzero and preserves any accepted proposals.

To list accepted proposals:

```bash
python - <<'PY'
import json
from pathlib import Path
root = Path('autokernel_searches')
folder = max(root.glob('search-*'), key=lambda p: p.stat().st_mtime)
manifest = json.loads((folder / 'manifest.json').read_text())
print('Search:', folder, manifest['status'])
for row in manifest['candidates']:
    print(row['slot'], row['run_dir'], row['source_sha256'])
PY
```

For **each** run you choose to evaluate, independently inspect its exact source:

```bash
python -m autokernel.approval inspect <run_dir>
```

Only after personally reviewing the source may you choose to issue a separate
`approval approve` command with the exact `--sha256` and
`--reviewed-source` flag. GPU evaluation then requires its own explicit
container launch and risk acknowledgement. GPU Docker is not a security VM.

**Limitations:** exact source-hash differences do not prove substantive novelty.
Static passes do not imply numerical correctness or performance improvement.
No generated code is imported, executed, benchmarked, ranked or approved by
this search module. The paused human-in-the-loop steps remain mandatory.
Paired benchmark results are not yet automatically ingested as rewards.
