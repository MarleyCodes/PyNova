"""Read-only v0.8 experiment inventory and manually curated SFT exporter.

This module NEVER imports generated Python, invokes Ollama, or executes Docker.
It does NOT infer preference labels from noisy/provisional benchmark outcomes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

from .approval import ApprovalError, verify
from .container_runner import RunnerError, validate_evaluation_evidence
from .task_catalog import CATALOG_VERSION, BY_ID, EVALUATIONS, RESERVED_RL_HOLDOUT

DATASET_SCHEMA_VERSION = 1
SHA_RE = re.compile(r"[0-9a-f]{64}\Z")
RUN_RE = re.compile(r"run-[a-zA-Z0-9_-]+\Z")
SNAPSHOT_RE = re.compile(r"attempt-[0-9]{3}\.py\Z")
MAX_SOURCE_BYTES = 1_048_576
MAX_RECORD_BYTES = 8_388_608
MAX_CURATION_BYTES = 1_048_576


class DatasetError(ValueError):
    pass


def _jsonl(path: Path, limit=MAX_RECORD_BYTES):
    if path.is_symlink() or not path.is_file():
        return []
    with path.open('rb') as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise DatasetError(f"Input exceeds size limit: {path}")
    try:
        rows = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
    except (ValueError, UnicodeError) as exc:
        raise DatasetError(f"Malformed JSONL: {path}") from exc
    if not all(isinstance(row, dict) for row in rows):
        raise DatasetError(f"Non-object JSONL record: {path}")
    return rows


def _safe_source(run_dir: Path, row: dict):
    snapshot, expected = row.get('snapshot'), row.get('source_sha256')
    if (not isinstance(snapshot, str) or not SNAPSHOT_RE.fullmatch(snapshot)
            or not isinstance(expected, str) or not SHA_RE.fullmatch(expected)):
        raise DatasetError("Invalid snapshot name or SHA-256")
    path = run_dir / snapshot
    if path.is_symlink() or not path.is_file():
        raise DatasetError("Snapshot absent or symlink; refusing dataset import")
    with path.open('rb') as handle:
        raw = handle.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES or hashlib.sha256(raw).hexdigest() != expected:
        raise DatasetError("Candidate source missing, oversized, or hash mismatch")
    try:
        return raw.decode('utf-8')
    except UnicodeError as exc:
        raise DatasetError("Candidate source is not UTF-8") from exc


def _evaluated(record, entry, run_id):
    """Check sufficient identity/correctness/timing evidence for SFT review.

    This is NOT a cryptographic attestation of GPU computation. It checks the
    metadata written by the manually initiated container worker.
    """
    if not (record.get('record_type') == 'reviewed_container_candidate_evaluation'
            and record.get('run_id') == run_id
            and record.get('source_sha256') == entry.get('source_sha256')
            and record.get('task_id') == entry.get('task_id')
            and record.get('source_kind') == entry.get('source_kind')
            and record.get('candidate_evaluated') is True
            and record.get('status') == 'evaluated'
            and record.get('process_returncode') == 0):
        return False
    try:
        validate_evaluation_evidence(record, entry['task_id'], rel_tol=1e-5)
    except RunnerError:
        return False
    return True


def scan(runs_dir: Path):
    """Read candidate snapshots/records, without executing or changing any run."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir() or runs_dir.is_symlink():
        raise DatasetError(f"Run root missing or symlink: {runs_dir}")
    candidates, paired, warnings = [], [], []
    for run_dir in sorted(runs_dir.iterdir()):
        if run_dir.is_symlink() or not run_dir.is_dir() or not RUN_RE.fullmatch(run_dir.name):
            continue
        try:
            entries = _jsonl(run_dir / 'candidates.jsonl')
            evaluations = _jsonl(run_dir / 'experiment_records.jsonl')
        except DatasetError as exc:
            warnings.append(f"{run_dir.name}: {exc}")
            continue
        for entry in entries:
            if entry.get('record_type') != 'candidate':
                continue
            if entry.get('run_id') != run_dir.name:
                warnings.append(f"{run_dir.name}: candidate run_id mismatch")
                continue
            task = BY_ID.get(entry.get('task_id'))
            if task is None:
                warnings.append(f"{run_dir.name}: task not in catalog ({entry.get('task_id')})")
                continue
            try:
                source = _safe_source(run_dir, entry)
            except DatasetError as exc:
                warnings.append(f"{run_dir.name}: {exc}")
                continue
            matches = [ev for ev in evaluations if _evaluated(ev, entry, run_dir.name)]
            # Do not infer safety from a static pass or claim training eligibility.
            row = {
                'schema_version': DATASET_SCHEMA_VERSION,
                'record_type': 'candidate_inventory',
                'run_id': run_dir.name,
                'task_id': task.task_id,
                'family': task.family,
                'split': task.split,
                'catalog_version': CATALOG_VERSION,
                'snapshot': entry['snapshot'],
                'source_sha256': entry['source_sha256'],
                'source_kind': entry.get('source_kind'),
                'model': entry.get('model'),
                'static_validation': entry.get('static_validation', {}).get('status'),
                'verified_evaluation_count': len(matches),
                'configured_suite_passed': bool(matches),
                'performance_label': 'unpaired_descriptive_only' if matches else 'none',
                'training_eligible': False,
                'sft_requires_manual_curation': True,
            }
            candidates.append(row)
        for ev in evaluations:
            if ev.get('record_type') != 'paired_container_candidate_evaluation':
                continue
            paired.append({
                'schema_version': DATASET_SCHEMA_VERSION,
                'record_type': 'paired_evaluation_inventory',
                'task_id': ev.get('task_id'),
                'parent_run_id': ev.get('parent_run_id'),
                'parent_sha256': ev.get('parent_sha256'),
                'child_run_id': ev.get('child_run_id'),
                'child_sha256': ev.get('child_sha256'),
                'status': ev.get('status'),
                'comparison': ev.get('comparison', []),
                'optimization_verified': False,
                'preference_training_eligible': False,
                'reason': 'Paired results are provisional and lack independent replication/curation',
            })
    return candidates, paired, warnings


def _dump_jsonl(path: Path, rows):
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + '\n')


def _curation_decisions(path: Path):
    if path.is_symlink() or not path.is_file():
        raise DatasetError(f"Curation manifest missing or symlink: {path}")
    if path.stat().st_size > MAX_CURATION_BYTES:
        raise DatasetError("Curation manifest exceeds 1 MiB")
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise DatasetError("Invalid curation manifest") from exc
    if not isinstance(payload, dict) or payload.get('schema_version') != 1 or not isinstance(payload.get('decisions'), list):
        raise DatasetError("Curation manifest must have schema_version=1 and decisions list")
    seen = set()
    for d in payload['decisions']:
        if not isinstance(d, dict) or d.get('decision') != 'include_sft':
            raise DatasetError("Only explicit include_sft decisions supported")
        if not isinstance(d.get('run_id'), str) or not RUN_RE.fullmatch(d['run_id']):
            raise DatasetError("Invalid curation run_id")
        if not isinstance(d.get('sha256'), str) or not SHA_RE.fullmatch(d['sha256']):
            raise DatasetError("Invalid curation SHA-256")
        if not isinstance(d.get('reason'), str) or len(d['reason'].strip()) < 20:
            raise DatasetError("Curator must provide a meaningful reason (at least 20 characters)")
        key = (d['run_id'], d['sha256'])
        if key in seen:
            raise DatasetError("Duplicate curation decision")
        seen.add(key)
    return payload['decisions']



def canonical_sft_prompt(task):
    """One trusted prompt template; SFT inputs may not inject held-out data."""
    return (f"Implement the following PyTorch operation as a Triton GPU kernel. "
                  f"Return complete Python source with a candidate entrypoint.\n"
                  f"Task: {task.task_id}\nDescription: {task.description}\n"
                  f"Reference signature: {task.signature}\n"
                  f"Reference expression: {task.reference_expression}\n"
                  f"Input dtype: {task.dtype}\n"
                  f"Example input shapes (one tuple per argument): {task.input_cases}\n"
                  "Preserve shapes, dtypes, and numerical correctness.")


def export_curated(runs_dir: Path, inventory: list, manifest: Path):
    """Export SFT examples only with human curation and full evidence checks.

    No test/validation split is exported as training data. No preference pairs
    are ever automatically promoted from provisional paired comparisons.
    """
    decisions = _curation_decisions(Path(manifest))
    index = {(r['run_id'], r['source_sha256']): r for r in inventory}
    training = []
    for decision in decisions:
        key = (decision['run_id'], decision['sha256'])
        row = index.get(key)
        if row is not None and (row['split'] != 'train'
                                or row['task_id'] in RESERVED_RL_HOLDOUT):
            raise DatasetError(f"Cannot export held-out/reserved task for training: {key}")
        if row is None or not row['configured_suite_passed']:
            raise DatasetError(f"Decision lacks matching, evaluated source: {key}")
        run_dir = Path(runs_dir) / row['run_id']
        try:
            review = verify(run_dir)
        except (ApprovalError, OSError) as exc:
            raise DatasetError(f"Exact candidate approval missing, changed or revoked: {key}: {exc}") from exc
        if any(review.get(field) != row[field] for field in ('source_sha256', 'task_id', 'snapshot')):
            raise DatasetError("Approval identity mismatches curated source")
        # Re-read source and its bytes at time of export, not only scan time.
        entry = {'snapshot': row['snapshot'], 'source_sha256': row['source_sha256']}
        source = _safe_source(run_dir, entry)
        task = BY_ID[row['task_id']]
        prompt = canonical_sft_prompt(task)
        training.append({
            'schema_version': DATASET_SCHEMA_VERSION,
            'messages': [
                {'role': 'user', 'content': prompt},
                {'role': 'assistant', 'content': source},
            ],
            'metadata': {
                'task_id': task.task_id, 'split': 'train', 'catalog_version': CATALOG_VERSION,
                'holdout_excluded': True,
                'run_id': row['run_id'], 'source_sha256': row['source_sha256'],
                'source_kind': row['source_kind'], 'model': row['model'],
                'prompt_provenance': 'catalog_derived_not_original_generation_prompt',
                'suite_passed': True, 'performance_superiority_proven': False,
                'human_curation_reason': decision['reason'],
            }
        })
    return training


def build(runs_dir: Path, output_dir: Path, *, curation: Path | None = None):
    if Path(output_dir).is_symlink():
        raise DatasetError("Output directory cannot be a symlink")
    candidates, paired, warnings = scan(runs_dir)
    training = export_curated(runs_dir, candidates, curation) if curation else []
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = ('candidate_inventory.jsonl', 'paired_inventory.jsonl', 'sft_train.jsonl', 'summary.json')
    if any((output_dir / name).is_symlink() for name in outputs):
        raise DatasetError('Refusing to overwrite symlinked dataset output')
    _dump_jsonl(output_dir / 'candidate_inventory.jsonl', candidates)
    _dump_jsonl(output_dir / 'paired_inventory.jsonl', paired)
    # Always overwrite the SFT file, including an empty file without curation,
    # so a previous run cannot leave stale training labels behind.
    _dump_jsonl(output_dir / 'sft_train.jsonl', training)
    summary = {
        'schema_version': DATASET_SCHEMA_VERSION,
        'catalog_version': CATALOG_VERSION,
        'catalog_task_count': len(BY_ID),
        'candidate_count': len(candidates),
        'correctness_evaluated_count': sum(r['configured_suite_passed'] for r in candidates),
        'paired_record_count': len(paired),
        'sft_examples_exported': len(training),
        'preference_examples_exported': 0,
        'curation_manifest_used': bool(curation),
        'current_gpu_worker_task_count': len(EVALUATIONS),
        'warning_count': len(warnings),
        'warnings': warnings[:100],
        'note': 'Paired comparisons are provisional; neither ratings nor rewards are auto-labeled.',
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=Path('autokernel_runs'))
    parser.add_argument('--output-dir', type=Path, default=Path('datasets/v08'))
    parser.add_argument('--curation', type=Path, help='Human-curation manifest; without this only inventory is written')
    args = parser.parse_args(argv)
    try:
        summary = build(args.runs_dir, args.output_dir, curation=args.curation)
    except (DatasetError, OSError, ValueError) as exc:
        parser.exit(2, f"Dataset export refused: {exc}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
