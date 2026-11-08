"""v0.8 tests — catalog, provenance, and fail-closed dataset export."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from autokernel.task_catalog import TASKS, BY_ID, get_task
from autokernel.dataset import DatasetError, build, scan, export_curated


@pytest.mark.parametrize('task', TASKS, ids=lambda t: t.task_id)
def test_all_20_trusted_references_cpu(task):
    import torch
    from autokernel.trusted_references import reference
    func = reference(task.task_id)
    for i, case in enumerate(task.input_cases):
        torch.manual_seed(42 + i)
        x = [torch.randn(shape, dtype=torch.float32) for shape in case]
        value = func(*x)
        assert isinstance(value, torch.Tensor)
        assert value.dtype == torch.float32
        assert torch.all(torch.isfinite(value))


def test_catalog_splits_and_worker_support():
    assert len(TASKS) == len(BY_ID) == 20
    assert {t.split for t in TASKS} == {'train', 'validation', 'test'}
    assert len([t for t in TASKS if t.split == 'train']) == 12
    assert len([t for t in TASKS if t.split == 'validation']) == 4
    assert len([t for t in TASKS if t.split == 'test']) == 4
    assert {t.family for t in TASKS if t.split == 'train'}.isdisjoint(
        {t.family for t in TASKS if t.split == 'test'})
    assert [t.task_id for t in TASKS if t.runner_supported] == [
        'elementwise_polynomial_001', 'elementwise_silu_002', 'elementwise_tanh_affine_003', 'elementwise_clamp_004',
        'reduction_sum_001', 'reduction_mean_002', 'reduction_max_003', 'reduction_variance_004',
        'normalization_softmax_001', 'normalization_logsoftmax_002',
        'normalization_layernorm_003', 'normalization_rmsnorm_004',
    ]
    assert get_task('elementwise_polynomial_001').reference_expression == 'return x*x + 2*x + 1'


def make_run(tmp_path: Path, task='elementwise_polynomial_001', *, evaluated=True, kind='model_generated'):
    root = tmp_path / 'autokernel_runs'
    run = root / 'run-abc123'
    run.mkdir(parents=True)
    source = 'import torch\n# Reviewed for dataset test\n'
    digest = hashlib.sha256(source.encode()).hexdigest()
    (run / 'attempt-001.py').write_text(source)
    entry = {
        'record_type': 'candidate', 'run_id': run.name, 'task_id': task,
        'snapshot': 'attempt-001.py', 'source_sha256': digest,
        'source_kind': kind, 'model': 'mock' if kind == 'model_generated' else None,
        'static_validation': {'status': 'passed'},
    }
    (run / 'candidates.jsonl').write_text(json.dumps(entry) + '\n')
    bench = []
    for size in (100_000, 1_000_000, 4_000_000, 16_000_000):
        bench.append({
            'input_size': size,
            'raw_timings_us': {'compiled': [2.0]*5, 'candidate': [1.0]*5},
            'median_us': {'compiled': 2.0, 'candidate': 1.0},
            'speedup_vs_compiled': 2.0,
        })
    evaluation = {
        'record_type': 'reviewed_container_candidate_evaluation',
        'run_id': run.name, 'task_id': task, 'source_sha256': digest,
        'source_kind': kind, 'candidate_evaluated': True,
        'status': 'evaluated' if evaluated else 'correctness_failed',
        'process_returncode': 0,
        'correctness': {'passed': evaluated, 'tests_passed': 10},
        'benchmarks': bench if evaluated else [],
        'training_eligible': False,
    }
    (run / 'experiment_records.jsonl').write_text(json.dumps(evaluation) + '\n')
    manifest = tmp_path / 'curation.json'
    manifest.write_text(json.dumps({'schema_version': 1, 'decisions': [
        {'run_id': run.name, 'sha256': digest, 'decision': 'include_sft',
         'reason': 'Source reviewed and numerical tests independently inspected'}
    ]}))
    return root, run, digest, manifest


def test_scan_only_marks_correctness_not_training(tmp_path):
    root, run, digest, _ = make_run(tmp_path)
    candidates, pairs, warnings = scan(root)
    assert not warnings
    assert len(candidates) == 1
    assert not pairs
    assert candidates[0]['configured_suite_passed'] is True
    assert candidates[0]['training_eligible'] is False
    assert candidates[0]['performance_label'] == 'unpaired_descriptive_only'


def test_build_creates_no_labels_without_curation(tmp_path):
    root, _, _, _ = make_run(tmp_path)
    output = tmp_path / 'datasets'
    summary = build(root, output)
    assert summary['candidate_count'] == 1
    assert summary['correctness_evaluated_count'] == 1
    assert summary['sft_examples_exported'] == 0
    assert summary['preference_examples_exported'] == 0
    assert (output / 'sft_train.jsonl').read_text() == ''
    assert len((output / 'candidate_inventory.jsonl').read_text().splitlines()) == 1


def test_curated_sft_export_requires_verified_review(tmp_path):
    root, run, digest, manifest = make_run(tmp_path)
    approval = {'source_sha256': digest, 'task_id': 'elementwise_polynomial_001',
                'snapshot': 'attempt-001.py'}
    with patch('autokernel.dataset.verify', return_value=approval):
        summary = build(root, tmp_path / 'out', curation=manifest)
    assert summary['sft_examples_exported'] == 1
    row = json.loads((tmp_path / 'out/sft_train.jsonl').read_text())
    assert row['messages'][1]['content'] == (run / 'attempt-001.py').read_text()
    assert row['metadata']['source_sha256'] == digest
    assert row['metadata']['performance_superiority_proven'] is False
    assert row['metadata']['prompt_provenance'].startswith('catalog_derived')


def test_reject_unreviewed_even_if_correct(tmp_path):
    root, _, _, manifest = make_run(tmp_path)
    with pytest.raises(DatasetError, match='approval'):
        build(root, tmp_path / 'out', curation=manifest)


def test_reject_revoked_review(tmp_path):
    from autokernel.approval import ApprovalError
    root, _, _, manifest = make_run(tmp_path)
    with patch('autokernel.dataset.verify', side_effect=ApprovalError('revoked')):
        with pytest.raises(DatasetError, match='revoked'):
            build(root, tmp_path / 'out', curation=manifest)


def test_reject_test_family_for_training(tmp_path):
    root, _, digest, manifest = make_run(tmp_path, task='matmul_basic_001')
    with patch('autokernel.dataset.verify', return_value={'source_sha256': digest}):
        with pytest.raises(DatasetError, match='held-out'):
            build(root, tmp_path / 'out', curation=manifest)


def test_reject_incorrect_source_for_training(tmp_path):
    root, _, digest, manifest = make_run(tmp_path, evaluated=False)
    with patch('autokernel.dataset.verify', return_value={'source_sha256': digest}):
        with pytest.raises(DatasetError, match='evaluated source'):
            build(root, tmp_path / 'out', curation=manifest)


def test_changed_snapshot_excluded(tmp_path):
    root, run, _, _ = make_run(tmp_path)
    (run / 'attempt-001.py').write_text('changed!')
    rows, _, warnings = scan(root)
    assert not rows
    assert any('hash mismatch' in w for w in warnings)


def test_symlinked_snapshot_excluded(tmp_path):
    root, run, _, _ = make_run(tmp_path)
    (run / 'attempt-001.py').unlink()
    target = tmp_path / 'source.py'
    target.write_text('import torch\n')
    (run / 'attempt-001.py').symlink_to(target)
    rows, _, warnings = scan(root)
    assert not rows
    assert any('symlink' in w for w in warnings)


def test_provisional_paired_never_auto_promoted(tmp_path):
    root, run, digest, _ = make_run(tmp_path)
    pair = {'record_type': 'paired_container_candidate_evaluation',
            'status': 'evaluated', 'task_id': 'elementwise_polynomial_001',
            'parent_run_id': 'run-parent', 'parent_sha256': 'a'*64,
            'child_run_id': run.name, 'child_sha256': digest,
            'comparison': [{'input_size': 4000000, 'outcome': 'provisionally_faster'}],
            'training_eligible': True, 'optimization_verified': True}
    with (run / 'experiment_records.jsonl').open('a') as f:
        f.write(json.dumps(pair)+'\n')
    _, pairs, _ = scan(root)
    assert len(pairs) == 1
    assert pairs[0]['optimization_verified'] is False
    assert pairs[0]['preference_training_eligible'] is False
    output = tmp_path / 'out'
    summary = build(root, output)
    assert summary['preference_examples_exported'] == 0


def test_mismatched_evaluation_identity_not_eligible(tmp_path):
    root, run, _, _ = make_run(tmp_path)
    p = run / 'experiment_records.jsonl'
    ev = json.loads(p.read_text())
    ev['source_sha256'] = '0'*64
    p.write_text(json.dumps(ev)+'\n')
    rows, _, _ = scan(root)
    assert len(rows) == 1 and not rows[0]['configured_suite_passed']


def test_curation_with_no_reason_fails(tmp_path):
    root, _, _, manifest = make_run(tmp_path)
    content = json.loads(manifest.read_text())
    content['decisions'][0]['reason'] = 'yes'
    manifest.write_text(json.dumps(content))
    with pytest.raises(DatasetError, match='meaningful reason'):
        build(root, tmp_path / 'out', curation=manifest)


def test_stale_sft_export_is_truncated_on_scan(tmp_path):
    root, _, _, _ = make_run(tmp_path)
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'sft_train.jsonl').write_text('{"stale": true}\n')
    build(root, out)
    assert (out / 'sft_train.jsonl').read_text() == ''


def test_output_symlink_refused(tmp_path):
    root, _, _, _ = make_run(tmp_path)
    out = tmp_path / 'out'
    out.mkdir()
    danger = tmp_path / 'destination.txt'
    danger.write_text('preserve')
    (out / 'sft_train.jsonl').symlink_to(danger)
    with pytest.raises(DatasetError, match='symlink'):
        build(root, out)
    assert danger.read_text() == 'preserve'


def test_silu_generation_uses_vector_contract():
    from autokernel.ollama import task_prompt
    from autokernel.task_catalog import SILU_TASK, EVALUATIONS
    prompt = task_prompt(SILU_TASK)
    assert "1-dimensional" in prompt
    assert "torch.sigmoid(x)" in prompt
    assert ("strided", (513,)) in EVALUATIONS[SILU_TASK].correctness_cases(BY_ID[SILU_TASK])
