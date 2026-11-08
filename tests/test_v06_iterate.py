"""Feedback iteration tests. No real Ollama, Docker, GPU, or candidate import."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from autokernel.__main__ import run
from autokernel.approval import approve, revoke
from autokernel.iterate import FeedbackError, load_parent, make_prompt, main, prepare
from autokernel.records import append_jsonl


SOURCE = '''import torch
import triton
import triton.language as tl

@triton.jit
def poly_kernel(x, y, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    value = tl.load(x + i, mask=i < n, other=0)
    tl.store(y + i, value*value + 2*value + 1, mask=i < n)

def candidate(x):
    y = torch.empty_like(x)
    if x.numel():
        poly_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), 1024)
    return y
'''

# A changed launch configuration: still structurally valid, not claimed faster.
REVISED_SOURCE = SOURCE.replace(
    "kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), 1024)",
    "kernel[(triton.cdiv(x.numel(), 512),)](x, y, x.numel(), 512)",
)
assert REVISED_SOURCE != SOURCE


class IterateTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        args = SimpleNamespace(runs_dir=self.root / 'source_runs', model='qwen-original', timeout=1,
                               seed=None, max_attempts=1, benchmark_trusted_fixture=False)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run(args, Mock(return_value=SOURCE)), 0)
        self.parent, = args.runs_dir.iterdir()
        self.entry = json.loads((self.parent / 'candidates.jsonl').read_text().splitlines()[-1])
        self.digest = self.entry['source_sha256']

    def approve(self):
        approve(self.parent, expected_sha256=self.digest, reviewed=True)

    def evaluated(self, **updates):
        record = {
            'schema_version': 1,
            'record_type': 'reviewed_container_candidate_evaluation',
            'timestamp': '2026-11-07T21:12:00+00:00',
            'run_id': self.parent.name,
            'task_id': 'elementwise_polynomial_001',
            'source_kind': 'model_generated',
            'source_sha256': self.digest,
            'candidate_evaluated': True,
            'status': 'evaluated',
            'correctness': {'passed': True, 'tests_passed': 10},
            'benchmarks': [
                {'input_size': n, 'median_us': {'compiled': 2.0, 'candidate': 4.0},
                 'speedup_vs_compiled': 0.5}
                for n in (100_000, 1_000_000, 4_000_000, 16_000_000)
            ],
            'training_eligible': False,
        }
        record.update(updates)
        append_jsonl(self.parent / 'experiment_records.jsonl', record)
        return record

    def test_successful_feedback_generates_new_snapshot_and_lineage(self):
        self.approve()
        self.evaluated()
        request = Mock(return_value=REVISED_SOURCE)
        args = [str(self.parent), '--runs-dir', str(self.root / 'new_runs'), '--max-attempts', '1']
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(args, request=request), 0)
        request.assert_called_once()
        self.assertIn('0.5000x', request.call_args.args[0])
        self.assertIn('PREVIOUS CANDIDATE SOURCE', request.call_args.args[0])
        child, = (self.root / 'new_runs').iterdir()
        lineage = json.loads((child / 'lineage.json').read_text())
        self.assertEqual(lineage['parent_sha256'], self.digest)
        self.assertEqual(lineage['parent_run_id'], self.parent.name)
        self.assertEqual(lineage['parent_evaluation_status'], 'evaluated')
        record, = [json.loads(line) for line in (child / 'candidates.jsonl').read_text().splitlines()]
        self.assertEqual(record['source_kind'], 'model_generated')
        self.assertEqual(record['parent_sha256'], self.digest)
        self.assertEqual(record['execution']['status'], 'not_run')
        self.assertFalse(record['training_eligible'])
        self.assertFalse((child / 'review_approval.json').exists())
        self.assertFalse((child / 'experiment_records.jsonl').exists())
        self.assertIn('0.5000x', (child / 'attempt-001.prompt.txt').read_text())


    def test_duplicate_parent_is_rejected_then_repaired(self):
        self.approve()
        self.evaluated()
        request = Mock(side_effect=[SOURCE, REVISED_SOURCE])
        with contextlib.redirect_stdout(io.StringIO()):
            code = main([str(self.parent), '--runs-dir', str(self.root / 'new_runs'),
                         '--max-attempts', '2'], request=request)
        self.assertEqual(code, 0)
        self.assertEqual(request.call_count, 2)
        self.assertIn('RETRY REQUIRED', request.call_args_list[1].args[0])
        self.assertIn('byte-for-byte identical', request.call_args_list[1].args[0])
        child, = (self.root / 'new_runs').iterdir()
        snapshots = sorted(child.glob('attempt-*.py'))
        self.assertEqual([p.read_text() for p in snapshots], [SOURCE, REVISED_SOURCE])
        candidates = [json.loads(line) for line in (child / 'candidates.jsonl').read_text().splitlines()]
        self.assertEqual(candidates[0]['static_validation']['status'], 'passed')
        self.assertEqual(candidates[0]['novelty_check']['status'], 'duplicate_parent')
        self.assertEqual(candidates[1]['novelty_check']['status'], 'new')
        requested = json.loads((child / 'evaluation_request.json').read_text())
        self.assertEqual(requested['attempt'], 2)
        self.assertEqual(requested['source_sha256'], candidates[1]['source_sha256'])
        self.assertNotEqual(requested['source_sha256'], self.digest)
        events = [json.loads(line) for line in (child / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(len([e for e in events if e['event'] == 'optimization_rejected']), 1)
        self.assertEqual(len([e for e in events if e['event'] == 'evaluation_pending']), 1)
        self.assertFalse((child / 'review_approval.json').exists())

    def test_repeated_duplicate_exhausts_without_evaluation_request(self):
        self.approve()
        self.evaluated()
        request = Mock(return_value=SOURCE)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main([str(self.parent), '--runs-dir', str(self.root / 'new_runs'),
                         '--max-attempts', '3'], request=request)
        self.assertEqual(code, 1)
        self.assertEqual(request.call_count, 3)
        child, = (self.root / 'new_runs').iterdir()
        self.assertFalse((child / 'evaluation_request.json').exists())
        self.assertEqual(len(list(child.glob('attempt-*.py'))), 3)
        entries = [json.loads(line) for line in (child / 'candidates.jsonl').read_text().splitlines()]
        self.assertTrue(all(e['novelty_check']['status'] == 'duplicate_parent' for e in entries))
        self.assertTrue(all(e['static_validation']['status'] == 'passed' for e in entries))

    def test_incorrect_candidate_supplies_failure_feedback_without_benchmarks(self):
        self.approve()
        self.evaluated(status='correctness_failed',
                       correctness={'passed': False, 'tests_passed': 2,
                                    'failed_case': 'random_17', 'error': 'AssertionError: mismatch'},
                       benchmarks=[])
        prompt, lineage = prepare(self.parent)
        self.assertIn('Fix the failure', prompt)
        self.assertIn('random_17', prompt)
        self.assertNotIn('GPU timings use', prompt)
        self.assertEqual(lineage['parent_evaluation_status'], 'correctness_failed')


    def test_runtime_exception_stage_is_in_feedback(self):
        self.approve()
        self.evaluated(status='correctness_failed',
                       correctness={'passed': False, 'tests_passed': 1,
                                    'failed_case': 'random_17',
                                    'failure_stage': 'candidate_execution',
                                    'error': 'CompilationError: unsupported operation'},
                       benchmarks=[])
        prompt, lineage = prepare(self.parent)
        self.assertIn('candidate_execution', prompt)
        self.assertIn('CompilationError', prompt)
        self.assertEqual(lineage['parent_evaluation_status'], 'correctness_failed')

    def test_import_failure_without_evaluation_attempt_is_rejected(self):
        self.approve()
        self.evaluated(status='candidate_load_failed', candidate_evaluated=False,
                       evaluation_attempted=False,
                       correctness={'passed': False, 'tests_passed': 0,
                                    'failed_case': 'candidate_import',
                                    'failure_stage': 'candidate_import',
                                    'error': 'NameError: undefined symbol'},
                       benchmarks=[])
        with self.assertRaisesRegex(FeedbackError, 'No real'):
            prepare(self.parent)

    def test_opt_in_extraction_reaches_child_controller(self):
        self.approve()
        self.evaluated()
        request = Mock(return_value=REVISED_SOURCE)
        with contextlib.redirect_stdout(io.StringIO()):
            code = main([str(self.parent), '--extract-single-code-block',
                         '--max-attempts', '1',
                         '--runs-dir', str(self.root / 'new_runs')], request=request)
        self.assertEqual(code, 0)
        child, = (self.root / 'new_runs').iterdir()
        candidate = json.loads((child / 'candidates.jsonl').read_text().splitlines()[0])
        self.assertEqual(candidate['source_extraction'], 'single_python_fence_v1')

    def test_requires_actual_parent_approval(self):
        self.evaluated()
        with self.assertRaisesRegex(ValueError, 'review_approval'):
            prepare(self.parent)

    def test_refuses_tampered_parent(self):
        self.approve()
        self.evaluated()
        (self.parent / 'attempt-001.py').write_text(SOURCE + '\n# modified')
        with self.assertRaisesRegex(ValueError, 'changed'):
            prepare(self.parent)

    def test_refuses_revoked_review(self):
        self.approve()
        self.evaluated()
        revoke(self.parent)
        with self.assertRaisesRegex(ValueError, 'revoked'):
            prepare(self.parent)

    def test_refuses_trusted_fixture_results(self):
        self.approve()
        self.evaluated(record_type='trusted_fixture_evaluation', source_kind='trusted_fixture')
        with self.assertRaisesRegex(FeedbackError, 'No real'):
            prepare(self.parent)

    def test_refuses_mismatched_hash_in_evaluation_record(self):
        self.approve()
        self.evaluated(source_sha256='0'*64)
        with self.assertRaisesRegex(FeedbackError, 'No real'):
            prepare(self.parent)

    def test_rejects_bad_speedup_data(self):
        self.approve()
        record = self.evaluated()
        bad = list(record['benchmarks'])
        bad[1] = dict(bad[1], speedup_vs_compiled=42.0)
        self.evaluated(benchmarks=bad)
        with self.assertRaisesRegex(FeedbackError, 'Inconsistent'):
            prepare(self.parent)

    def test_rejects_missing_benchmark_sizes(self):
        self.approve()
        self.evaluated(benchmarks=[])
        with self.assertRaisesRegex(FeedbackError, 'four input'):
            prepare(self.parent)

    def test_prompt_only_never_calls_model_or_creates_run(self):
        self.approve()
        self.evaluated()
        model = Mock(side_effect=AssertionError('must not call Ollama'))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main([str(self.parent), '--prompt-only', '--runs-dir', str(self.root / 'new_runs')], request=model)
        self.assertEqual(code, 0)
        self.assertIn('0.5000x', output.getvalue())
        self.assertFalse((self.root / 'new_runs').exists())
        model.assert_not_called()

    def test_static_repair_retains_evaluation_context(self):
        self.approve()
        self.evaluated()
        request = Mock(side_effect=['invalid(', REVISED_SOURCE])
        with contextlib.redirect_stdout(io.StringIO()):
            code = main([str(self.parent), '--max-attempts', '2',
                         '--runs-dir', str(self.root / 'new_runs')], request=request)
        self.assertEqual(code, 0)
        self.assertEqual(request.call_count, 2)
        self.assertIn('0.5000x', request.call_args_list[0].args[0])
        self.assertIn('0.5000x', request.call_args_list[1].args[0])
        self.assertIn('Diagnostics:', request.call_args_list[1].args[0])
        child, = (self.root / 'new_runs').iterdir()
        self.assertFalse((child / 'review_approval.json').exists())


if __name__ == '__main__':
    unittest.main()
