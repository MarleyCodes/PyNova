"""Regression tests for the evaluation queue. No GPU or candidate code execution."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from autokernel.__main__ import run
from autokernel.records import candidate_record
from autokernel.static import validate


GOOD = '''import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + i, mask=i < n)
    tl.store(y + i, values * values + 2 * values + 1, mask=i < n)

def candidate(x):
    y = torch.empty_like(x)
    kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)
    return y
'''


class IntegrationTests(unittest.TestCase):
    def call_controller(self, source, *, seed=None, trusted=False):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seed_path = None
            if seed is not None:
                seed_path = root / 'seed.py'
                seed_path.write_text(seed, encoding='utf-8')
            args = SimpleNamespace(
                runs_dir=root / 'runs', model='test-ollama-model', timeout=1,
                seed=seed_path, max_attempts=1,
                benchmark_trusted_fixture=trusted,
            )
            request = Mock(return_value=source)
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(args, request)
            run_dir, = args.runs_dir.iterdir()
            payload = {
                'status': result,
                'model_call_count': request.call_count,
                'events': [json.loads(x) for x in (run_dir / 'events.jsonl').read_text().splitlines()],
                'candidates': [json.loads(x) for x in (run_dir / 'candidates.jsonl').read_text().splitlines()],
                'request': json.loads((run_dir / 'evaluation_request.json').read_text())
                if (run_dir / 'evaluation_request.json').exists() else None,
                'snapshot': (run_dir / 'attempt-001.py').read_text(),
            }
            return payload

    def test_static_pass_registers_inert_request_and_preserves_exact_hash(self):
        info = self.call_controller(GOOD)
        self.assertEqual(info['status'], 0)
        self.assertEqual(info['model_call_count'], 1)
        self.assertEqual(info['snapshot'], GOOD)
        attempt, = info['candidates']
        expected = hashlib.sha256(GOOD.encode()).hexdigest()
        self.assertEqual(attempt['source_sha256'], expected)
        self.assertEqual(attempt['source_kind'], 'model_generated')
        self.assertEqual(attempt['static_validation']['status'], 'passed')
        self.assertEqual(attempt['execution']['status'], 'not_run')
        self.assertEqual(attempt['correctness']['status'], 'not_tested')
        self.assertEqual(attempt['performance']['status'], 'not_measured')
        self.assertFalse(attempt['training_eligible'])
        self.assertEqual(info['request']['source_sha256'], expected)
        self.assertEqual(info['request']['status'], 'blocked_no_isolated_runner')
        self.assertEqual(info['request']['approval'], 'not_granted')
        self.assertFalse(info['request']['candidate_executed'])
        self.assertIn('evaluation_pending', [event['event'] for event in info['events']])

    def test_static_fail_does_not_create_evaluation_request(self):
        info = self.call_controller("raise RuntimeError('do not execute')\n")
        self.assertEqual(info['status'], 1)
        self.assertEqual(info['candidates'][0]['static_validation']['status'], 'failed')
        self.assertIsNone(info['request'])

    def test_seed_is_not_mislabeled_as_model_output(self):
        info = self.call_controller(None, seed=GOOD)
        self.assertEqual(info['status'], 0)
        self.assertEqual(info['model_call_count'], 0)
        self.assertEqual(info['candidates'][0]['source_kind'], 'seed')
        self.assertIsNone(info['candidates'][0]['model'])

    def test_trusted_fixture_flag_uses_fixed_adapter_not_snapshot(self):
        fake_result = {'status': 'evaluated', 'source_sha256': 'trusted-hash'}
        with patch('autokernel.trusted_adapter.run_trusted_fixture', return_value=fake_result) as fake:
            info = self.call_controller(GOOD, trusted=True)
        self.assertEqual(info['status'], 0)
        self.assertEqual(fake.call_count, 1)
        self.assertTrue(any(e['event'] == 'trusted_fixture_completed' for e in info['events']))
        self.assertEqual(info['candidates'][0]['execution']['status'], 'not_run')

    def test_trusted_adapter_provenance_never_claims_to_evaluate_qwen(self):
        from autokernel.trusted_adapter import run_trusted_fixture
        fixture_mod = ModuleType('evaluate_trusted')
        fixture_mod.candidate = lambda x: x
        fixture_mod.reference = lambda x: x
        evaluator_mod = ModuleType('evaluator')
        evaluator_mod.evaluate_trusted = Mock(return_value={
            'source_sha256': 'fixed-trusted-source-hash',
            'gpu': 'mock RTX', 'pytorch': 'mock', 'triton': 'mock',
            'correctness': {'passed': True, 'tests': 9},
            'benchmarks': [{'input_size': 100000, 'speedup': 1.03}],
        })
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {
            'evaluate_trusted': fixture_mod,
            'evaluator': evaluator_mod,
        }):
            run_dir = Path(directory)
            result = run_trusted_fixture(run_dir)
            self.assertEqual(result['record_type'], 'trusted_fixture_evaluation')
            self.assertEqual(result['source_kind'], 'trusted_fixture')
            self.assertFalse(result['model_generated'])
            self.assertFalse(result['model_candidate_evaluated'])
            self.assertEqual(result['status'], 'evaluated')
            self.assertFalse(result['training_eligible'])
            self.assertEqual(len((run_dir / 'experiment_records.jsonl').read_text().splitlines()), 1)
            kwargs = evaluator_mod.evaluate_trusted.call_args.kwargs
            self.assertTrue(str(kwargs['candidate_source_file']).endswith('evaluate_trusted.py'))


if __name__ == '__main__':
    unittest.main()
