#!/usr/bin/env python3
"""PY//NOVA RL-GPU-001: hash-bound all-candidate Docker correctness benchmark.

This is an experimental GPU-evaluation harness, NOT an audited security sandbox.
Review the exact generated source before authorizing execution. Docker GPU
passthrough shares the host kernel/GPU driver. No learned-policy update here.

Run on WSL with an already available CUDA-enabled local Docker image.
By default, perform a read-only preflight; --execute and --acknowledge-gpu-risk
are required to launch candidate code. Immutable original inputs are untouched.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter

VERSION = 'pynova_rl_gpu_001_v2'
RESULT_PREFIX = 'PYNOVA_WORKER_RESULT_JSON='
VALID_HASH = re.compile(r'^[0-9a-f]{64}$')
ALLOWED_MODULES = {
    'torch', 'triton', 'math', 'typing', 'functools', 'itertools',
    'collections', 'operator', 'numpy', '__future__',
}
FORBIDDEN_CALLS = {
    'open', 'exec', 'eval', 'compile', '__import__', 'input',
    'torch.load', 'torch.save', 'torch.hub.load', 'torch.jit.load',
    'torch.ops.load_library', 'torch.utils.cpp_extension.load',
    'torch.utils.cpp_extension.load_inline', 'os.system',
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def unique_write(path: Path, obj):
    with path.open('x', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=False,
                  allow_nan=False)
        fh.write('\n')


def save_status(path: Path, obj):
    # Atomic replacement of *our own* latest-status file only; never source evidence.
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write('\n')
    os.replace(tmp, path)


def code_options(response):
    if not isinstance(response, str):
        return []
    variants = [response, response.strip(), response.strip() + '\n']
    s = response.replace('\r\n', '\n').replace('\r', '\n')
    variants.extend((s, s.strip(), s.strip() + '\n'))
    fenced = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)\n?```', s, re.I | re.S)
    if len(fenced) == 1:
        variants.extend((fenced[0], fenced[0].strip(), fenced[0].strip() + '\n'))
    # Some model responses include an introductory paragraph before code.
    for match in list(re.finditer(r'(?m)^(?:from __future__|import torch|from torch|import triton|from triton|class ModelNew)\b', s))[:4]:
        part = s[match.start():]
        variants.extend((part, part.strip(), part.strip() + '\n'))
    all_variants = []
    seen = set()
    for s in variants:
        if s not in seen:
            all_variants.append(s)
            seen.add(s)
    return all_variants


def choose_source(response, csv_sha, static):
    """Require exact hash match to the independently reviewed candidate."""
    expected = csv_sha
    if not VALID_HASH.fullmatch(expected):
        return None, 'invalid_review_source_sha256', {}
    options = code_options(response)
    hashes = {sha(s.encode('utf-8')): s for s in options}
    source = hashes.get(expected)
    details = {
        'review_hash': expected,
        'static_code_sha256': static.get('code_sha256'),
        'static_code_text_sha256': static.get('code_text_sha256'),
        'possible_extraction_hashes': list(hashes)[:16],
        'exact_review_sha_match': source is not None,
    }
    if source is None:
        return None, 'source_extraction_review_hash_mismatch', details
    return source, None, details


def call_name(fn):
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        base = call_name(fn.value)
        return base + '.' + fn.attr if base else fn.attr
    return ''


def static_policy(code):
    """Conservative safety triage. NOT proof a candidate is safe."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as e:
        return f'python_ast_parse_failed:{type(e).__name__}'
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelNew']
    if len(classes) != 1:
        return 'missing_or_duplicate_ModelNew_class'
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == 'forward'
               for n in classes[0].body):
        return 'missing_ModelNew_forward'
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                if root not in ALLOWED_MODULES or 'cpp_extension' in alias.name:
                    return f'prohibited_import:{alias.name}'
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            if node.level or mod.split('.')[0] not in ALLOWED_MODULES or 'cpp_extension' in mod:
                return f'prohibited_import_from:{mod}'
        elif isinstance(node, ast.Call):
            name = call_name(node.func)
            if name in FORBIDDEN_CALLS or name.startswith(('subprocess.', 'socket.', 'os.',
                                                           'pathlib.', 'shutil.', 'importlib.')):
                return f'prohibited_call:{name}'
    # Top-level effectful statements run during module import, before testing.
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.Pass)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            # Allow simple symbolic configuration, disallow top-level calls.
            if any(isinstance(child, (ast.Call, ast.Await, ast.Yield)) for child in ast.walk(node)):
                return 'top_level_executable_assignment'
            continue
        return 'top_level_executable_statement'
    return None



def reference_policy(code):
    """Lightweight inert preflight for downloaded PyTorch task sources."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as e:
        return f'reference_ast_parse_failed:{type(e).__name__}'
    names = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    if not {'Model', 'get_inputs', 'get_init_inputs'} <= names:
        return 'reference_missing_required_interface'
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] not in ALLOWED_MODULES or 'cpp_extension' in alias.name:
                    return 'reference_prohibited_import:' + alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            if node.level or mod.split('.')[0] not in ALLOWED_MODULES or 'cpp_extension' in mod:
                return 'reference_prohibited_import_from:' + mod
        elif isinstance(node, ast.Call):
            name = call_name(node.func)
            if name in FORBIDDEN_CALLS or name.startswith(('subprocess.', 'socket.', 'os.', 'pathlib.', 'shutil.')):
                return 'reference_prohibited_call:' + name
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.Pass)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            if any(isinstance(child, (ast.Call, ast.Await, ast.Yield)) for child in ast.walk(node)):
                return 'reference_top_level_executable_assignment'
            continue
        return 'reference_top_level_executable_statement'
    return None


def prepare_batch(run: Path, csv_path: Path, expected_count=150):
    manifest_file, tasks_file = run / 'manifest.json', run / 'tasks.jsonl'
    assert manifest_file.is_file() and tasks_file.is_file(), 'Missing generation manifest/tasks'
    manifest = read_json(manifest_file)
    # The generation manifest records the *planned* full rollout budget. This
    # experiment evaluates the 150 actually materialized/reviewed candidates,
    # which may be a deliberately limited pilot of a larger planned rollout.
    declared_budget = manifest.get('candidate_count')
    if type(declared_budget) is not int or declared_budget < expected_count:
        raise ValueError(
            'Generation manifest candidate_count must be an integer >= '
            f'{expected_count}; got {declared_budget!r}'
        )
    for subdir in ('responses', 'static'):
        folder = run / subdir
        if not folder.is_dir():
            raise ValueError(f'Missing generation artifact directory: {folder}')
        artifact_ids = {p.stem for p in folder.glob('*.json') if p.is_file()}
        if len(artifact_ids) != expected_count:
            raise ValueError(
                f'{subdir} contains {len(artifact_ids)} JSON files, '
                f'expected exactly {expected_count}'
            )
    if manifest.get('tasks_sha256') != file_sha(tasks_file):
        raise ValueError('Generation task SHA256 does not match tasks.jsonl')
    with tasks_file.open(encoding='utf-8') as fh:
        tasks = {}
        for line in fh:
            if not line.strip():
                continue
            t = json.loads(line)
            tid = str(t['task_id'])
            if tid in tasks:
                raise ValueError('Duplicate task ID ' + tid)
            if sha(t['reference_source'].encode()) != t['reference_sha256']:
                raise ValueError('Reference hash mismatch ' + tid)
            tasks[tid] = t
    with csv_path.open(newline='', encoding='utf-8-sig') as fh:
        reviews = list(csv.DictReader(fh))
    if len(reviews) != expected_count:
        raise ValueError('Review CSV row count mismatch')
    review_ids = {r['candidate_id'] for r in reviews}
    if len(review_ids) != expected_count:
        raise ValueError('Duplicate candidate IDs')
    for subdir in ('responses', 'static'):
        artifact_ids = {p.stem for p in (run / subdir).glob('*.json') if p.is_file()}
        if artifact_ids != review_ids:
            raise ValueError(
                f'{subdir} IDs do not match reviewed candidate IDs: '
                f'only_in_{subdir}={sorted(artifact_ids - review_ids)[:10]}, '
                f'only_in_reviews={sorted(review_ids - artifact_ids)[:10]}'
            )
    selections = []
    for row in sorted(reviews, key=lambda r: r['candidate_id']):
        cid = row['candidate_id']
        if not re.fullmatch(r'\d{6}', cid):
            raise ValueError(f'Invalid candidate ID {cid}')
        response_file = run / 'responses' / f'{cid}.json'
        static_file = run / 'static' / f'{cid}.json'
        if not response_file.is_file() or not static_file.is_file():
            raise ValueError('Missing response/static artifact: ' + cid)
        response = read_json(response_file)
        static = read_json(static_file)
        tid = str(response['task_id'])
        task = tasks.get(tid)
        if task is None or row['parent_task_id'] != task['parent_task_id']:
            raise ValueError(f'Parent task mismatch for {cid}')
        if str(static.get('task_id')) != tid:
            raise ValueError(f'Static task ID mismatch for {cid}')
        if static.get('reference_sha256') != task['reference_sha256']:
            raise ValueError(f'Static/reference hash mismatch for {cid}')
        if response.get('prompt_sha256') != task['prompt_sha256']:
            raise ValueError(f'Prompt hash mismatch for {cid}')
        raw = response.get('response')
        if not isinstance(raw, str) or sha(raw.encode()) != response.get('response_sha256'):
            raise ValueError(f'Original model response hash mismatch for {cid}')
        if static.get('response_sha256') != response['response_sha256']:
            raise ValueError(f'Static/response hash mismatch for {cid}')
        source, source_error, details = choose_source(raw, row['candidate_sha256'], static)
        policy_error = static_policy(source) if source is not None else None
        ref_policy_error = reference_policy(task['reference_source'])
        score_str = row.get('weighted_review_score_0_to_10', '')
        score = float(score_str) if score_str and score_str.strip() else None
        selections.append({
            'candidate_id': cid,
            'task_id': tid,
            'parent_task_id': task['parent_task_id'],
            'family': row['family'],
            'review_score': score,
            'review_risk': row['risk_triage'],
            'review_sha256': row['candidate_sha256'],
            'response_file_sha256': file_sha(response_file),
            'reference_sha256': task['reference_sha256'],
            'source_error': source_error,
            'policy_error': policy_error,
            'reference_policy_error': ref_policy_error,
            'hash_check': details,
            '_source': source,
            '_reference': task['reference_source'],
        })
    return manifest, selections


def docker_launch(record, image, script_path, timeout, output_log):
    with tempfile.TemporaryDirectory(prefix='pynova-rlgpu-') as tmp:
        tmpdir = Path(tmp)
        (tmpdir / 'candidate.py').write_text(record['_source'], encoding='utf-8')
        (tmpdir / 'reference.py').write_text(record['_reference'], encoding='utf-8')
        for p in tmpdir.iterdir():
            p.chmod(0o444)
        name = 'pynova-rlgpu-' + record['candidate_id'] + '-' + str(os.getpid())
        command = [
            'docker', 'run', '--rm', '--pull=never', '--name', name,
            '--gpus', 'all', '--network', 'none', '--read-only',
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
            '--pids-limit', '128', '--memory', '10g', '--cpus', '4',
            '--shm-size', '512m', '--init',
            '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=3g,mode=1777',
            '-e', 'HOME=/tmp', '-e', 'TMPDIR=/tmp',
            '-e', 'TRITON_CACHE_DIR=/tmp/triton-cache',
            '-e', 'TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-cache',
            '-e', 'XDG_CACHE_HOME=/tmp/cache',
            '--user', f'{os.getuid()}:{os.getgid()}',
            '--mount', f'type=bind,src={tmpdir},dst=/work/data,readonly',
            '--mount', f'type=bind,src={script_path},dst=/work/runner.py,readonly',
            '--workdir', '/tmp', '--entrypoint', 'python',
            image, '-I', '-B', '/work/runner.py', '--worker',
            '--task-id', record['task_id'], '--source-sha256', record['review_sha256'],
            '--reference-sha256', record['reference_sha256'],
        ]
        start = time.monotonic()
        try:
            with output_log.open('x', encoding='utf-8', errors='replace') as f:
                proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, bufsize=0)
                import threading
                too_large = threading.Event()
                done = threading.Event()
                total = [0]
                def drain():
                    try:
                        while True:
                            chunk = proc.stdout.read(8192)
                            if not chunk:
                                break
                            total[0] += len(chunk)
                            if total[0] <= 2_000_000:
                                f.write(chunk.decode('utf-8', errors='replace'))
                            else:
                                too_large.set()
                    finally:
                        done.set()
                thread = threading.Thread(target=drain, daemon=True)
                thread.start()
                timed_out = False
                while proc.poll() is None:
                    if too_large.is_set() or time.monotonic() - start > timeout:
                        timed_out = time.monotonic() - start > timeout
                        subprocess.run(['docker', 'rm', '-f', name],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       timeout=15, check=False)
                        if proc.poll() is None:
                            proc.kill()
                        break
                    time.sleep(0.15)
                proc.wait(timeout=20)
                thread.join(timeout=3)
                f.flush()
            if timed_out:
                return 'infrastructure_timeout_or_gpu_hang', None, proc.returncode
            if too_large.is_set():
                return 'output_limit_exceeded', None, proc.returncode
            raw = output_log.read_text(encoding='utf-8', errors='replace')
            matches = [x[len(RESULT_PREFIX):] for x in raw.splitlines()
                       if x.startswith(RESULT_PREFIX)]
            if len(matches) != 1:
                return 'missing_or_ambiguous_worker_result', None, proc.returncode
            result = json.loads(matches[0])
            if not isinstance(result, dict) or result.get('task_id') != record['task_id']:
                return 'worker_task_identity_mismatch', None, proc.returncode
            if result.get('source_sha256') != record['review_sha256'] or \
               result.get('reference_sha256') != record['reference_sha256']:
                return 'worker_source_identity_mismatch', None, proc.returncode
            if proc.returncode != 0:
                return 'worker_nonzero_exit', result, proc.returncode
            return None, result, proc.returncode
        except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError) as exc:
            return 'host_or_docker_launch_error:' + repr(exc)[:300], None, None


def run_batch(args):
    run = args.run.expanduser().resolve()
    reviews = args.reviews.expanduser().resolve()
    if not run.is_dir() or not reviews.is_file():
        raise ValueError('Missing run directory or review CSV')
    manifest, entries = prepare_batch(run, reviews, args.count)
    counters = Counter('ready' if not x['source_error'] and not x['policy_error'] and not x['reference_policy_error']
                       else (x['source_error'] or x['policy_error'] or x['reference_policy_error']) for x in entries)
    print('=== PY//NOVA RL-GPU-001 ===', flush=True)
    print('Planned generation budget:', manifest['candidate_count'],
          '(manifest; not necessarily generated)', flush=True)
    print('Actual reviewed candidates:', len(entries),
          'Tasks:', len(set(x['task_id'] for x in entries)), flush=True)
    print('Preflight outcome categories:', dict(counters), flush=True)
    print('Image:', args.image, flush=True)
    if not args.execute:
        print('PREFLIGHT ONLY. Supply --execute --acknowledge-gpu-risk to run.', flush=True)
        for x in entries:
            if x['source_error']:
                print('  UNMATCHED', x['candidate_id'], x['source_error'],
                      'static_code_text_sha256=', x['hash_check'].get('static_code_text_sha256'),
                      'review_sha256=', x['review_sha256'])
        return
    if not args.acknowledge_gpu_risk:
        raise ValueError('Execution requires explicit --acknowledge-gpu-risk')
    if not shutil.which('docker'):
        raise ValueError('docker command is unavailable')
    check = subprocess.run(['docker', 'image', 'inspect', args.image, '--format', '{{.Id}}'],
                           capture_output=True, text=True)
    if check.returncode or not re.fullmatch(r'sha256:[0-9a-f]{64}', check.stdout.strip()):
        raise ValueError('Docker image is unavailable or has invalid image ID')
    image_digest = check.stdout.strip()
    out = args.out.expanduser().resolve()
    if out.exists() and not args.resume:
        raise ValueError('Output exists; use --resume to continue, never overwrite prior results')
    out.mkdir(parents=True, exist_ok=True)
    records = out / 'records'
    logs = out / 'logs'
    records.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    identity = {
        'version': VERSION, 'candidate_count': args.count,
        'generation_manifest_planned_candidate_count': manifest['candidate_count'],
        'runner_script_sha256': file_sha(Path(__file__).resolve()),
        'generation_manifest_sha256': file_sha(run / 'manifest.json'),
        'tasks_sha256': file_sha(run / 'tasks.jsonl'),
        'review_csv_sha256': file_sha(reviews),
        'docker_image': args.image, 'docker_image_id': image_digest,
        'timeout_seconds': args.timeout, 'correctness_seeds': [104729, 130363, 155921],
        'correctness_status': 'pilot_not_certification',
        'score_filtering': False, 'model_training_performed': False,
        'training_eligible': False,
    }
    identity_path = out / 'identity.json'
    if identity_path.exists():
        if read_json(identity_path) != identity:
            raise ValueError('Cannot resume: source/config/image identities changed')
    else:
        unique_write(identity_path, identity)
    print('Output:', out, flush=True)
    print('Docker image digest:', image_digest, flush=True)
    # Validate the actual CUDA/PyTorch/Triton environment once before launching
    # any of the 150 untrusted implementations.
    if not (out / 'environment_probe.json').exists():
        probe = subprocess.run([
            'docker', 'run', '--rm', '--pull=never', '--gpus', 'all',
            '--network', 'none', '--read-only', '--cap-drop', 'ALL',
            '--security-opt', 'no-new-privileges:true',
            '--tmpfs', '/tmp:rw,exec,nosuid,nodev,size=512m,mode=1777',
            '--entrypoint', 'python', args.image, '-I', '-c',
            'import json,torch,triton; print(json.dumps({'
            '"torch":torch.__version__,"triton":triton.__version__,'
            '"cuda":torch.cuda.is_available(),'
            '"device":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))'
        ], capture_output=True, text=True, timeout=120)
        if probe.returncode != 0:
            raise RuntimeError('Docker GPU environment probe failed: ' +
                               (probe.stdout + probe.stderr)[-1200:])
        try:
            info = json.loads(probe.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as e:
            raise RuntimeError('Environment probe had invalid JSON') from e
        if not info.get('cuda'):
            raise RuntimeError('Docker GPU environment has no CUDA access')
        unique_write(out / 'environment_probe.json', info)
    print('Container environment:', read_json(out / 'environment_probe.json'), flush=True)
    for index, entry in enumerate(entries, 1):
        cid = entry['candidate_id']
        result_file = records / f'{cid}.json'
        if result_file.is_file():
            print(f'[{index:03d}/{len(entries)}] {cid}: recorded; skipping', flush=True)
            continue
        result = {k: v for k, v in entry.items() if not k.startswith('_')}
        result.update({'version': VERSION, 'docker_image_id': image_digest,
                       'evaluation_attempted': False, 'reward': None,
                       'local_gpu_correctness_verified': False,
                       'training_eligible': False})
        if entry['source_error']:
            result['status'] = entry['source_error']
        elif entry['policy_error'] or entry['reference_policy_error']:
            result['status'] = 'policy_blocked'
            result['policy_reason'] = entry['policy_error'] or entry['reference_policy_error']
        else:
            result['evaluation_attempted'] = True
            log_file = logs / f'{cid}.log'
            error, worker_result, returncode = docker_launch(
                entry, args.image, Path(__file__).resolve(), args.timeout, log_file)
            result['docker_returncode'] = returncode
            result['worker_result'] = worker_result
            result['status'] = error or worker_result.get('status', 'worker_unclassified')
            result['docker_log'] = str(log_file)
            if error is None and worker_result and worker_result.get('correctness_passed') is True:
                result['local_gpu_correctness_verified'] = True
        unique_write(result_file, result)
        print(f'[{index:03d}/{len(entries)}] {cid} [{entry["task_id"]}]: {result["status"]}',
              flush=True)
        tally = Counter(read_json(p)['status'] for p in records.glob('*.json'))
        save_status(out / 'progress.json', {'done': sum(tally.values()),
                 'expected': len(entries), 'status_counts': dict(tally)})
    print('COMPLETE:', read_json(out / 'progress.json'), flush=True)
    print('All outcomes are PILOT EVIDENCE, not automatically trusted RL rewards.', flush=True)


# Everything below runs INSIDE the restricted GPU Docker container.
def run_worker(args):
    import importlib.util
    import copy
    import math
    import random
    import torch
    import triton

    result = {'version': VERSION, 'task_id': args.task_id,
              'source_sha256': args.source_sha256,
              'reference_sha256': args.reference_sha256,
              'status': 'worker_failed', 'correctness_passed': False,
              'tests_passed': 0, 'tests_total': 0,
              'benchmark': None,
              'environment': {'torch': torch.__version__, 'triton': triton.__version__,
                              'cuda_available': torch.cuda.is_available(),
                              'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    def _load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError('invalid module spec')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def to_device(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().to('cuda')
        if isinstance(obj, tuple):
            return tuple(to_device(x) for x in obj)
        if isinstance(obj, list):
            return [to_device(x) for x in obj]
        if isinstance(obj, dict):
            return {k: to_device(v) for k, v in obj.items()}
        return copy.deepcopy(obj)

    def clone_tree(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().clone()
        if isinstance(obj, tuple):
            return tuple(clone_tree(x) for x in obj)
        if isinstance(obj, list):
            return [clone_tree(x) for x in obj]
        if isinstance(obj, dict):
            return {k: clone_tree(v) for k, v in obj.items()}
        return copy.deepcopy(obj)

    def assert_tree(actual, expected, path='output'):
        if isinstance(expected, torch.Tensor):
            if not isinstance(actual, torch.Tensor):
                raise AssertionError(path + ' must be tensor')
            if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.device != expected.device:
                raise AssertionError(path + ': shape/dtype/device mismatch: '
                                     + f'{tuple(actual.shape)}, {actual.dtype}, {actual.device} vs '
                                     + f'{tuple(expected.shape)}, {expected.dtype}, {expected.device}')
            torch.testing.assert_close(actual, expected, check_device=True,
                                       check_dtype=True, equal_nan=True)
        elif isinstance(expected, (list, tuple)):
            if not isinstance(actual, type(expected)) or len(actual) != len(expected):
                raise AssertionError(path + ': output sequence structure mismatch')
            for i, (a, b) in enumerate(zip(actual, expected)):
                assert_tree(a, b, path + f'[{i}]')
        elif isinstance(expected, dict):
            if not isinstance(actual, dict) or actual.keys() != expected.keys():
                raise AssertionError(path + ': output mapping mismatch')
            for k in expected:
                assert_tree(actual[k], expected[k], path + '.' + str(k))
        elif actual != expected:
            raise AssertionError(path + f': scalar mismatch {actual!r} vs {expected!r}')

    class ReferenceEvaluationError(RuntimeError):
        pass

    class CandidateEvaluationError(RuntimeError):
        pass

    def check_once(refmod, candmod, seed, perturb=False):
        torch.manual_seed(seed)
        random.seed(seed)
        init = refmod.get_init_inputs() if hasattr(refmod, 'get_init_inputs') else []
        if init is None:
            init = []
        if not isinstance(init, (list, tuple)):
            raise RuntimeError('unsupported reference init-input structure')
        torch.manual_seed(seed + 1)
        ref = refmod.Model(*to_device(init)).cuda().eval()
        torch.manual_seed(seed + 1)
        cand = candmod.ModelNew(*to_device(init)).cuda().eval()
        torch.manual_seed(seed + 2)
        inputs = refmod.get_inputs()
        if not isinstance(inputs, (tuple, list)):
            raise RuntimeError('get_inputs must return positional inputs')
        inputs = to_device(inputs)
        if perturb:
            def change(x):
                if isinstance(x, torch.Tensor) and torch.is_floating_point(x):
                    return x * 0.37 - 0.17
                if isinstance(x, (list, tuple)):
                    return type(x)(change(z) for z in x)
                if isinstance(x, dict):
                    return {k: change(v) for k, v in x.items()}
                return x
            inputs = change(inputs)
        ref_inputs, cand_inputs = clone_tree(inputs), clone_tree(inputs)
        with torch.inference_mode():
            try:
                expected = ref(*ref_inputs)
            except Exception as e:
                raise ReferenceEvaluationError(type(e).__name__ + ': ' + str(e)) from e
            try:
                actual = cand(*cand_inputs)
                torch.cuda.synchronize()
            except Exception as e:
                raise CandidateEvaluationError(type(e).__name__ + ': ' + str(e)) from e
            assert_tree(actual, expected)
            # Also verify input mutation behavior, where representable.
            assert_tree(cand_inputs, ref_inputs, path='input_mutation')
        return ref, cand, inputs

    def graph_bench(model, inputs):
        import triton.testing
        with torch.inference_mode():
            for _ in range(3):
                model(*inputs)
            torch.cuda.synchronize()
            # CUDA graphs remove Python launch overhead from tiny-kernel measurements.
            samples = []
            for _ in range(5):
                val = float(triton.testing.do_bench_cudagraph(lambda: model(*inputs), rep=30))
                if not math.isfinite(val) or val <= 0:
                    raise RuntimeError('invalid measured latency')
                samples.append(val * 1000.0)  # milliseconds -> microseconds
        return samples

    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable inside Docker')
        src = Path('/work/data/candidate.py')
        ref = Path('/work/data/reference.py')
        if sha(src.read_bytes()) != args.source_sha256 or sha(ref.read_bytes()) != args.reference_sha256:
            raise RuntimeError('staged source hash mismatch')
        try:
            refmod = _load(str(ref), 'trusted_pynova_reference')
        except Exception as e:
            result['status'] = 'reference_import_failed'
            raise
        try:
            candmod = _load(str(src), 'untrusted_pynova_candidate')
        except Exception:
            result['status'] = 'candidate_import_failed'
            raise
        result['status'] = 'correctness_failed'
        seeds = (104729, 130363, 155921)
        for seed in seeds:
            result['tests_total'] += 1
            refmodel, candmodel, sample_inputs = check_once(refmod, candmod, seed)
            result['tests_passed'] += 1
        result['tests_total'] += 1
        refmodel, candmodel, sample_inputs = check_once(refmod, candmod, 180181, perturb=True)
        result['tests_passed'] += 1
        result['correctness_passed'] = True
        result['status'] = 'correctness_verified_benchmark_failed'
        try:
            base = torch.compile(refmodel, backend='inductor', mode='default')
            with torch.inference_mode():
                target = refmodel(*clone_tree(sample_inputs))
                compiled_output = base(*clone_tree(sample_inputs))
                torch.cuda.synchronize()
                assert_tree(compiled_output, target, 'compiled_baseline')
            pairs = []
            for _ in range(3):
                # Alternate comparator order by block to reduce thermal/clock drift.
                pairs.append(('compiled', graph_bench(base, sample_inputs)))
                pairs.append(('candidate', graph_bench(candmodel, sample_inputs)))
            compiled = [x for name, samples in pairs if name == 'compiled' for x in samples]
            candidate = [x for name, samples in pairs if name == 'candidate' for x in samples]
            tc = statistics.median(compiled)
            tn = statistics.median(candidate)
            result['benchmark'] = {
                'method': 'triton.testing.do_bench_cudagraph',
                'unit': 'microseconds', 'paired_block_count': 3,
                'compiled_raw_us': compiled, 'candidate_raw_us': candidate,
                'compiled_median_us': tc, 'candidate_median_us': tn,
                'speedup_vs_torch_compile_point': tc / tn,
                'timing_confidence_bound_calculated': False,
                'independent_finalist_retest': False,
            }
            result['status'] = 'evaluated'
        except Exception as exc:
            result['benchmark_error'] = (type(exc).__name__ + ': ' + str(exc))[:1000]
    except BaseException as exc:
        err = (type(exc).__name__ + ': ' + str(exc))
        if isinstance(exc, ReferenceEvaluationError):
            result['status'] = 'reference_runtime_failed_unscored'
        elif 'out of memory' in err.lower() or 'cuda error: out of memory' in err.lower():
            result['status'] = 'resource_exhausted_unscored'
        result['error'] = err[:1000]
        result['traceback'] = traceback.format_exc(limit=4)[-2200:]
    # This marker must be unique; the host rejects ambiguous result records.
    print(RESULT_PREFIX + json.dumps(result, separators=(',', ':'), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--run', type=Path,
        default=Path.home() / 'pynova-training-runs/rl500-decoding-v2-pilot')
    parser.add_argument('--reviews', type=Path,
        default=Path('/mnt/c/Users/marle/Downloads/semantic_reviews_000001-000150_merged.csv'))
    parser.add_argument('--out', type=Path,
        default=Path.home() / 'pynova-training-runs/rl-gpu-001-full150')
    parser.add_argument('--image', default='pynova-gpu-validation:cc-v1')
    parser.add_argument('--count', type=int, default=150)
    parser.add_argument('--timeout', type=int, default=360)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--acknowledge-gpu-risk', action='store_true')
    parser.add_argument('--task-id', default='', help=argparse.SUPPRESS)
    parser.add_argument('--source-sha256', default='', help=argparse.SUPPRESS)
    parser.add_argument('--reference-sha256', default='', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return run_worker(args)
    if args.count != 150:
        raise ValueError('This experiment is predeclared for exactly 150 candidates')
    if not 60 <= args.timeout <= 1200:
        raise ValueError('Timeout must be within 60..1200 seconds')
    return run_batch(args)


if __name__ == '__main__':
    main()
