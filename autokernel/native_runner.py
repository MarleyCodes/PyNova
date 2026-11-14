"""Exact-source approval, separate reference process, host comparison, bounded Docker."""
import argparse
import json
import math
import os
from pathlib import Path
import secrets
import tempfile

from .container_runner import _image_id, _run_bounded, IMAGE_ID
from .native_contracts import contract, canonical, compare, digest, validate_source, TASKS

SUPPORT = ("__init__.py", "native_contracts.py", "native_adapter.py", "_native_worker.py")
PREFIX = "AK_NATIVE_JSON="
# Raw per-worker logs are bounded to 1 MB by container_runner. Repacking
# up to eight independently checked logs as indented JSON can exceed 4 MiB.
# Keep this explicitly bounded; never read arbitrary-size evidence.
MAX_NATIVE_RESULT_BYTES = 32 * 1024 * 1024

def harness_hash():
    root = Path(__file__).parent
    # Include host controller too: approvals cannot silently survive evaluator edits.
    return digest(b"".join(name.encode()+b"\0"+(root/name).read_bytes()
                          for name in (*SUPPORT, "native_runner.py")))

def regular(path, limit=1048576):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing, symlinked or oversized file: "+str(path))
    return path.read_bytes()

def identity(run, task, image):
    if not IMAGE_ID.fullmatch(image):
        raise ValueError("Pinned Docker image ID required")
    source = regular(run/"candidate.py")
    validate_source(source.decode())
    return dict(version="native_review_v1", task=task, source_sha256=digest(source),
        contract_sha256=digest(canonical(contract(task))), harness_sha256=harness_hash(),
        image_id=image)

def approve(run, task, image, sha, reviewed):
    if reviewed is not True:
        raise ValueError("Personal exact-source review acknowledgement required")
    record = identity(run, task, image)
    if record["source_sha256"] != sha:
        raise ValueError("Review hash differs")
    if (run/"revoked").exists():
        raise ValueError("Revoked run; create a new run")
    with (run/"native_approval.json").open("x") as f:
        json.dump(record, f, indent=2)
    return record

def verify(run):
    if run.is_symlink() or (run/"revoked").exists():
        raise ValueError("Run is symlinked or revoked")
    record = json.loads(regular(run/"native_approval.json"))
    if record != identity(run, record["task"], record["image_id"]):
        raise ValueError("Source, contract or evaluator changed since approval")
    return record

def command(stage, approval, mode, name, benchmark=False):
    if mode not in ("candidate", "reference"):
        raise ValueError("Invalid mode")
    mounts = []
    for filename in SUPPORT:
        mounts += ["--mount", f"type=bind,src={stage/filename},dst=/work/autokernel/{filename},readonly"]
    if mode == "candidate":
        mounts += ["--mount", f"type=bind,src={stage/'candidate.py'},dst=/work/candidate.py,readonly"]
    return ["docker", "run", "--rm", "--pull=never", "--name", name,
        "--gpus", "all", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
        "--pids-limit", "256", "--memory", "10g", "--cpus", "4", "--shm-size", "512m",
        "--init", "--user", f"{os.getuid()}:{os.getgid()}",
        "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777",
        "-e", "HOME=/tmp", "-e", "TRITON_CACHE_DIR=/tmp/triton",
        "-e", "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
        "-e", f"AK_TASK={approval['task']}", "-e", f"AK_MODE={mode}",
        "-e", f"AK_BENCHMARK={int(benchmark)}", *mounts,
        "--workdir", "/tmp", "--entrypoint", "python", approval["image_id"],
        "-I", "-B", "/work/autokernel/_native_worker.py"]

def parse(output):
    lines = [line[len(PREFIX):] for line in output.splitlines() if line.startswith(PREFIX)]
    if len(lines) != 1:
        raise ValueError("Missing or duplicated worker payload")
    result = json.loads(lines[0], parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    if not isinstance(result, dict) or result.get("status") not in ("ok", "execution_failed"):
        raise ValueError("Invalid worker payload")
    return result

def performance(rounds, spec=None):
    sizes = (spec or {}).get("benchmark", {}).get("sizes")
    if sizes:
        import statistics
        by_size = {}
        for n in sizes:
            samples = {"candidate": [], "library": [], "torch_compile": []}
            per_round = []
            for pair in rounds:
                this_round = {}
                for key, mode in (("candidate", "candidate"), ("library", "reference"),
                                  ("torch_compile", "reference")):
                    row = pair[mode].get("timings", {}).get(str(n), {}).get(key, {})
                    values = row.get("samples_ms")
                    if (row.get("method") != spec["benchmark"].get("method")
                            or row.get("calls_per_replay") != spec["benchmark"].get("calls_per_replay")):
                        raise ValueError("Benchmark method or amortization count mismatch")
                    if (not isinstance(values, list) or len(values) != spec["benchmark"]["repeats"]
                            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values)):
                        raise ValueError("Incomplete or invalid per-size benchmark evidence")
                    samples[key].extend(values)
                    this_round[key] = statistics.median(values)
                per_round.append(this_round)
            medians = {key: statistics.median(values) for key, values in samples.items()}
            fixture = (next((c for c in spec["benchmark"].get("matrix_cases", ())
                             if c["n"] == n), None))
            by_size[str(n)] = dict(
                **({"input_shape": fixture["shape"], "k": fixture["k"]} if fixture else {}),
                median_ms=medians, samples_ms=samples, per_round_median_ms=per_round,
                speedup_vs_library=medians["library"]/medians["candidate"],
                speedup_vs_compile=medians["torch_compile"]/medians["candidate"],
                min_round_speedup_vs_compile=min(
                    row["torch_compile"]/row["candidate"] for row in per_round))
        # Promotion is deliberately a separate human curatorial decision.
        large_sizes = sizes[-2:]
        likely_speedup = all(
            by_size[str(n)]["min_round_speedup_vs_compile"] >= 1.10
            for n in large_sizes)
        return dict(by_size=by_size, large_size_10pct_speedup_consistent=likely_speedup,
                    training_eligible=False,
                    claim="RTX 5080 local CUDA-graph amortized timing only; not a generalized speedup claim")
    all_samples = {"candidate": [], "library": [], "torch_compile": []}
    for pair in rounds:
        for mode, keys in (("candidate", ("candidate",)), ("reference", ("library", "torch_compile"))):
            for key in keys:
                row = pair[mode].get("timings", {}).get(key, {})
                samples = row.get("samples_ms")
                if not isinstance(samples, list) or len(samples) != 20 or any(
                    type(x) not in (int,float) or not math.isfinite(x) or x <= 0 for x in samples):
                    raise ValueError("Incomplete or invalid benchmark samples")
                all_samples[key].extend(samples)
    import statistics
    medians = {key: statistics.median(values) for key, values in all_samples.items()}
    return dict(median_ms=medians, samples_ms=all_samples,
                speedup_vs_library=medians["library"]/medians["candidate"],
                speedup_vs_compile=medians["torch_compile"]/medians["candidate"],
                claim="reviewed local fixture timing; not hostile-code attestation")

def execute(run, acknowledged=False, timeout=300, benchmark=False, runner=_run_bounded):
    if acknowledged is not True:
        raise ValueError("Explicit GPU container risk acknowledgement required")
    if not math.isfinite(timeout) or not 10 <= timeout <= 900:
        raise ValueError("Timeout must be 10..900 seconds per container")
    approval = verify(run)
    if (run/"native_result.json").exists():
        raise ValueError("One evaluation per run; preserve failures and create a new run")
    spec = contract(approval["task"])
    if benchmark and spec["benchmark"].get("enabled") is False:
        raise ValueError("Task benchmark is disabled pending reviewed performance fixtures")
    evidence = dict(approval=approval, status="infrastructure_failure", correctness=False,
                    performance=None, rounds=[], training_eligible=False)
    with tempfile.TemporaryDirectory(prefix="ak-native-") as temp:
        stage = Path(temp)
        root = Path(__file__).parent
        for name in SUPPORT:
            (stage/name).write_bytes(regular(root/name))
        source = regular(run/"candidate.py")
        if digest(source) != approval["source_sha256"]:
            raise ValueError("Source changed while staging")
        (stage/"candidate.py").write_bytes(source)
        # Bind staged trusted files to the approval, not just the live paths.
        staged_hash = digest(b"".join(name.encode()+b"\0"+(stage/name).read_bytes()
            for name in SUPPORT)+b"native_runner.py\0"+regular(root/"native_runner.py"))
        if staged_hash != approval["harness_sha256"]:
            raise ValueError("Harness changed while staging")
        try:
            for round_index in range(1 + (spec["benchmark"]["rounds"] if benchmark else 0)):
                pair = {}
                modes = ("reference", "candidate") if round_index % 2 == 0 else ("candidate", "reference")
                for mode in modes:
                    if verify(run) != approval:
                        raise ValueError("Approval changed before launch")
                    name = "ak-native-"+secrets.token_hex(8)
                    rc, output, timed_out, exceeded = runner(
                        command(stage, approval, mode, name, round_index > 0), name, timeout)
                    logname = f"native-{round_index}-{mode}.log"
                    with (run/logname).open("x") as f:
                        f.write(output)
                    if timed_out or exceeded or rc != 0:
                        raise ValueError("timeout" if timed_out else "output_limit" if exceeded else "container_failure")
                    pair[mode] = parse(output)
                    pair[mode+"_log_sha256"] = digest(output.encode())
                evidence["rounds"].append(pair)
                if not compare(pair["candidate"], pair["reference"], spec):
                    evidence["status"] = ("reference_failure" if pair["reference"].get("status") != "ok"
                                          else "candidate_execution_failed" if pair["candidate"].get("status") != "ok"
                                          else "correctness_failed")
                    break
            else:
                if benchmark:
                    evidence["performance"] = performance(evidence["rounds"][1:], spec)
                evidence["status"] = "correctness_passed"
                evidence["correctness"] = True
        except (ValueError, OSError) as exc:
            evidence["failure"] = str(exc)
    with (run/"native_result.json").open("x") as f:
        json.dump(evidence, f, indent=2, allow_nan=False)
    return evidence

def audit(run, require_success=True):
    """Recompute from raw independent logs; never accept a boolean reward as evidence."""
    approval = verify(run)
    result = json.loads(regular(run/"native_result.json", MAX_NATIVE_RESULT_BYTES))
    allowed = ("correctness_passed",) if require_success else ("correctness_passed", "correctness_failed", "candidate_execution_failed")
    if result.get("approval") != approval or result.get("status") not in allowed:
        raise ValueError("No complete verified correctness evidence")
    rounds = result.get("rounds", [])
    if not 1 <= len(rounds) <= 4 or (result["status"] == "correctness_passed" and len(rounds) not in (1, 4)):
        raise ValueError("Incomplete evaluation rounds")
    spec = contract(approval["task"])
    for i, pair in enumerate(rounds):
        for mode in ("candidate", "reference"):
            raw = regular(run/f"native-{i}-{mode}.log")
            if digest(raw) != pair[mode+"_log_sha256"] or parse(raw.decode()) != pair[mode]:
                raise ValueError("Raw worker evidence mismatch")
        passed = compare(pair["candidate"], pair["reference"], spec)
        if not passed and (i != len(rounds)-1 or result["status"] == "correctness_passed"):
            raise ValueError("Independent numerical comparison failed")
    final = rounds[-1]
    status = ("correctness_passed" if passed else "reference_failure" if final["reference"].get("status") != "ok"
              else "candidate_execution_failed" if final["candidate"].get("status") != "ok" else "correctness_failed")
    if result["status"] != status or result.get("correctness") is not (status == "correctness_passed"):
        raise ValueError("Status does not match independent evidence")
    expected = performance(rounds[1:], spec) if len(rounds) == 4 and passed else None
    if result.get("performance") != expected:
        raise ValueError("Timing evidence mismatch")
    return result

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "approve", "evaluate", "audit"))
    p.add_argument("run", type=Path)
    p.add_argument("--task", choices=TASKS, default="polynomial")
    p.add_argument("--image-id")
    p.add_argument("--sha256")
    p.add_argument("--reviewed-exact-source", action="store_true")
    p.add_argument("--acknowledge-gpu-container-risk", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--timeout", type=float, default=300)
    a = p.parse_args(argv)
    if a.action == "inspect":
        result = identity(a.run, a.task, a.image_id or _image_id())
    elif a.action == "approve":
        result = approve(a.run, a.task, a.image_id or _image_id(), a.sha256, a.reviewed_exact_source)
    elif a.action == "evaluate":
        result = execute(a.run, a.acknowledge_gpu_container_risk, a.timeout, a.benchmark)
    else:
        result = audit(a.run)
    print(json.dumps(result, indent=2))
    return 0 if a.action != "evaluate" or result["status"] == "correctness_passed" else 1

if __name__ == "__main__":
    raise SystemExit(main())

