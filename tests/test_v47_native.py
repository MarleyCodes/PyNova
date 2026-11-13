import copy
import json
from pathlib import Path
import pytest
from autokernel.native_contracts import contract, compare, digest, prompt, validate_source, repair_feedback
from autokernel.native_runner import approve, verify, execute, audit, command, parse, performance, PREFIX
from autokernel.drkernel import profile
from training.native_dataset import fingerprints, overlap, export

SOURCE = "class ModelNew:\n    def forward(self, x):\n        return x\n"
IMAGE = "sha256:"+"a"*64

def payload(task="polynomial"):
    return dict(status="ok", cases=[dict(shape=[c["n"]], dtype="torch."+c["dtype"],
        stride=[c["stride"]], input_unchanged=True, state_unchanged=True,
        values=[0.0]*c["n"]) for c in contract(task)["cases"]], timings={})

def setup_run(tmp_path):
    (tmp_path/"candidate.py").write_text(SOURCE)
    approve(tmp_path, "polynomial", IMAGE, digest(SOURCE.encode()), True)
    return tmp_path

def fake_runner(cmd, name, timeout):
    mode = "candidate" if "AK_MODE=candidate" in cmd else "reference"
    data = payload()
    if "AK_BENCHMARK=1" in cmd:
        keys = ("candidate",) if mode == "candidate" else ("library", "torch_compile")
        data["timings"] = {k:dict(samples_ms=[1.0]*20, median_ms=1.0) for k in keys}
    return 0, PREFIX+json.dumps(data)+"\n", False, False

def test_pin_preserves_training_checkpoint():
    assert profile()["revision"] == "990fe42cd4970686b50d9e84f25043270618ed7f"
    old = json.loads(Path("training/base_checkpoint.json").read_text())
    assert old["model"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert old["revision"] == "c03e6d358207e414f1eca0bb1891e29f1db0e242"

def test_native_source_not_candidate():
    validate_source(SOURCE)
    with pytest.raises(ValueError):
        validate_source("def candidate(x): return x")

@pytest.mark.parametrize("field,value", [
    ("shape",[999]), ("dtype","torch.int32"), ("stride",[3]),
    ("input_unchanged",False), ("state_unchanged",False), ("values",[float("nan")])])
def test_host_rejects_invalid_outputs(field,value):
    good = payload()
    bad = copy.deepcopy(good)
    bad["cases"][1][field] = value
    assert not compare(bad, good, contract("polynomial"))

def test_host_rejects_missing_cases():
    bad = payload(); bad["cases"].pop()
    assert not compare(bad, payload(), contract("polynomial"))

def test_source_edit_revokes(tmp_path):
    run = setup_run(tmp_path)
    (run/"candidate.py").write_text(SOURCE+"# changed\n")
    with pytest.raises(ValueError):
        verify(run)

def test_revoked_blocks(tmp_path):
    run = setup_run(tmp_path); (run/"revoked").touch()
    with pytest.raises(ValueError):
        verify(run)

def test_no_execution_without_ack(tmp_path):
    run = setup_run(tmp_path)
    with pytest.raises(ValueError):
        execute(run, runner=lambda *a: pytest.fail("launched"))

def test_reference_has_no_candidate_mount(tmp_path):
    record = approve_record = dict(task="polynomial", image_id=IMAGE)
    cmd = command(tmp_path, record, "reference", "ak-native-test")
    assert not any("candidate.py" in str(x) for x in cmd)
    for flag in ("--read-only", "--cap-drop", "--network", "--pids-limit"):
        assert flag in cmd

@pytest.mark.parametrize("benchmark", [False, True])
def test_complete_evidence_and_tamper(tmp_path, benchmark):
    run = setup_run(tmp_path)
    result = execute(run, True, benchmark=benchmark, runner=fake_runner)
    assert result["correctness"] is True
    assert audit(run) == result
    with pytest.raises(ValueError):
        execute(run, True, runner=fake_runner)
    log = run/"native-0-reference.log"
    log.write_text(log.read_text()+"changed")
    with pytest.raises(ValueError):
        audit(run)

def test_failure_never_benchmarks(tmp_path):
    run = setup_run(tmp_path)
    calls = []
    def wrong(cmd, name, timeout):
        calls.append(cmd)
        rc, out, t, e = fake_runner(cmd, name, timeout)
        if "AK_MODE=candidate" in cmd:
            data = payload(); data["cases"][1]["values"] = [99.]
            out = PREFIX+json.dumps(data)
        return rc, out, t, e
    result = execute(run, True, benchmark=True, runner=wrong)
    assert result["status"] == "correctness_failed"
    assert len(calls) == 2
    assert result["performance"] is None
    assert audit(run, require_success=False) == result
    with pytest.raises(ValueError):
        audit(run)

@pytest.mark.parametrize("result", [(1,"",False,False), (0,"",True,False), (0,"",False,True)])
def test_infrastructure_abstains(tmp_path,result):
    run = setup_run(tmp_path)
    answer = execute(run, True, runner=lambda *args: result)
    assert answer["status"] == "infrastructure_failure"
    assert answer["correctness"] is False

def test_duplicate_payload_refused():
    with pytest.raises(ValueError):
        parse((PREFIX+'{"status":"ok"}\n')*2)

def test_no_static_reward_proof():
    assert not compare({"reward":1,"status":"ok"}, payload(), contract("polynomial"))

def test_alpha_overlap_and_target_leak():
    a = "def calc(x):\n    return x + 1"
    b = "def other(y):\n    # comment\n    return y+1"
    assert fingerprints(a) & fingerprints(b)
    rows = [
        dict(id="a", source="local", split="train", task_group_id="a", reference=a),
        dict(id="b", source="local", split="validation", task_group_id="b", solution=b),
        dict(id="c", source="local", split="train", task_group_id="a", reference="z=3"),
    ]
    reasons, matches, _ = overlap(rows)
    assert set(reasons) == {0,1,2}
    assert len(matches) == 1

def test_upstream_never_eligible():
    rows=[dict(id="a",source="drkernel_coldstart",split="train",task_group_id="a",reference="x=1")]
    assert overlap(rows)[0][0] == ["upstream_overlap_or_upstream_only"]

def test_export_requires_inventory(tmp_path):
    inv=tmp_path/"inventory.jsonl"; inv.write_text("")
    with pytest.raises(ValueError):
        export(inv, [], tmp_path/"out")

def test_adapter_preserves_constructor_state_inputs():
    torch=pytest.importorskip("torch")
    from autokernel.native_adapter import instantiate
    class Ref(torch.nn.Module):
        def __init__(self, scale, *, offset):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.tensor(scale))
            self.register_buffer("bias", torch.tensor(offset))
            self.register_buffer("scratch", torch.tensor(7.), persistent=False)
        def forward(self,x):
            return x*self.weight+self.bias
    ref=Ref(1.,offset=2.)
    ref.weight.data.fill_(3.)
    ref.scratch.fill_(19.)
    model=instantiate(Ref,ref,[1.],{"offset":2.},"cpu",torch.float32)
    x=torch.arange(10.)[::2]
    assert x.stride() == (2,)
    torch.testing.assert_close(model(x),ref(x))
    assert dict(model.named_parameters()).keys()=={"weight"}
    assert dict(model.named_buffers()).keys()=={"bias", "scratch"}
    assert model.scratch.item() == 19.
    class Dropped(Ref):
        def __init__(self, scale, *, offset):
            super().__init__(scale,offset=offset)
            del self.bias
    with pytest.raises(RuntimeError):
        instantiate(Dropped,ref,[1.],{"offset":2.},"cpu",torch.float32)

def inventory_file(tmp_path, extra=None):
    ref = prompt("polynomial").split("```python\n", 1)[1].split("\n```", 1)[0]
    rows = [
        dict(id="local",source="local",split="train",task_group_id="native:polynomial",reference=ref),
        dict(id="upstream",source="drkernel_recovered",split="validation",task_group_id="upstream",reference="heldout = 42"),
        dict(id="cold",source="drkernel_coldstart",split="test",task_group_id="cold",reference="other = 43")]
    if extra:
        rows.append(extra)
    path=tmp_path/"inventory.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    return path

def generation_file(run, lineage=None, messages=None):
    (run/"generation.json").write_text(json.dumps(dict(profile=profile(),task="polynomial",
        source_sha256=digest(SOURCE.encode()),lineage=lineage,
        messages=messages or [{"role":"user","content":prompt("polynomial")}])))

def test_export_verified_solution_and_no_static_shortcut(tmp_path):
    run=tmp_path/"run"; run.mkdir(); setup_run(run)
    execute(run,True,runner=fake_runner); generation_file(run)
    inventory=inventory_file(tmp_path)
    assert export(inventory,[run],tmp_path/"good")==1
    (run/"native_result.json").write_text('{"status":"correctness_passed","reward":1}')
    assert export(inventory,[run],tmp_path/"forged")==0

def test_export_quarantines_target_match(tmp_path):
    run=tmp_path/"run"; run.mkdir(); setup_run(run)
    execute(run,True,runner=fake_runner); generation_file(run)
    inv=inventory_file(tmp_path,dict(id="leak",source="local",split="test",
        task_group_id="heldout",solution=SOURCE))
    assert export(inv,[run],tmp_path/"out")==0

def test_export_repair_requires_actual_audited_parent(tmp_path):
    parent=tmp_path/"parent"; parent.mkdir(); setup_run(parent)
    execute(parent,True,runner=fake_runner)
    run=tmp_path/"repair"; run.mkdir(); setup_run(run)
    execute(run,True,runner=fake_runner)
    feedback=(parent/"native_result.json").read_text()
    lineage=dict(parent_run=str(parent),parent_sha256=digest(SOURCE.encode()),
                 feedback_sha256=digest(feedback.encode()))
    messages=[{"role":"user","content":prompt("polynomial")},
              {"role":"assistant","content":SOURCE},
              {"role":"user","content":repair_feedback(feedback)}]
    generation_file(run,lineage,messages)
    inv=inventory_file(tmp_path)
    assert export(inv,[run],tmp_path/"out")==1
    (parent/"revoked").touch()
    assert export(inv,[run],tmp_path/"revoked-out")==0


def test_drkernel_nanmask_contract():
    spec = contract("drkernel_7665_nanmask")
    assert spec["split"] == "train"
    assert spec["task_group"] == "drkernel:7665"
    assert len(spec["cases"]) == 18
    assert {c["dtype"] for c in spec["cases"]} == {"float32", "float16", "bfloat16"}
    assert any(c["shape"] == [2, 3] for c in spec["cases"])
    assert any(c["stride"] == 2 and c["pattern"] == "nan_mix" for c in spec["cases"])


def test_drkernel_nanmask_boolean_comparison():
    spec = contract("drkernel_7665_nanmask")
    good = dict(status="ok", cases=[
        dict(shape=c["shape"], dtype="torch.bool", stride=[1],
             input_unchanged=True, state_unchanged=True, values=[0.0] * c["n"])
        for c in spec["cases"]
    ])
    assert compare(good, good, spec)
    wrong = copy.deepcopy(good)
    wrong["cases"][2]["values"][0] = 1.0
    assert not compare(wrong, good, spec)
    changed = copy.deepcopy(good)
    changed["cases"][2]["input_unchanged"] = False
    assert not compare(changed, good, spec)


def test_nanmask_bitwise_mutation_check():
    torch = pytest.importorskip("torch")
    from autokernel._native_worker import same_tensor_bits
    original = torch.tensor([float("nan"), float("inf"), -0.0, 2.0])
    current = original.clone()
    assert same_tensor_bits(torch, current, original)
    current[-1] = 3.0
    assert not same_tensor_bits(torch, current, original)
    current = original.clone()[::2]
    assert same_tensor_bits(torch, current, original[::2])

def test_nanmask_worker_flattens_multidimensional_outputs():
    # Reproduce the original 2-D/empty case: numel is not len(nested_list).
    torch = pytest.importorskip("torch")
    from autokernel._native_worker import serialize_output
    for shape in ((2, 3), (0, 3), (3, 4)):
        actual = torch.zeros(shape, dtype=torch.bool)
        flattened = serialize_output(actual)
        assert isinstance(flattened, list)
        assert len(flattened) == actual.numel()
        assert all(type(value) is float for value in flattened)
    spec = contract("drkernel_7665_nanmask")
    good = dict(status="ok", cases=[
        dict(shape=c["shape"], dtype="torch.bool", stride=[c["stride"]],
             input_unchanged=True, state_unchanged=True,
             values=serialize_output(torch.zeros(c["shape"], dtype=torch.bool)))
        for c in spec["cases"]
    ])
    assert compare(good, good, spec)


def test_nanmask_benchmark_receipt_required():
    spec = contract("drkernel_7665_nanmask")
    assert spec["benchmark"]["sizes"] == [4096, 262144, 4194304]
    assert spec["benchmark"]["method"] == "cuda_graph"
    assert spec["benchmark"]["calls_per_replay"] == 32
    checks = [
        dict(n=n, shape=[n], dtype="torch.bool", output_sha256="a"*64,
             input_unchanged=True, state_unchanged=True)
        for n in spec["benchmark"]["sizes"]
    ]
    good = dict(status="ok", cases=[
        dict(shape=c["shape"], dtype="torch.bool", stride=[1],
             input_unchanged=True, state_unchanged=True, values=[0.0]*c["n"])
        for c in spec["cases"]
    ], benchmark_checks=checks)
    assert compare(good, good, spec)
    missing = copy.deepcopy(good)
    missing.pop("benchmark_checks")
    assert not compare(good, missing, spec)
    # A worker cannot supply plausible timings but omit output correctness receipts.
    forged = copy.deepcopy(good)
    forged.pop("benchmark_checks")
    forged["timings"] = {"4096": {"candidate": {"samples_ms": [1.0]*20}}}
    assert not compare(forged, forged, spec)
    tampered = copy.deepcopy(good)
    tampered["benchmark_checks"][1]["output_sha256"] = "b"*64
    assert not compare(good, tampered, spec)
    truncated = copy.deepcopy(good)
    truncated["benchmark_checks"].pop()
    assert not compare(good, truncated, spec)
    mutated = copy.deepcopy(good)
    mutated["benchmark_checks"][0]["input_unchanged"] = False
    assert not compare(good, mutated, spec)
    malformed = copy.deepcopy(good)
    malformed["benchmark_checks"][0]["output_sha256"] = "not-a-hash"
    assert not compare(good, malformed, spec)


def test_nanmask_benchmark_per_size_rounds_and_fail_closed():
    spec = contract("drkernel_7665_nanmask")
    rounds = []
    for round_index in range(3):
        candidate = {}
        reference = {}
        for n in spec["benchmark"]["sizes"]:
            # Ensure size-dependent speedup, rather than averaging incompatible sizes.
            multiplier = 3 if n >= 262144 else 0.75
            candidate[str(n)] = dict(candidate=dict(samples_ms=[2.0]*20,
                method="cuda_graph", calls_per_replay=32))
            reference[str(n)] = dict(
                library=dict(samples_ms=[8.0]*20, method="cuda_graph", calls_per_replay=32),
                torch_compile=dict(samples_ms=[2.0 * multiplier]*20,
                                   method="cuda_graph", calls_per_replay=32))
        rounds.append(dict(candidate=dict(timings=candidate),
                           reference=dict(timings=reference)))
    p = performance(rounds, spec)
    assert set(p["by_size"]) == {"4096", "262144", "4194304"}
    assert len(p["by_size"]["4194304"]["samples_ms"]["candidate"]) == 60
    assert p["by_size"]["4096"]["speedup_vs_compile"] == 0.75
    assert p["by_size"]["262144"]["speedup_vs_compile"] == 3
    assert p["large_size_10pct_speedup_consistent"] is True
    assert p["training_eligible"] is False
    bad = copy.deepcopy(rounds)
    bad[1]["candidate"]["timings"]["262144"]["candidate"]["samples_ms"] = []
    with pytest.raises(ValueError):
        performance(bad, spec)
    bad = copy.deepcopy(rounds)
    bad[1]["candidate"]["timings"]["262144"]["candidate"]["method"] = "events"
    with pytest.raises(ValueError):
        performance(bad, spec)
    bad = copy.deepcopy(rounds)
    bad[1]["reference"]["timings"]["262144"]["torch_compile"]["samples_ms"][2] = float("nan")
    with pytest.raises(ValueError):
        performance(bad, spec)


def test_large_bool_receipt_hash_cpu():
    torch = pytest.importorskip("torch")
    from autokernel._native_worker import output_digest
    a = torch.tensor([[False, True], [True, False]], dtype=torch.bool)
    b = a.clone()
    assert output_digest(torch, a) == output_digest(torch, b)
    b[0, 0] = True
    assert output_digest(torch, a) != output_digest(torch, b)
    with pytest.raises(ValueError, match="boolean"):
        output_digest(torch, a.float())
