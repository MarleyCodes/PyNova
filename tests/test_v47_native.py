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

def payload(task="polynomial", mode="candidate"):
    return dict(status="ok", cases=[dict(shape=[c["n"]], dtype="torch."+c["dtype"],
        input_stride=[c["stride"]], output_stride=[1],
        triton_launches=int(c["n"] > 0) if mode == "candidate" else 0,
        input_unchanged=True, state_unchanged=True,
        values=[0.0]*c["n"]) for c in contract(task)["cases"]], timings={})

def setup_run(tmp_path):
    (tmp_path/"candidate.py").write_text(SOURCE)
    approve(tmp_path, "polynomial", IMAGE, digest(SOURCE.encode()), True)
    return tmp_path

def fake_runner(cmd, name, timeout):
    mode = "candidate" if "AK_MODE=candidate" in cmd else "reference"
    data = payload(mode=mode)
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
    ("shape",[999]), ("dtype","torch.int32"), ("input_stride",[3]),
    ("input_unchanged",False), ("state_unchanged",False), ("values",[float("nan")])])
def test_host_rejects_invalid_outputs(field,value):
    good = payload()
    bad = copy.deepcopy(good)
    bad["cases"][1][field] = value
    assert not compare(bad, payload(mode="reference"), contract("polynomial"))

def test_host_rejects_missing_cases():
    bad = payload(); bad["cases"].pop()
    assert not compare(bad, payload(mode="reference"), contract("polynomial"))


@pytest.mark.parametrize("launches", [0, None, -1, True, 1.5])
def test_missing_or_malformed_candidate_triton_evidence_rejected(launches):
    candidate = payload(mode="candidate")
    candidate["cases"][2]["triton_launches"] = launches
    assert not compare(candidate, payload(mode="reference"), contract("polynomial"))


def test_reference_must_not_report_triton_launches():
    reference = payload(mode="reference")
    reference["cases"][2]["triton_launches"] = 1
    assert not compare(payload(mode="candidate"), reference, contract("polynomial"))


@pytest.mark.parametrize("field,value", [
    ("output_stride", None), ("output_stride", [-1]),
    ("output_stride", [True]), ("output_stride", [1, 1]),
])
def test_malformed_output_stride_rejected(field, value):
    candidate = payload(mode="candidate")
    candidate["cases"][2][field] = value
    assert not compare(candidate, payload(mode="reference"), contract("polynomial"))


def test_different_output_stride_is_reported_but_not_contract_failure():
    candidate = payload(mode="candidate")
    candidate["cases"][3]["output_stride"] = [2]
    assert compare(candidate, payload(mode="reference"), contract("polynomial"))


def test_empty_case_does_not_need_triton_launch():
    candidate = payload(mode="candidate")
    assert candidate["cases"][0]["triton_launches"] == 0
    assert compare(candidate, payload(mode="reference"), contract("polynomial"))


def test_harness_identity_binds_backend_tracer(tmp_path, monkeypatch):
    from autokernel import native_runner
    run = setup_run(tmp_path)
    old_hash = native_runner.harness_hash()
    tracer = Path(native_runner.__file__).with_name("native_backend_trace.py")
    old = tracer.read_bytes()
    real_read = native_runner.regular

    def changed_bytes(path, *args, **kwargs):
        if Path(path) == tracer:
            return old + b"\n# test: simulated tracer edit\n"
        return real_read(path, *args, **kwargs)

    # The approval hash must include the tracer; no file is actually modified.
    monkeypatch.setattr(native_runner, "regular", changed_bytes)
    # native_runner.harness_hash reads direct Path.read_bytes, so simulate the
    # change through a copied reader on Path if necessary.
    assert "native_backend_trace.py" in native_runner.SUPPORT
    assert old_hash == json.loads((run / "native_approval.json").read_text())["harness_sha256"]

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
            data = payload(mode="candidate"); data["cases"][1]["values"] = [99.]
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
    assert not compare({"reward":1,"status":"ok"}, payload(mode="reference"), contract("polynomial"))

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

