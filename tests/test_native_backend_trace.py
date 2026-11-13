"""CPU-only tracing checks: no Triton import and no candidate execution."""
import pytest

from autokernel.native_backend_trace import trace_candidate_triton_launches


class FakeJIT:
    def __init__(self, function):
        self.fn = function

    def run(self, *args, **kwargs):
        if kwargs.get("fail"):
            raise RuntimeError("simulated compilation or launch failure")
        return "mock compiled kernel"


def fake_fn(module, name):
    def operation():
        return None
    operation.__module__ = module
    operation.__name__ = name
    return operation


def test_count_only_successful_candidate_non_warmup():
    kernel = FakeJIT(fake_fn("approved_native", "candidate_kernel"))
    noncandidate = FakeJIT(fake_fn("torch._inductor.generated", "compile_kernel"))
    original = FakeJIT.run
    with trace_candidate_triton_launches(FakeJIT) as launches:
        assert kernel.run(warmup=False) == "mock compiled kernel"
        assert noncandidate.run(warmup=False) == "mock compiled kernel"
        assert kernel.run(warmup=True) == "mock compiled kernel"
        with pytest.raises(RuntimeError):
            kernel.run(warmup=False, fail=True)
        assert launches == ["candidate_kernel"]
    assert FakeJIT.run is original
    assert kernel.run(warmup=False) == "mock compiled kernel"
    assert launches == ["candidate_kernel"]


def test_restores_original_run_if_body_raises():
    original = FakeJIT.run
    with pytest.raises(ValueError):
        with trace_candidate_triton_launches(FakeJIT):
            raise ValueError("synthetic model failure")
    assert FakeJIT.run is original


def test_fails_closed_if_jit_type_does_not_support_run():
    class BadJIT:
        pass
    with pytest.raises(ValueError, match="not callable"):
        with trace_candidate_triton_launches(BadJIT):
            pass
