"""Conservative non-adversarial evidence of candidate-defined Triton JIT launches.

This instrumentation is deliberately scoped to the approved candidate's ModelNew
forward call, never the timed benchmark loop. It is NOT hostile-code attestation
or proof that the launched kernel performs the returned computation.
"""
from contextlib import contextmanager


@contextmanager
def trace_candidate_triton_launches(jit_type=None):
    """Count successful, non-warmup JITFunction.run calls from approved_native.

    Fails closed if Triton cannot be imported. An injectable type supports
    CPU-only regression tests without installing Triton or running CUDA.
    """
    if jit_type is None:
        from triton.runtime.jit import JITFunction
        jit_type = JITFunction
    original = getattr(jit_type, "run", None)
    if not callable(original):
        raise ValueError("Triton JITFunction.run is not callable")
    observed = []

    def monitored(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        fn = getattr(self, "fn", None)
        if (getattr(fn, "__module__", None) == "approved_native"
                and kwargs.get("warmup") is False):
            observed.append(getattr(fn, "__name__", "<anonymous>"))
        return result

    jit_type.run = monitored
    try:
        yield observed
    finally:
        jit_type.run = original
