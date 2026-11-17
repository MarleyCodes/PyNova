"""Independent CPU-only bitwise regression of historical BF16 rounding hypothesis.

Reads immutable full tensor evidence in the stacked historical replay PR.
No Triton candidate is imported or executed, no GPU/benchmark activity.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / (
    "docs/research/polynomial-crossed-v1/"
    "historical-candidate-replay-rtx5080-v1/execution"
)
CONTRACT = ROOT / "docs/research/polynomial-repair-v1/contract.json"


def bf16_bits(float_values):
    bits = np.asarray(float_values, dtype=np.float32).view(np.uint32)
    # IEEE round-to-nearest, ties-to-even for the finite historical input set.
    return ((bits + np.uint32(0x7fff)
             + ((bits >> np.uint32(16)) & np.uint32(1)))
            >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(bits):
    return (np.asarray(bits,dtype=np.uint16).astype(np.uint32)
            << np.uint32(16)).view(np.float32)


def test_full_480693_recorded_bf16_outputs_reproduced_bitwise():
    contract=json.loads(CONTRACT.read_text())
    observed_n=0
    observed_bad=0
    for line,n,expected_bad,input_sha in zip(
        (9,24,32),(257,480181,255),(3,5240,2),
        contract["historical_replay_input_sha256"][:3],
    ):
        inp=EVIDENCE/f"reference/input-{line}.bin"
        ref=EVIDENCE/f"reference/output-{line}.bin"
        candidate=EVIDENCE/f"candidate/output-{line}.bin"
        assert hashlib.sha256(inp.read_bytes()).hexdigest()==input_sha
        x_bits=np.fromfile(inp,dtype="<u2")
        ref_bits=np.fromfile(ref,dtype="<u2")
        got_bits=np.fromfile(candidate,dtype="<u2")
        assert len(x_bits)==len(ref_bits)==len(got_bits)==n
        x=from_bf16_bits(x_bits)
        subtotal_bits=bf16_bits(x*x+np.float32(2)*x)
        subtotal=from_bf16_bits(subtotal_bits)
        expected=bf16_bits(subtotal+np.float32(1))
        # Entire output, not only historically failing elements.
        assert np.array_equal(expected,got_bits)
        reference=from_bf16_bits(ref_bits)
        observed=from_bf16_bits(got_bits)
        not_close=~np.isclose(observed,reference,atol=0.05,rtol=0.01,
                              equal_nan=True)
        assert int(not_close.sum())==expected_bad
        observed_n+=n
        observed_bad+=int(not_close.sum())
    assert observed_n==480693
    assert observed_bad==5245
