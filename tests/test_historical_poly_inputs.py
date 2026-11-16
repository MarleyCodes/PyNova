"""CPU-only regression of six historical fuzzer records and trusted input builder.

All historical Triton candidate code remains inert text; never imported or
executed by these tests or the reconstruction module.
"""
import json
from pathlib import Path
import shutil

import pytest
import torch

from autokernel.historical_poly_inputs import (
    SOURCE_SHA, SELECTED_RAW_SHA, CANDIDATE_SHA, EXACT_ROWS,
    load_selection, error_anchors, make_input, case_run, execute, sha,
)

ROOT = Path(__file__).resolve().parents[1]
SELECTED = ROOT / "docs/research/polynomial-crossed-v1/historical-fuzz-selection-v1"


def test_six_exact_historical_rows_hashes_counts_and_source_ids():
    rows, manifest, raw = load_selection(SELECTED)
    assert len(rows)==6
    assert len(EXACT_ROWS)==6
    assert [row[0] for row in rows] == [9,24,32,2465,5927,6739]
    assert sha(raw)==SELECTED_RAW_SHA
    assert manifest["source_sha256"]==SOURCE_SHA
    assert manifest["historical_candidate_sha256"]==CANDIDATE_SHA
    assert manifest["candidate_executed"] is False
    for (line_no, row, row_sha), expected in zip(rows, EXACT_ROWS):
        assert (line_no,row["dtype"],row["stride"],row["n"],row["seed"])==expected
        assert len(row_sha)==64
        assert row["status"]=="failed"
        anchors=error_anchors(row["error"],row["n"])
        assert anchors
        assert all(0 <= index < row["n"] for index in anchors)


@pytest.mark.parametrize("dtype,stride", [
    ("float16",2),("bfloat16",3)])
def test_input_builder_matches_original_operation_order(dtype,stride):
    record=dict(n=31,stride=stride,dtype=dtype,pattern="large",seed=20261121)
    result=make_input(torch,record,"cpu")
    g=torch.Generator(device="cpu").manual_seed(record["seed"])
    reference=torch.randn(31*stride,generator=g).to(
        device="cpu",dtype=getattr(torch,dtype))[::stride]
    reference.mul_(50)
    assert result.stride()==(stride,)
    assert result.dtype==getattr(torch,dtype)
    assert torch.equal(result,reference)


def test_historical_absolute_and_relative_error_coordinates():
    selected,_,_=load_selection(SELECTED)
    anchors = {line_no:error_anchors(row["error"],row["n"])
               for line_no,row,_ in selected}
    assert anchors[9]==[6]
    assert anchors[24]==[79,3932]
    assert anchors[32]==[68]
    assert anchors[2465]==[105966]
    assert anchors[5927]==[154130]
    assert anchors[6739]==[1897]


def test_all_six_cpu_reconstructions_emit_only_trusted_outputs(tmp_path):
    dest=tmp_path/"six-trusted-cpu"
    summary=execute(SELECTED,dest,device="cpu")
    assert summary["selected_cases"]==6
    assert summary["trusted_reconstructions_completed"]==6
    assert summary["trusted_reconstruction_infrastructure_failures"]==0
    assert summary["historical_candidate_executed"] is False
    assert summary["reproduction_of_historical_candidate_failures"] is False
    assert summary["training_eligible"] is False
    manifest=json.loads((dest/"manifest.json").read_text())
    assert manifest["original_full_fuzzer_sha256"]==SOURCE_SHA
    assert manifest["source_selected_sha256"]==SELECTED_RAW_SHA
    assert manifest["historical_candidate_executed"] is False
    assert manifest["historical_original_input_bytes_available"] is False
    assert manifest["reconstructed_input_bytes_match_original"] is None
    events=[json.loads(s) for s in (dest/"events.jsonl").read_text().splitlines()]
    assert len(events)==6
    assert [r["source_line_number"] for r in events]==[r[0] for r in EXACT_ROWS]
    for row in events:
        assert row["status"]=="trusted_input_reconstruction_complete"
        assert row["reconstruction_grade"].endswith(
            "not_original_input_byte_verified")
        assert len(row["reconstructed_input_sha256"])==64
        assert row["historical_candidate_executed_now"] is False
        assert row["training_eligible"] is False
        for anchor in row["reported_historical_max_error_anchors"]:
            assert isinstance(anchor["historical_reported_index"],int)
            assert isinstance(anchor["x_bits"],str)
            assert "eager" in anchor and "proxy" in anchor
            assert isinstance(anchor["trusted_proxy_within_tolerance"],bool)
    assert sha((dest/"events.jsonl").read_bytes())==summary["events_sha256"]
    assert sha((dest/"manifest.json").read_bytes())==summary["manifest_sha256"]


def test_no_overwriting_original_run(tmp_path):
    folder=tmp_path/"evidence"
    folder.mkdir()
    (folder/"preserve").write_text("unchanged")
    with pytest.raises(ValueError,match="Output exists"):
        execute(SELECTED,folder,device="cpu")
    assert (folder/"preserve").read_text()=="unchanged"


@pytest.mark.parametrize("tamper",["raw","manifest","selected_row"])
def test_selection_tampering_fails_closed(tmp_path,tamper):
    clone=tmp_path/"copied_selection"
    shutil.copytree(SELECTED,clone)
    if tamper=="raw":
        p=clone/"selected-raw.jsonl"
        p.write_bytes(p.read_bytes()+b"\n")
    elif tamper=="manifest":
        p=clone/"selection.json"
        doc=json.loads(p.read_text())
        doc["source_record_count"]-=1
        p.write_text(json.dumps(doc))
    else:
        p=clone/"selection.json"
        doc=json.loads(p.read_text())
        doc["selected"][0]["seed"]+=1
        p.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        load_selection(clone)
