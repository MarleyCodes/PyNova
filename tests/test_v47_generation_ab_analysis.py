"""CPU-only paired analysis tests; no CUDA, model loading or candidate import."""
import json
from pathlib import Path

import pytest

from training.v47_generation_ab_analysis import analyze, exact_mcnemar, outcome, sha


def make_example(tmp_path, statuses):
    root = tmp_path / "run"
    (root/"responses").mkdir(parents=True)
    (root/"manifest.json").write_text(json.dumps(dict(
        version="v47_generation_ab_v1",
        model="hkust-nlp/drkernel-8b",
        revision="990fe42cd4970686b50d9e84f25043270618ed7f",
        pairs=len(statuses)
    )))
    entries=[]
    for idx,(a,b) in enumerate(statuses):
        for arm,status in (("A",a),("B",b)):
            key=f"{idx:04d}-{arm}"
            raw=(f"example {key}").encode()
            (root/"responses"/(key+".txt")).write_bytes(raw)
            entries.append(dict(key=key,task_id=f"task-{idx}",arm=arm,
                                bin=idx%4,reference_sha256="reference"+str(idx),
                                response_sha256=sha(raw),status=status,finish="eos",
                                candidate_executed=False,training_eligible=False,
                                generated_tokens=20))
    (root/"results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in entries))
    from collections import Counter
    by_arm={}
    for arm in ("A","B"):
        selected=[x for x in entries if x["arm"]==arm]
        by_arm[arm]=dict(count=len(selected),
                         statuses=dict(Counter(x["status"] for x in selected)),
                         finish_reasons=dict(Counter(x["finish"] for x in selected)))
    (root/"summary.json").write_text(json.dumps(dict(
        planned=len(entries),generated=len(entries),by_arm=by_arm,
        verified_correctness=False,training_eligible=False,execution_rl_reward=None
    )))
    return root


def test_exact_paired_binomial_on_discordants():
    assert exact_mcnemar(0,0)==1.0
    assert exact_mcnemar(0,4)==0.125
    assert exact_mcnemar(2,2)==1.0
    assert exact_mcnemar(1,5)==0.21875


def test_paired_categories_match_margins():
    a={"status":"structural_pass"}
    b={"status":"missing_unique_ModelNew"}
    d={"status":"structural_pass"}
    c={"status":"token_limit"}
    results=outcome([(a,b),(c,d),(a,d),(c,b)])
    assert results["matched_task_pairs"]==4
    assert results["paired_counts"]==dict(both=1,a_only=1,b_only=1,neither=1)
    assert results["a_structural_passes"]==2
    assert results["b_structural_passes"]==2


def test_full_analysis_verifies_4_matched_pairs(tmp_path):
    root=make_example(tmp_path,[
        ("structural_pass","structural_pass"),
        ("missing_unique_ModelNew","structural_pass"),
        ("token_limit","structural_pass"),
        ("structural_pass","token_limit")
    ])
    report=analyze(root)
    assert report["completed_generations"]==8
    assert report["completed_pairs"]==4
    assert report["incomplete_pairs"]==0
    assert report["overall"]["paired_counts"]==dict(both=1,a_only=1,b_only=2,neither=0)
    assert report["overall"]["difference_percentage_points"]==25
    assert report["training_eligible"] is False
    assert report["execution_rl_reward"] is None
    assert len(report["by_prompt_length_quartile"])==4


def test_reject_response_mismatch(tmp_path):
    root=make_example(tmp_path,[("structural_pass","structural_pass")]*4)
    (root/"responses"/"0001-B.txt").write_text("tampered")
    with pytest.raises(ValueError,match="Response hash"):
        analyze(root)


def test_reject_summary_mismatch(tmp_path):
    root=make_example(tmp_path,[("structural_pass","structural_pass")]*4)
    file=root/"summary.json"
    obj=json.loads(file.read_text())
    obj["by_arm"]["A"]["statuses"]["structural_pass"]=3
    file.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match="aggregate mismatch"):
        analyze(root)


def test_reject_promoted_target_claim(tmp_path):
    root=make_example(tmp_path,[("structural_pass","structural_pass")]*4)
    file=root/"results.jsonl"
    rows=[json.loads(x) for x in file.read_text().splitlines()]
    rows[0]["training_eligible"]=True
    file.write_text("\n".join(json.dumps(x) for x in rows)+"\n")
    with pytest.raises(ValueError,match="training claims"):
        analyze(root)
