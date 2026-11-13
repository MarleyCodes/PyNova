import json
import math
from types import SimpleNamespace
import sys

import pytest

from training import kernelbook_ab as ab
from training.kernelbook_examples import file_sha256, to_training_example


class Tokenizer:
    eos_token_id = 7

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["tokenize"]
        if kwargs["add_generation_prompt"]:
            return [11, 12]
        content = messages[-1]["content"]
        return [11, 12] + [20] * len(content) + [7, 8]


def row(id_, prompt, completion):
    return {"id": id_, "repo_name": id_, "prompt": prompt, "completion": completion}


def test_mask_keeps_completion_and_eos_but_excludes_framing():
    tokenizer = Tokenizer()
    record = row("example", "prompt", "abc")
    example = to_training_example(tokenizer, record, 7)
    assert example["labels"] == [-100, -100, 20, 20, 20, 7, 8]
    assert ab.assistant_span(example, 7) == (2, 6)
    assert to_training_example(tokenizer, record, 6) is None
    with pytest.raises(ValueError, match="inside"):
        ab.assistant_span({**example, "input_ids": [11, 12, 7, 20, 20, 7, 8]}, 7)


def test_validation_pairing_and_training_overlap(tmp_path):
    train, val = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    ab.publish(train, [row("train", "seen", "target")], jsonl=True)
    ab.publish(val, [
        row("too-long", "new", "X" * ab.CONTEXT),
        row("monitor", " unseen ", "new"),
        row("overlap", " seen ", "target"),
        row("clean", "different", "another"),
    ], jsonl=True)
    manifest = {"train_path": str(train), "validation_path": str(val),
                "train_sha256": file_sha256(train), "validation_sha256": file_sha256(val),
                "training_samples": 1, "validation_monitoring_samples": 1}
    plan, dropped, _ = ab.validation_plan(Tokenizer(), manifest)
    assert dropped == 1
    assert [r["id"] for r in plan] == ["monitor", "overlap", "clean"]
    assert [r["monitored"] for r in plan] == [True, False, False]
    assert plan[1]["train_matches"] == ["prompt", "completion"]
    assert plan[2]["input_ids"][-1] == 7
    val.write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        ab.validation_plan(Tokenizer(), manifest)


def test_token_weighted_loss():
    one = {"tokens": 1, "nll": 2, "train_matches": [], "monitored": True}
    nine = {"tokens": 9, "nll": 9, "train_matches": [], "monitored": False}
    duplicate = {"tokens": 2, "nll": 1, "train_matches": ["id"], "monitored": False}
    result = ab.summarize_loss([one, nine, duplicate])
    assert result["full_validation_diagnostic"]["cross_entropy_nats"] == 1
    clean = result["no_detected_exact_train_overlap"]
    assert clean["cross_entropy_nats"] == 1.1
    assert clean["perplexity"] == math.exp(1.1)
    assert result["no_detected_exact_train_overlap_unmonitored"]["records"] == 1


def test_causal_shift_and_prompt_exclusion():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[0, 1, 2, 3]])
    logits = torch.zeros(4, 4)
    logits[1, 2] = logits[2, 3] = 20
    logits[0, 0] = logits[3, 0] = 20
    assert ab.completion_nll(logits, ids, 2) < 1e-6
    assert ab.completion_nll(logits, ids, 1) > 19


def test_base_load_has_no_adapter(monkeypatch):
    events = []
    model = SimpleNamespace(eval=lambda: "inference")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: events.append("base") or model),
        BitsAndBytesConfig=lambda **kwargs: kwargs,
    ))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=lambda model, path, is_trainable:
                                  events.append((path, is_trainable)) or model),
    ))
    torch = SimpleNamespace(bfloat16=object())
    assert ab.load_arm("snapshot", None, torch) == "inference"
    assert events == ["base"]
    ab.load_arm("snapshot", "adapter", torch)
    assert events == ["base", "base", ("adapter", False)]


def test_stop_and_inert_jsonl(tmp_path):
    assert ab.stopped_completion([1, 3, 7], [7, 9]) == ([1, 3], "eos")
    assert ab.stopped_completion([1, 3], [7, 9]) == ([1, 3], "max_new_tokens")
    source = 'raise RuntimeError("do not execute")\ndef candidate(x):\n    return x\n'
    static = ab.inspect_general(source, ["x"], "task")
    assert static["python_syntax"] and static["candidate_signature"]
    assert not static["triton_evidence"]
    assert not ab.inspect_general(source, ["y"], "task")["candidate_signature"]
    assert not ab.inspect_general("def candidate(", ["x"], "task")["python_syntax"]
    path = tmp_path / "base.jsonl"
    ab.publish(path, [{"source": source}], jsonl=True)
    lines = path.read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["source"] == source
    assert not path.with_suffix(".jsonl.partial").exists()


def test_generation_budget(monkeypatch):
    assert len(ab.generation_plan(Tokenizer(), set())) == 6
    with pytest.raises(ValueError, match="also in SFT"):
        ab.generation_plan(Tokenizer(), {ab.matches_key(ab.read_json(ab.SUITE)[0], "prompt")})
    monkeypatch.setattr(ab, "MAX_NEW", ab.CONTEXT)
    with pytest.raises(ValueError, match="exceed context"):
        ab.generation_plan(Tokenizer(), set())
