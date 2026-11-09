"""Ollama Qwen3.5 thinking-mode regression tests; all network calls mocked."""
import json
from unittest.mock import patch

import pytest

from autokernel.ollama import generate


class FakeHTTPResponse:
    def __init__(self, body):
        self.body = json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, max_bytes):
        return self.body


@pytest.mark.parametrize("model, expected_think", [
    ("qwen3.5:9b", False),
    ("qwen3.5:27b", False),
    ("qwen2.5-coder:14b-instruct", None),
    ("qwen2.5-coder:7b-instruct", None),
])
def test_generation_thinking_setting_is_top_level_and_model_specific(model, expected_think):
    observed = {}

    def fake_urlopen(request, timeout):
        observed.update(json.loads(request.data))
        assert timeout == 3
        return FakeHTTPResponse({"response": "import torch\n"})

    with patch("autokernel.ollama.urlopen", side_effect=fake_urlopen):
        response = generate("Write Python only", model, 3)

    assert response == "import torch\n"
    assert observed["model"] == model
    assert observed["options"] == {"temperature": 0.2, "num_predict": 2000}
    assert "think" not in observed["options"]
    if expected_think is None:
        assert "think" not in observed
    else:
        assert observed["think"] is expected_think


def test_empty_final_answer_not_silently_accepted_as_invalid_kernel():
    with patch("autokernel.ollama.urlopen", return_value=FakeHTTPResponse({
            "response": "", "thinking": "considering alternatives",
            "done_reason": "length"})):
        with pytest.raises(ValueError, match=r"no final answer.*thinking_chars=24"):
            generate("Implement Triton", "qwen3.5:9b", 3)


def test_nonempty_completion_preserved_when_thinking_field_exists():
    with patch("autokernel.ollama.urlopen", return_value=FakeHTTPResponse({
            "response": "import triton\n", "thinking": "some reasoning"})):
        assert generate("code", "qwen3.5:9b", 3) == "import triton\n"
