"""Shared KernelBook tokenization and file fingerprinting."""
from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def to_training_example(tok, row: dict, max_length: int) -> dict | None:
    """Mask user/prompt tokens, supervise only assistant completion and EOS."""
    prompt, completion = row.get("prompt"), row.get("completion")
    if not isinstance(prompt, str) or not isinstance(completion, str):
        raise ValueError("Missing prompt/completion strings")
    if not prompt.strip() or not completion.strip():
        raise ValueError("Empty prompt/completion")
    user = [{"role": "user", "content": prompt}]
    conversation = user + [{"role": "assistant", "content": completion}]
    prefix = tok.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    tokens = tok.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=False
    )
    if tokens[:len(prefix)] != prefix:
        raise ValueError("Chat template prefix does not match completed conversation")
    if len(tokens) > max_length or len(tokens) <= len(prefix):
        return None
    labels = [-100] * len(prefix) + tokens[len(prefix):]
    assert len(labels) == len(tokens)
    if not any(label != -100 for label in labels):
        return None
    return {"input_ids": tokens, "attention_mask": [1] * len(tokens),
            "labels": labels}
