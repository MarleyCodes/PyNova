# Dr. Kernel response handling

The pinned model card requests code blocks defining `ModelNew`:
https://huggingface.co/hkust-nlp/drkernel-8b/blob/990fe42cd4970686b50d9e84f25043270618ed7f/README.md

Generation accepts a whole raw Python module or exactly one complete fenced
Python module (python, py, python3, or unlabeled; backticks or tildes).
Surrounding prose is allowed for fenced responses. Multiple blocks are rejected,
including example blocks: the generator never chooses the last block or joins
fragments. Unclosed fences, empty responses, unsupported languages, Python syntax
errors, and missing/duplicate ModelNew or missing forward fail closed.

Reaching max-new-tokens without a configured EOS token is treated as possible
truncation, even if the output parses. EOS at the token limit is accepted.
Syntax/structure checks cannot prove semantic completeness or correctness.

Every fresh run writes generation.json with status, stage, model pin, settings,
and executed=false. Once generation returns, response_tokens.json retains the
new token IDs (including special tokens); response.txt retains the decoded
response before extraction. Failures record error code/message and, for Python
syntax errors, line/offset. A pre-generation failure has no response to retain.
Successful static validation writes candidate.py and its exact UTF-8 byte hash.
No generated code is imported or executed and no approval is granted.

Failures exit 2 (interrupts 130). Inspect generation.json and response.txt. Retry
with a fresh output path; existing directories are rejected without modification.
For token_limit, increase the token budget (maximum 4096). A new sample can still
be ambiguous or incomplete, and must pass the same checks. Review and explicit
approval through the existing native evaluation workflow remain required.

CPU regressions: python -m pytest -q tests/test_drkernel_response.py
The v47 CPU workflow includes these tests; they mock model loading/generation
and never download weights or evaluate generated GPU code.
