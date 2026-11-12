import json
from pathlib import Path

import pytest
from autokernel import drkernel

SOURCE = "class ModelNew:\n    def forward(self, x):\n        return x\n"


@pytest.mark.parametrize('raw', [SOURCE, '\n' + SOURCE + '\n',
    'Here is a Triton implementation:\n```python\n' + SOURCE + '```\nExplanation.',
    '```Python  \r\n' + SOURCE + '```', '```py\n' + SOURCE + '```',
    '```python3\n' + SOURCE + '```', '```\n' + SOURCE + '```',
    '~~~~python\n' + SOURCE + '~~~~'])
def test_complete_response(raw):
    source, method = drkernel.extract_response(raw)
    assert source == SOURCE.strip()
    assert method in ('raw_python', 'single_python_fence')


@pytest.mark.parametrize('raw,code', [('', 'empty_response'),
    ('```python\n```', 'empty_response'),
    ('Here is a Triton implementation', 'invalid_response'),
    ('```python\n' + SOURCE, 'unclosed_fence'),
    ('```python\n' + SOURCE + '```\n```python\n', 'unclosed_fence'),
    ('```python\n' + SOURCE + '```\n```python\n' + SOURCE + '```', 'ambiguous_response'),
    ('```text\nexample\n```\n```python\n' + SOURCE + '```', 'ambiguous_response'),
    ('```javascript\n' + SOURCE + '```', 'unsupported_fence')])
def test_reject_response(raw, code):
    with pytest.raises(drkernel.ResponseError) as error:
        drkernel.extract_response(raw)
    assert error.value.code == code


def test_raw_strings_preserved():
    source = 'description = """\n```python\nexample\n```\n"""\n' + SOURCE
    assert drkernel.extract_response(source) == (source.strip(), 'raw_python')


@pytest.mark.parametrize('ids,eos,budget,reason', [
    ([1, 2], 2, 2, 'eos'), ([1, 3], [2, 3], 2, 'eos'),
    ([1, 4], [2, 3], 2, 'length'), ([1], None, 1, 'length'),
    ([1], 2, 4, 'unknown'), ([], 2, 4, 'unknown')])
def test_stop_evidence(ids, eos, budget, reason):
    assert drkernel.stopping_metadata(ids, eos, budget)['finish_reason'] == reason


def mock_generation(monkeypatch, raw, reason='eos'):
    def generate(a, pin, record):
        record.update(finish_reason=reason, generated_tokens=1024,
                      messages=[{'role': 'user', 'content': 'test'}])
        drkernel.save_response(a.output, raw, record)
    monkeypatch.setattr(drkernel, 'generate_response', generate)


@pytest.mark.parametrize('raw,reason,code', [
    ('```python\n' + SOURCE, 'eos', 'unclosed_fence'),
    ('```python\nclass ModelNew:\n```', 'eos', 'IndentationError'),
    ('class Other: pass', 'eos', 'ValueError'),
    (SOURCE, 'length', 'token_limit'),
    ('```python\n' + SOURCE + '```', 'length', 'token_limit')])
def test_cli_failure_retains_evidence(tmp_path, monkeypatch, capsys, raw, reason, code):
    mock_generation(monkeypatch, raw, reason)
    output = tmp_path / 'run'
    assert drkernel.main(['generate', '--output', str(output)]) == 2
    assert (output / 'response.txt').read_bytes() == raw.encode('utf-8')
    record = json.loads((output / 'generation.json').read_text())
    assert record['status'] == 'failed'
    assert record['error']['code'] == code
    assert record['executed'] is False
    assert record['profile'] == drkernel.profile()
    assert record['finish_reason'] == reason
    assert not (output / 'candidate.py').exists()
    assert 'Diagnostics:' in capsys.readouterr().err


def test_cli_success_never_executes_and_preserves_utf8(tmp_path, monkeypatch):
    marker = tmp_path / 'MUST_NOT_EXIST'
    source = f'open({str(marker)!r}, "w").write("executed")\n# café\n' + SOURCE
    raw = 'Here is the code:\n```python\n' + source + '```'
    mock_generation(monkeypatch, raw)
    output = tmp_path / 'run'
    assert drkernel.main(['generate', '--output', str(output)]) == 0
    data = (output / 'candidate.py').read_bytes()
    assert data == source.encode('utf-8')
    record = json.loads((output / 'generation.json').read_text())
    assert record['source_sha256'] == drkernel.digest(data)
    assert record['status'] == 'static_pass'
    assert record['executed'] is False
    assert not marker.exists()
    assert not (output / 'approval.json').exists()
    assert drkernel.main(['generate', '--output', str(output)]) == 2
    assert (output / 'candidate.py').read_bytes() == data


def test_setup_failure_diagnostics(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('No CUDA available')
    monkeypatch.setattr(drkernel, 'download_snapshot', fail)
    output = tmp_path / 'run'
    assert drkernel.main(['generate', '--output', str(output)]) == 2
    record = json.loads((output / 'generation.json').read_text())
    assert record['stage'] == 'setup'
    assert record['error']['message'] == 'No CUDA available'
    assert not (output / 'response.txt').exists()


@pytest.mark.parametrize('args', [['--max-new-tokens', '0'], ['--parent', 'missing']])
def test_invalid_arguments_before_loading(tmp_path, monkeypatch, args):
    monkeypatch.setattr(drkernel, 'download_snapshot', lambda *a, **k: pytest.fail('loaded'))
    with pytest.raises(SystemExit):
        drkernel.main(['generate', '--output', str(tmp_path / 'run')] + args)
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('ending,expected', [(7, 0), (8, 2)])
def test_mocked_model_pipeline(tmp_path, monkeypatch, ending, expected):
    import contextlib
    import sys
    from types import SimpleNamespace

    class Tokens:
        def tolist(self):
            return [1, ending]

    class Output:
        def __getitem__(self, key):
            assert key == (0, slice(3, None))  # Prompt is never extracted.
            return Tokens()

    class Inputs(dict):
        input_ids = SimpleNamespace(shape=(1, 3))
        def to(self, device):
            return self

    class Tokenizer:
        unk_token_id = 999
        def apply_chat_template(self, messages, **kwargs):
            return 'prompt'
        def __call__(self, *args, **kwargs):
            return Inputs()
        def convert_tokens_to_ids(self, token):
            assert token == '<|im_end|>'
            return 151645
        def decode(self, tokens, **kwargs):
            return 'Here is code:\n```python\n' + SOURCE + '```'

    class Model:
        config = SimpleNamespace(max_position_embeddings=100)
        generation_config = SimpleNamespace(eos_token_id=[6, 7])
        def generate(self, **kwargs):
            assert kwargs == dict(do_sample=False, max_new_tokens=2,
                                  eos_token_id=[6, 7, 151645])
            return Output()

    def loader(value):
        def load(snapshot, **kwargs):
            assert kwargs['trust_remote_code'] is False
            assert kwargs['local_files_only'] is True
            return value
        return SimpleNamespace(from_pretrained=load)

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True), bfloat16='bf16',
        manual_seed=lambda seed: None, inference_mode=contextlib.nullcontext))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoModelForCausalLM=loader(Model()), AutoTokenizer=loader(Tokenizer()),
        BitsAndBytesConfig=lambda **kwargs: kwargs))
    def snapshot(pin, **kwargs):
        assert pin['revision'] == '990fe42cd4970686b50d9e84f25043270618ed7f'
        assert kwargs == {'local_files_only': True}
        return 'cached-pin'
    monkeypatch.setattr(drkernel, 'download_snapshot', snapshot)
    output = tmp_path / 'run'
    assert drkernel.main(['generate', '--output', str(output), '--max-new-tokens', '2']) == expected
    assert json.loads((output / 'response_tokens.json').read_text()) == [1, ending]
    record = json.loads((output / 'generation.json').read_text())
    assert record['generated_tokens'] == 2
    assert record['eos_token_ids'] == [6, 7, 151645]
    assert record['effective_eos_token_ids'] == [6, 7, 151645]
    assert record['ended_with_eos'] is (ending == 7)
    assert record['executed'] is False
    assert (output / 'response.txt').exists()
    assert (output / 'candidate.py').exists() is (expected == 0)


def test_pinned_qwen_message_terminator_included():
    from types import SimpleNamespace
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda token: 151645 if token == '<|im_end|>' else None,
        unk_token_id=151646,
    )
    assert drkernel.effective_eos_ids([151643], tokenizer) == [151643, 151645]
    assert drkernel.effective_eos_ids([151643, 151645], tokenizer) == [151643, 151645]
    # A new generated reply must stop after its first assistant message:
    response = [42] * 1088 + [151645]
    details = drkernel.stopping_metadata(response, [151643, 151645], 4096)
    assert details['finish_reason'] == 'eos'
    assert details['first_eos_position'] == 1088
    assert details['generated_tokens'] == 1089
    assert details['ended_with_eos']
    assert not details['continued_after_eos']


def test_historical_runaway_conversation_is_rejected(tmp_path):
    # User trace: <|im_end|> at positions 1088, 2619, and 3831;
    # continuing after the first is a protocol error, not a candidate.
    response = [42] * 4096
    for index in [1088, 2619, 3831]:
        response[index] = 151645
    for index in [1090, 2621, 3833]:
        response[index] = 151644
    meta = drkernel.stopping_metadata(response, [151643, 151645], 4096)
    assert meta['finish_reason'] == 'continued_after_eos'
    assert meta['first_eos_position'] == 1088
    assert meta['continued_after_eos']
    assert not meta['ended_with_eos']
    record = {'status': 'started', **meta}
    raw = 'Some source followed by a fabricated conversation'
    with pytest.raises(drkernel.ResponseError) as exc:
        drkernel.save_response(tmp_path, raw, record)
    assert exc.value.code == 'continued_after_eos'
    assert (tmp_path / 'response.txt').read_text() == raw
    assert not (tmp_path / 'candidate.py').exists()


@pytest.mark.parametrize('eos', [None, [151643], [151643, 151645]])
def test_valid_eos_configurations(eos):
    class Tokenizer:
        unk_token_id = 999
        def convert_tokens_to_ids(self, token):
            return 151645
    expected = [151645] if eos is None else list(dict.fromkeys([*eos, 151645]))
    assert drkernel.effective_eos_ids(eos, Tokenizer()) == expected


@pytest.mark.parametrize('eos,token_id,unk', [
    ([151643], None, None),
    ([151643], 151646, 151646),
    ([151643], '151645', None),
    ([-1], 151645, None),
    (['151643'], 151645, None),
    ('151643', 151645, None),
])
def test_invalid_chat_terminator_or_eos_fails_closed(eos, token_id, unk):
    class Tokenizer:
        unk_token_id = unk
        def convert_tokens_to_ids(self, token):
            return token_id
    with pytest.raises(drkernel.ResponseError) as e:
        drkernel.effective_eos_ids(eos, Tokenizer())
    assert e.value.code in ('missing_message_end_token', 'invalid_eos_config')
