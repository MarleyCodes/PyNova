"""PyNova rename compatibility: no model downloads or generated-code execution."""
import json
import subprocess
import sys


def _profile(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "profile"],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_branded_cli_preserves_legacy_model_profile():
    branded = _profile("pynova")
    legacy = _profile("autokernel")
    assert branded == legacy
    assert branded["model"] == "hkust-nlp/drkernel-8b"
    assert branded["interface"] == "ModelNew"
