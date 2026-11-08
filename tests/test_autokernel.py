import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from autokernel.__main__ import run
from autokernel.ollama import extract_source
from autokernel.static import feedback, validate


SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + i, mask=i < n)
    tl.store(y + i, values * values + 2 * values + 1, mask=i < n)

def candidate(x):
    y = torch.empty_like(x)
    kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)
    return y
"""


class StaticTests(unittest.TestCase):
    def codes(self, source):
        return {issue.code for issue in validate(source)}

    def test_expected_kernel(self):
        self.assertEqual(validate(SOURCE), [])
        alternate = SOURCE.replace("import triton.language as tl", "from triton import language as tl")
        self.assertEqual(validate(alternate), [])

    def test_reports_syntax_line(self):
        issues = validate("import torch\ndef candidate(:")
        self.assertEqual([(issue.code, issue.line) for issue in issues], [("syntax", 2)])
        self.assertIn("Line 2", feedback(issues))

    def test_checks_import_origin_and_module_statements(self):
        source = SOURCE.replace("import torch", "import os as torch") + "\nraise RuntimeError()"
        self.assertEqual(self.codes(source), {"unexpected_import", "missing_import", "module_statement"})

    def test_requires_wrapper_signature_and_launch(self):
        source = SOURCE.replace("candidate(x)", "candidate(x, y=None)").replace("kernel[(", "unknown[(")
        self.assertEqual(self.codes(source), {"wrapper_signature", "launch"})

    def test_requires_vector_operations_in_launched_kernel(self):
        source = SOURCE.replace("tl.arange(0, BLOCK)", "0").replace("tl.load", "other.load")
        source += "\ndef unrelated():\n    tl.arange(0, 256)\n    tl.load(None)\n"
        self.assertEqual(self.codes(source), {"missing_arange", "missing_load"})

    def test_requires_explicit_masks(self):
        source = SOURCE.replace(", mask=i < n", "")
        self.assertEqual([issue.code for issue in validate(source)], ["mask", "mask"])


    def test_rejects_nested_tuple_grid(self):
        source = SOURCE.replace(
            "    kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)",
            "    grid = (triton.cdiv(x.numel(), 256),)\n    kernel[(grid,)](x, y, x.numel(), 256)",
        )
        self.assertIn("nested_grid", self.codes(source))

    def test_accepts_grid_tuple_variable_without_extra_tuple(self):
        source = SOURCE.replace(
            "    kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)",
            "    grid = (triton.cdiv(x.numel(), 256),)\n    kernel[grid](x, y, x.numel(), 256, num_warps=4)",
        )
        self.assertEqual(validate(source), [])

    def test_rejects_unknown_launch_keyword(self):
        source = SOURCE.replace(
            "kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)",
            "kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), block=256)",
        )
        self.assertIn("launch_keyword", self.codes(source))

    def test_rejects_invalid_tensor_ptr_method(self):
        source = SOURCE.replace(
            "(x, y, x.numel(), 256)\n    return y",
            "(x.contiguous().ptr(), y, x.numel(), 256)\n    return y",
        )
        self.assertIn("tensor_ptr", self.codes(source))

    def test_rejects_mask_argument_on_tl_exp(self):
        source = SOURCE.replace(
            "values * values + 2 * values + 1",
            "tl.exp(values, mask=i < n)",
        )
        self.assertIn("unsupported_triton_keyword", self.codes(source))

    def test_extracts_complete_markdown_fence(self):
        fenced = "```python\n" + SOURCE + "```"
        self.assertEqual(extract_source(fenced), SOURCE)
        self.assertIn("extra prose", extract_source(fenced + "\nextra prose"))


class LoopTests(unittest.TestCase):
    def run_case(self, request, budget, seed=None):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            seed_file = None
            if seed is not None:
                seed_file = root / "seed.py"
                seed_file.write_text(seed, encoding="utf-8")
            args = SimpleNamespace(runs_dir=root / "runs", model="test", timeout=1,
                                   seed=seed_file, max_attempts=budget)
            result = run(args, request)
            run_dir, = args.runs_dir.iterdir()
            events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
            snapshots = [path.read_text() for path in sorted(run_dir.glob("*.py"))]
            if seed_file:
                self.assertEqual(seed_file.read_text(), seed)
            return result, events, snapshots

    def test_seed_repair_logs_both_snapshots_and_does_not_execute(self):
        seed = "raise RuntimeError('executed')\n"
        request = Mock(return_value=SOURCE)
        result, events, snapshots = self.run_case(request, 3, seed=seed)
        self.assertEqual((result, snapshots), (0, [seed, SOURCE]))
        self.assertEqual(events[-1]["status"], "static_pass")
        request.assert_called_once()
        self.assertIn("[module_statement]", request.call_args.args[0])

    def test_stops_at_budget(self):
        request = Mock(return_value="invalid(")
        result, events, snapshots = self.run_case(request, 2)
        self.assertEqual((result, request.call_count, len(snapshots)), (1, 2, 2))
        self.assertEqual(events[-1]["status"], "attempts_exhausted")

    def test_logs_request_failure(self):
        result, events, snapshots = self.run_case(Mock(side_effect=TimeoutError("timed out")), 2)
        self.assertEqual((result, snapshots), (2, []))
        self.assertEqual(events[-1]["status"], "error")


class ExtractionPolicyTests(unittest.TestCase):
    def test_optional_single_block_preserves_code(self):
        fence = chr(96) * 3
        response = "Explanation\n" + fence + "python\n" + SOURCE + fence + "\nMore prose"
        self.assertEqual(extract_source(response, allow_surrounding_prose=True), SOURCE)
        self.assertIn("More prose", extract_source(response))

    def test_ambiguous_and_incomplete_fences_are_not_selected(self):
        fence = chr(96) * 3
        responses = [
            fence + "python\n" + SOURCE,
            fence + "python\n" + SOURCE + fence + "\n" + fence + "python\n" + SOURCE + fence,
            fence + "bash\necho hello\n" + fence,
        ]
        for response in responses:
            with self.subTest(response=response):
                self.assertEqual(extract_source(response, allow_surrounding_prose=True), response.strip() + "\n")
