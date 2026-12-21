from __future__ import annotations

from ragdoll.code import code_blocks, python_code, run_tests, strip_code

ANSWER = """Here is the function:

```python
def double(x):
    return x * 2
```

```text
not python
```
It cites [f-1] and uses `items[0]`.
"""


def test_code_blocks_and_python_code():
    blocks = code_blocks(ANSWER)
    assert [b.language for b in blocks] == ["python", "text"]
    assert python_code(ANSWER) == "def double(x):\n    return x * 2\n"
    assert python_code("No code here [f-1].") is None
    assert python_code("```\nx = 1\n```") == "x = 1\n"


def test_strip_code_keeps_prose_only():
    prose = strip_code(ANSWER)
    assert "def double" not in prose and "not python" not in prose
    assert "items[0]" not in prose
    assert "[f-1]" in prose


def test_run_tests_counts_passes_failures_and_errors():
    run = run_tests(
        "def double(x):\n    return x * 2\n",
        ["assert double(2) == 4", "assert double(3) == 7", "assert triple(1) == 3"],
    )
    assert run.tests == 3 and run.passed == 1 and not run.all_passed
    assert run.results[0] == "passed"
    assert run.results[1] == "failed"
    assert run.results[2].startswith("error: NameError")
    assert run.to_dict()["all_passed"] is False


def test_run_tests_reports_code_that_does_not_load():
    run = run_tests("def broken(:\n    pass\n", ["assert True"])
    assert run.passed == 0 and run.load_error is not None
    assert run.load_error.startswith("SyntaxError")


def test_run_tests_runs_in_an_isolated_child(tmp_path):
    code = "import os\ncwd = os.getcwd()\nenv = dict(os.environ)\n"
    run = run_tests(code, [f"assert cwd != {str(tmp_path)!r}", "assert 'HOME' not in env"])
    assert run.all_passed


def test_run_tests_times_out():
    run = run_tests("while True:\n    pass\n", ["assert True"], timeout=1)
    assert run.timed_out and run.passed == 0 and run.results == ("timeout",)
