"""Regression: a reply with the full solution in a ```python block plus a `finish` action
used to lose the code (the JSON action won, the block was never written)."""
from pathlib import Path

from sicas.agent import Agent, code_block, normalize_action
from sicas.llm import CostMeter, LLMResponse
from sicas.sandbox import LocalSandbox
from sicas.scaffold import Scaffold
from sicas.tasks import Task

GOOD = "def add(a, b):\n    return a + b\n"


class Scripted:
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, system, messages, seed=0):
        return LLMResponse(self.replies.pop(0), 1, 1)


def _task():
    return Task(id="t", prompt="def add(a, b):\n    pass\n", entry_point="add",
                visible_tests="assert add(1, 2) == 3", hidden_tests="assert add(2, 2) == 4")


def _solve(tmp_path: Path, replies):
    return Agent(Scripted(replies), LocalSandbox(), Scaffold(), CostMeter()).solve(_task(), tmp_path)


def test_block_plus_finish_keeps_the_code(tmp_path):
    tr = _solve(tmp_path, [f"```python\n{GOOD}```\n\n```json\n{{\"tool\": \"finish\"}}\n```"])
    assert tr.finished and "return a + b" in tr.solution


def test_block_plus_write_file_without_args(tmp_path):
    reply = f'```python\n{GOOD}```\n{{"tool": "write_file", "path": "solution.py", "content": "x\\ny"}}'
    tr = _solve(tmp_path, [reply, '{"tool": "finish"}'])
    assert "return a + b" in tr.solution  # the malformed duplicate must not overwrite the block


def test_block_only_then_finish(tmp_path):
    tr = _solve(tmp_path, [f"```python\n{GOOD}```", '{"tool": "finish"}'])
    assert tr.finished and "return a + b" in tr.solution


def test_valid_json_write_file_is_still_used(tmp_path):
    tr = _solve(tmp_path, ['{"tool": "write_file", "args": {"path": "solution.py", '
                           '"content": "def add(a, b):\n    return b + a\n"}}', '{"tool": "finish"}'])
    assert "return b + a" in tr.solution


def test_block_without_entry_point_is_ignored(tmp_path):
    tr = _solve(tmp_path, ["```python\nprint('hi')\n```\n{\"tool\": \"finish\"}"])
    assert "pass" in tr.solution  # starter untouched


def test_helpers():
    assert normalize_action({"tool": "write_file", "path": "a", "content": "b"}) == {
        "tool": "write_file", "args": {"path": "a", "content": "b"}}
    assert code_block("```python\ndef f(:\n```", "f") is None
