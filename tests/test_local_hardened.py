import os
import sys

from sicas.sandbox import LocalSandbox


def test_hardened_local_sandbox_still_runs_code(tmp_path):
    sb = LocalSandbox(harden=True)          # on Windows/macOS this silently degrades to plain local
    (tmp_path / "a.py").write_text("print(6*7)\n")
    r = sb.run_python(["a.py"], tmp_path, 10)
    assert r.returncode == 0 and r.stdout.strip() == "42"
    assert "local" in sb.describe() and not sb.isolated


def test_timeout_is_enforced(tmp_path):
    sb = LocalSandbox(harden=True)
    (tmp_path / "a.py").write_text("while True: pass\n")
    r = sb.run_python(["a.py"], tmp_path, 2)
    assert r.timed_out


def test_describe_reports_what_is_enforced():
    d = LocalSandbox(harden=False).describe()
    assert "no isolation" in d
    if os.name != "posix":
        assert "no isolation" in LocalSandbox(harden=True).describe()
