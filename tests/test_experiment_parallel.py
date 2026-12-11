"""Parallel jobs give the same results as serial ones, and an interrupted run resumes."""
import json

import pytest

from sicas.experiment import run_experiment
from sicas.mock import MockLLM
from sicas.sandbox import LocalSandbox
from sicas.tasks import load_toy

TASKS = load_toy()


def _run(out, **kw):
    logs = []
    s = run_experiment(TASKS, MockLLM(TASKS), LocalSandbox(), out, methods=("fixed", "gated"),
                       seeds=(0, 1), generations=2, n_candidates=2, log=logs.append, **kw)
    return s, logs


def test_parallel_equals_serial(tmp_path):
    s1, _ = _run(tmp_path / "a", jobs=1)
    s2, _ = _run(tmp_path / "b", jobs=4)
    assert json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True)


def test_resume_skips_finished_jobs(tmp_path):
    s1, _ = _run(tmp_path, jobs=2)
    s2, logs = _run(tmp_path, jobs=2)
    assert sum("resumed" in m for m in logs) == 4
    assert json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True)


def test_failed_job_is_reported_but_others_are_saved(tmp_path):
    class Boom(MockLLM):
        def chat(self, system, messages, seed=0):
            if "seed=1" in str(messages[0]["content"]) or seed == 1:
                raise ConnectionError("tunnel died")
            return super().chat(system, messages, seed)

    with pytest.raises(RuntimeError, match="re-run to resume"):
        run_experiment(TASKS, Boom(TASKS), LocalSandbox(), tmp_path, methods=("fixed",), seeds=(0, 1),
                       generations=1, n_candidates=1, log=lambda m: None, jobs=2)
    assert (tmp_path / "fixed" / "seed0" / "result.json").exists()
    assert (tmp_path / "summary.json").exists()
