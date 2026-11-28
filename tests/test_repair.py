"""repair_diff: string-style ops from small models become typed ops; unrecoverable ones stay invalid."""
import pytest

from sicas.scaffold import DiffError, Scaffold, apply_diff, repair_diff


def _sc():
    return Scaffold.initial() if hasattr(Scaffold, "initial") else Scaffold()


def test_string_op_with_key_is_repaired():
    d, n = repair_diff({"ops": ["add_rule{text: 'Ensure the final solution contains a return statement.'}"]})
    assert n == 1
    assert d["ops"][0] == {"op": "add_rule", "text": "Ensure the final solution contains a return statement."}
    assert "Ensure the final solution" in apply_diff(_sc(), d).rules[-1]


def test_string_op_without_key_is_repaired():
    d, n = repair_diff({"ops": ["add_rule{Handle empty input.}"]})
    assert n == 1 and d["ops"][0]["text"] == "Handle empty input."


def test_wrapped_object_is_repaired():
    d, n = repair_diff({"ops": [{"add_rule": {"text": "Be careful."}}, {"add_memory": "Read the prompt."}]})
    assert n == 2 and d["ops"][0] == {"op": "add_rule", "text": "Be careful."}
    assert d["ops"][1] == {"op": "add_memory", "text": "Read the prompt."}


def test_placeholder_without_content_is_not_repaired():
    d, n = repair_diff({"ops": ["add_rule{text}"]})
    assert n == 0
    with pytest.raises(DiffError):
        apply_diff(_sc(), d)


def test_valid_and_unknown_ops_untouched():
    good = {"ops": [{"op": "add_rule", "text": "x"}]}
    assert repair_diff(good) == (good, 0)
    d, n = repair_diff({"ops": ["rm_rf{text: 'x'}"]})
    assert n == 0
    with pytest.raises(DiffError):
        apply_diff(_sc(), d)
