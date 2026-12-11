from sicas.reflection import SYSTEM, system_prompt
from sicas.scaffold import COMPONENTS, OP_COMPONENT


def test_default_prompt_unchanged():
    assert system_prompt(COMPONENTS) == SYSTEM


def test_memory_only_prompt_names_only_memory_ops():
    p = system_prompt(("memory",))
    assert "add_memory{text}" in p
    assert "add_rule" not in p and "set_retrieval" not in p   # no forbidden op or example left
    assert '"op": "add_memory"' in p


def test_every_component_has_a_valid_example():
    import json
    from sicas.reflection import EXAMPLES
    for c in COMPONENTS:
        assert OP_COMPONENT[json.loads(EXAMPLES[c])["op"]] == c
