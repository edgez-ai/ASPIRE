import pytest

from cap_harness.parameterized_skill import learn_steps
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor


def demo(parameters, *calls):
    return {"parameters": parameters, "steps": [
        {"capability": name, "arguments": args} for name, args in calls
    ]}


def test_learn_and_compose_lighting_skills():
    registry = ToolRegistry(shared_public_names={"write_level", "illuminate", "light_pair"})
    readings = {}

    @registry.register(name="write_level", layer="control", capability="dim", public=True)
    def write_level(channel, level):
        readings[channel] = level

    examples = [demo({"zone": zone}, ("write_level", {"channel": zone, "level": 80}))
                for zone in ("hall", "office")]
    registry.learn_skill("illuminate", examples)

    pairs = [demo({"first": a, "second": b},
                  ("illuminate", {"zone": a}), ("illuminate", {"zone": b}))
             for a, b in [("hall", "office"), ("lab", "store")]]
    registry.learn_skill("light_pair", pairs)
    result = ProgramExecutor(registry).execute_program("light_pair('east', 'west')")
    assert result.ok and readings == {"east": 80, "west": 80}
    assert [call.tool for call in result.calls] == [
        "write_level", "illuminate", "write_level", "illuminate", "light_pair"
    ]
    assert [call.index for call in result.calls] == list(range(5))


def test_ambiguous_examples_require_independent_variation():
    with pytest.raises(ValueError, match="unique binding"):
        learn_steps([demo({"a": i, "b": i}, ("write", {"value": i})) for i in [3, 5]])


def test_failed_child_stops_sequence():
    registry = ToolRegistry(shared_public_names={"check", "sequence"})

    @registry.register(name="check", layer="control", capability="check", public=True)
    def check(value):
        if not value:
            raise ValueError("unavailable")

    registry.register_skill("sequence", [], [
        {"capability": "check", "arguments": {"value": {"literal": x}}} for x in [False, True]
    ])
    result = ProgramExecutor(registry).execute_program("sequence()")
    assert not result.ok
    assert [(c.tool, c.ok) for c in result.calls] == [("check", False), ("sequence", False)]
