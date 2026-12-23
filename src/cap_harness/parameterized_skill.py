"""Parameterize ordered capability calls using named inputs and additive offsets.

Bindings and literals are JSON data. Resource addresses, units, action safety,
demonstration segmentation and success predicates belong to the adapter.
"""
from copy import deepcopy
from inspect import Parameter, Signature, signature
from math import isfinite


def _vector(value):
    if not isinstance(value, (tuple, list)) or not value or not all(
        type(item) in (float, int) and isfinite(item) for item in value
    ):
        raise ValueError("Expected a non-empty finite numeric vector")
    return value


def relative_argument(observed, reference, parameters):
    """Encode an observed vector relative to a caller-selected reference."""
    point = _vector(observed)
    origin = _vector(parameters[reference])
    if len(point) != len(origin):
        raise ValueError(f"Dimension mismatch for {reference}")
    return {"parameter": reference, "offset": [x-y for x, y in zip(point, origin)]}


def _bind(spec, parameters):
    if not isinstance(spec, dict):
        raise ValueError("Expected a literal or parameter argument")
    if set(spec) == {"literal"}:
        return deepcopy(spec["literal"])
    if set(spec) not in ({"parameter"}, {"parameter", "offset"}):
        raise ValueError("Unknown argument specification")
    value = parameters[spec["parameter"]]
    if "offset" not in spec:
        return deepcopy(value)
    origin, offset = _vector(value), _vector(spec["offset"])
    if len(origin) != len(offset):
        raise ValueError(f"Dimension mismatch for {spec['parameter']}")
    return list(_vector([x+y for x, y in zip(origin, offset)]))


def run_skill(steps, parameters, capabilities, on_step=None):
    """Resolve the whole template before dispatching its first command."""
    calls = []
    for step in steps:
        handler = capabilities[step["capability"]]
        arguments = {name: _bind(spec, parameters) for name, spec in step["arguments"].items()}
        calls.append((handler, arguments))
    for handler, arguments in calls:
        result = handler(**arguments)
        if getattr(result, "ok", True) is False:
            raise RuntimeError(f"Capability failed: {getattr(result, 'error', result)}")
        if on_step is not None:
            on_step()

class CompositeSkill:
    """A named sequence whose dependencies are fixed at registration time."""

    def __init__(self, registry, parameters, steps):
        self.__signature__ = Signature(
            Parameter(name, Parameter.POSITIONAL_OR_KEYWORD) for name in parameters
        )
        self._steps = deepcopy(list(steps))
        self._tools = {}
        for step in self._steps:
            name = step["capability"]
            spec = registry.get_spec(name)
            if not spec.public:
                raise ValueError(f"Skill dependency must be public: {name}")
            arguments = step["arguments"]
            signature(spec.function).bind(**arguments)
            for binding in arguments.values():
                if "parameter" in binding and binding["parameter"] not in self.__signature__.parameters:
                    raise ValueError(f"Unknown skill parameter: {binding['parameter']}")
            self._tools[name] = spec.function

    def invoke(self, wrap, args, kwargs):
        values = self.__signature__.bind(*args, **kwargs).arguments
        tools = {name: wrap(name, fn) for name, fn in self._tools.items()}
        run_skill(self._steps, values, tools)

    def __call__(self, *args, **kwargs):
        self.invoke(lambda name, fn: fn, args, kwargs)

def learn_steps(demonstrations):
    """Infer a fixed call sequence from aligned, verified demonstrations.

    Each example has named parameters and concrete steps (capability, arguments).
    Input variation identifies references. Ambiguity or unsupported variation
    requires more demonstrations or a domain-specific abstraction.
    """
    demos = list(demonstrations)
    if len(demos) < 2:
        raise ValueError("Provide at least two demonstrations")
    first = demos[0]
    layout = [(step["capability"], set(step["arguments"])) for step in first["steps"]]
    if not layout:
        raise ValueError("Empty demonstration")
    for demo in demos:
        if (demo["parameters"].keys() != first["parameters"].keys()
                or [(s["capability"], set(s["arguments"])) for s in demo["steps"]] != layout):
            raise ValueError("Demonstrations must share parameters and call structure")

    def infer(values):
        if all(value == values[0] for value in values):
            return {"literal": deepcopy(values[0])}
        candidates = []
        for name in first["parameters"]:
            inputs = [demo["parameters"][name] for demo in demos]
            if inputs == values:
                candidates.append({"parameter": name})
                continue
            try:
                offsets = [relative_argument(value, name, demo["parameters"])["offset"]
                           for value, demo in zip(values, demos)]
            except ValueError:
                continue
            if all(len(row) == len(offsets[0]) and
                   all(abs(x-y) <= 1e-9 for x, y in zip(row, offsets[0])) for row in offsets):
                candidates.append({"parameter": name, "offset": offsets[0]})
        if len(candidates) != 1:
            raise ValueError("Cannot identify a unique binding; vary the demonstration inputs")
        return candidates[0]

    return [{"capability": step["capability"],
             "arguments": {key: infer([d["steps"][i]["arguments"][key] for d in demos])
                           for key in step["arguments"]}}
            for i, step in enumerate(first["steps"])]
