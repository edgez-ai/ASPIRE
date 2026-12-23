"""Transport-independent action, observation and feedback contracts."""
from dataclasses import asdict, dataclass, field
from typing import Protocol, Literal


@dataclass(frozen=True)
class Feedback:
    scope: Literal["step", "episode"]
    source: str
    step: int
    verdict: Literal["positive", "negative", "uncertain"]
    success: bool
    terminated: bool
    truncated: bool
    score: float | None = None
    metrics: dict = field(default_factory=dict)
    reason: str = ""

    def payload(self):
        return asdict(self)


class Evaluator(Protocol):
    def evaluate(self, before, action, after, *, step, terminated, truncated) -> Feedback: ...


@dataclass(frozen=True)
class Resource:
    endpoint: str
    path: str


class ResourceTransport(Protocol):
    def read(self, resource: Resource): ...
    def execute(self, resource: Resource, arguments: dict): ...
    def close(self): ...


@dataclass(frozen=True)
class Binding:
    capabilities: Resource
    reset: Resource
    act: Resource
    observations: dict[str, Resource]
    # Maps names from the action space to numeric LwM2M Execute argument IDs.
    arguments: dict[str, int]


class ResourceEnvironment:
    def __init__(self, transport: ResourceTransport, binding: Binding, evaluator: Evaluator):
        self.transport = transport
        self.binding = binding
        self.evaluator = evaluator
        self.previous = None
        self.step = 0
        self.ended = False

    def describe(self):
        return self.transport.read(self.binding.capabilities)

    def observe(self, name):
        return self.transport.read(self.binding.observations[name])

    def reset(self, arguments):
        self.transport.execute(self.binding.reset, arguments)
        self.previous = self.observe("state")
        self.step = 0
        self.ended = False
        return self.previous

    def act(self, action):
        if self.previous is None or self.ended:
            raise RuntimeError("Action requires an active episode")
        if action.keys() != self.binding.arguments.keys():
            raise ValueError("Action fields do not match the device contract")
        arguments = {self.binding.arguments[k]: v for k, v in action.items()}
        self.transport.execute(self.binding.act, arguments)
        after = self.observe("state")
        self.step += 1
        self.ended = after["terminated"] or after["truncated"]
        feedback = self.evaluator.evaluate(self.previous, action, after, step=self.step,
            terminated=after["terminated"], truncated=after["truncated"])
        self.previous = after
        return after, feedback

    def close(self):
        self.transport.close()
