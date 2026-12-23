"""Run independent evaluators on a common episode result without combining their verdicts."""
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from cap_harness.resource_environment import Feedback


def evaluate_episode(evidence: Mapping[str, Any],
                     evaluators: Iterable[Callable[[Mapping[str, Any]], Feedback]]) -> list[Feedback]:
    """Each evaluator owns its evidence requirements and may return uncertain."""
    results = []
    for evaluate in evaluators:
        feedback = evaluate(evidence)
        if feedback.scope != "episode":
            raise ValueError("An episode evaluator must return episode feedback")
        results.append(feedback)
    return results
