"""Random post-action audits. Device adapters provide observation and comparison."""
import random


class ExecutionAudit:
    def __init__(self, probability, seed=None):
        if not 0 <= probability <= 1:
            raise ValueError("Audit probability must be between zero and one")
        self.probability = probability
        self.seed = random.SystemRandom().getrandbits(63) if seed is None else seed
        self.random = random.Random(self.seed)
        self.steps = 0
        self.samples = []

    def after_action(self, expected, observe, compare):
        self.steps += 1
        if self.random.random() >= self.probability:
            return
        verdict, measured = compare(expected, observe())
        if verdict not in ("matched", "deviation", "uncertain"):
            raise ValueError("Invalid audit verdict")
        self.samples.append(dict(step=self.steps, expected=expected, measured=measured, verdict=verdict))
        if verdict == "deviation":
            raise RuntimeError(f"Observed deviation after action {self.steps}")

    def report(self):
        return dict(probability=self.probability, seed=self.seed,
                    actions=self.steps, samples=self.samples)
