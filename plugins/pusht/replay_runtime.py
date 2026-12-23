"""Replay a recorded PushT success from a freshly reset, stationary simulator."""
import json

from cap_harness.execution_audit import ExecutionAudit, add_sampling_argument
from pusht_resources import pusht_environment
import numpy as np


def require_state(actual, expected, label):
    if np.shape(actual) != np.shape(expected) or not np.allclose(actual, expected, rtol=0, atol=1e-5):
        raise ValueError(f"{label}: simulator state differs from the demonstration")


def compare_step(expected, snapshot):
    pose = snapshot["pose"]
    coverage = snapshot["coverage_pct"]
    matched = (np.shape(pose) == np.shape(expected["after"])
               and np.allclose(pose, expected["after"], rtol=0, atol=1e-5)
               and np.isclose(coverage, expected["coverage"], rtol=0, atol=1e-5))
    return ("matched" if matched else "deviation"), dict(pose=pose, coverage=coverage)


def replay(record, seed=None, *, observation_sample_rate=1., audit_seed=None):
    audit = ExecutionAudit(observation_sample_rate, audit_seed)
    env = pusht_environment(record["max_steps"], observed=record.get("observation_source") == "camera")
    try:
        state = env.reset({0: record["seed"] if seed is None else seed})["pose"]
        require_state(state, record["initial_state"], "Before first action")
        for index, row in enumerate(record["steps"], start=1):
            if index == 1 or audit.probability == 1:
                require_state(state, row["before"], f"Before step {index}")
            x, y = row["action"]
            snapshot, feedback = env.act(dict(x=x, y=y))
            state = snapshot["pose"]
            success, truncated = feedback.success, feedback.truncated
            coverage = snapshot["coverage_pct"]
            last = index == len(record["steps"])
            audit.after_action(dict(after=row["after"], coverage=row["coverage"]),
                               lambda: snapshot, compare_step)
            if last:
                require_state(state, row["after"], "Final pose")
                require_state(coverage, row["coverage"], "Final coverage")
            if bool(success) != last or (truncated and not last):
                raise ValueError(f"Unexpected termination at step {index}")
        return dict(seed=record["seed"], steps=index, coverage=coverage, success=bool(success), audit=audit.report())
    finally:
        env.close()
