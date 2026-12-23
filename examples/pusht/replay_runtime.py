"""Replay a recorded PushT success from a freshly reset, stationary simulator."""
import json

from pusht_resources import pusht_environment
import numpy as np


def require_state(actual, expected, label):
    if np.shape(actual) != np.shape(expected) or not np.allclose(actual, expected, rtol=0, atol=1e-5):
        raise ValueError(f"{label}: simulator state differs from the demonstration")


def replay(record, seed=None):
    env = pusht_environment(record["max_steps"], observed=record.get("observation_source") == "camera")
    try:
        state = env.reset({0: record["seed"] if seed is None else seed})["pose"]
        require_state(state, record["initial_state"], "Before first action")
        for index, row in enumerate(record["steps"], start=1):
            require_state(state, row["before"], f"Before step {index}")
            x, y = row["action"]
            snapshot, feedback = env.act(dict(x=x, y=y))
            state = snapshot["pose"]
            success, truncated = feedback.success, feedback.truncated
            require_state(state, row["after"], f"After step {index}")
            coverage = snapshot["coverage_pct"]
            require_state(coverage, row["coverage"], f"Coverage at step {index}")
            last = index == len(record["steps"])
            if bool(success) != last or (truncated and not last):
                raise ValueError(f"Unexpected termination at step {index}")
        return dict(seed=record["seed"], steps=index, coverage=coverage, success=bool(success))
    finally:
        env.close()
