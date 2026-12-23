"""Replay a recorded PushT success from a freshly reset, stationary simulator."""
import json

import gym_pusht  # register gym_pusht/PushT-v0
import gymnasium as gym
import numpy as np


def require_state(actual, expected, label):
    if np.shape(actual) != np.shape(expected) or not np.allclose(actual, expected, rtol=0, atol=1e-5):
        raise ValueError(f"{label}: simulator state differs from the demonstration")


def replay(record, seed=None):
    env = gym.make("gym_pusht/PushT-v0", obs_type="state", max_episode_steps=record["max_steps"])
    try:
        state, _ = env.reset(seed=record["seed"] if seed is None else seed)
        require_state(state, record["initial_state"], "Before first action")
        for index, row in enumerate(record["steps"], start=1):
            require_state(state, row["before"], f"Before step {index}")
            action = np.asarray(row["action"], dtype=env.action_space.dtype)
            if not env.action_space.contains(action):
                raise ValueError(f"Invalid target at step {index}")
            state, _, success, truncated, info = env.step(action)
            require_state(state, row["after"], f"After step {index}")
            coverage = 100 * float(info["coverage"])
            require_state(coverage, row["coverage"], f"Coverage at step {index}")
            last = index == len(record["steps"])
            if bool(success) != last or (truncated and not last):
                raise ValueError(f"Unexpected termination at step {index}")
        return dict(seed=record["seed"], steps=index, coverage=coverage, success=bool(success))
    finally:
        env.close()
