"""Screen successful three-push finishes on independent recorded PushT endgames."""
import argparse
import json
from pathlib import Path

import numpy as np

from direct import ProgramExecutor, ToolRegistry, gym
from experience_memory import vector
from macro_store import program


def episodes(folder):
    for path in sorted(folder.glob("*/report.json")):
        report = json.loads(path.read_text())
        if report.get("review"):
            rows = [json.loads(line) for line in path.with_name("trajectory.jsonl").read_text().splitlines()]
            yield report, rows


def key(report, rows, i):
    coverage = rows[i-1]["coverage"] if i else report["initial_pct"]
    return vector(rows[i]["before"], coverage, rows[:i], report["initial_pct"])


def test(report, rows, i, offsets):
    env = gym.make("gym_pusht/PushT-v0", obs_type="state", max_episode_steps=100)
    try:
        state, _ = env.reset(seed=report["seed"])
        for row in rows[:i]:
            state, *_ = env.step(np.asarray(row["action"], dtype=env.action_space.dtype))
        assert np.allclose(state, rows[i]["before"])
        coverage = 100 * env.unwrapped._get_coverage()
        start = coverage
        registry = ToolRegistry(shared_public_names={"push"})

        @registry.register(name="push", layer="control", capability="push", public=True)
        def push(dx, dy):
            nonlocal state, coverage
            action = np.asarray(state[2:4] + [dx, dy], dtype=env.action_space.dtype)
            if not env.action_space.contains(action):
                return True
            previous = coverage
            state, _, done, timeout, info = env.step(action)
            coverage = 100 * info["coverage"]
            return bool(done or timeout or coverage < previous - 2)

        script = program(offsets)
        result = ProgramExecutor(registry).execute_program(script)
        if not result.ok:
            raise RuntimeError(result.error)
        return dict(start=start, final=coverage, success=coverage>95, calls=len(result.calls))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("training", "evaluation", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    library = []
    seen = set()
    for report, rows in episodes(args.training):
        seen.add(report["seed"])
        i = len(rows)-3
        if report["task_success"] and i>0 and rows[i-1]["coverage"] >= 65:
            offsets = [(np.array(r["action"])-r["before"][2:4]).tolist() for r in rows[i:]]
            library.append((key(report, rows, i), offsets, report["seed"]))
    trials = []
    for report, rows in episodes(args.evaluation):
        if report["seed"] in seen:
            raise ValueError("Overlapping training and evaluation seeds")
        for i in range(1,len(rows)-2):
            if rows[i-1]["coverage"] < 65 or not library:
                continue
            query = key(report, rows, i)
            distances = [float(np.linalg.norm(query-k)) for k, _, _ in library]
            j = int(np.argmin(distances))
            if distances[j] <= 2.5:
                _, offsets, source = library[j]
                trial = test(report, rows, i, offsets)
                trials.append(dict(seed=report["seed"], step=i+1, source=source,
                                   distance=distances[j], recorded_final=rows[i+2]["coverage"], **trial))
                break
    data = dict(candidates=len(library), trials=trials)
    args.out.write_text(json.dumps(data, indent=2))
    print(json.dumps(data))
