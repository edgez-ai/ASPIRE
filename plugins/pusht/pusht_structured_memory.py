"""Structured-state adapter for the standard PushT goal."""
import hashlib
import json

from cap_harness.structured_memory import StructuredMemory
from experience_memory import ExperienceMemory, GOAL, WINDOW, stalled_repeat, vector


def describe(state, coverage, history, initial, goal=GOAL):
    # Reuse the original block-frame contact offset, periodic heading and motion history.
    features = vector(state, coverage, history, initial, goal).tolist()
    x, y = features[:2]
    side = ("+x" if x >= 0 else "-x") if abs(x) >= abs(y) else ("+y" if y >= 0 else "-y")
    return f"push:{side}", features


class PushTStructuredMemory:
    mode = "structured"
    validate_reviews = staticmethod(ExperienceMemory.validate_reviews)

    def __init__(self, path, **options):
        self.store = StructuredMemory(path, "pusht_observed_standard_goal", **options)
        self.goal = None
        self.path = self.store.path
        self.min_weight = self.store.min_weight
        self.max_distance = self.store.max_distance

    def recall(self, state, coverage, history, initial, seed):
        return self.store.recall(*describe(state, coverage, history, initial, self.goal), exclude_episode=str(seed))

    def remember(self, folder, report, *, reindex=False):
        if report.get("observation_source") != "camera":
            raise ValueError("Reobserve legacy trajectories before importing camera experience")
        raw = (folder/"trajectory.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if not report["program_ok"] or not rows or len(rows) != report["steps"]:
            raise ValueError("Incomplete PushT trajectory")
        episode = hashlib.sha256(raw).hexdigest()
        reviews = [] if reindex else report.get("weight_reviews", [])
        self.validate_reviews(rows, reviews)
        for i, row in enumerate(rows):
            start = rows[i-1]["coverage"] if i else report["initial_pct"]
            clip = rows[i:i+WINDOW]
            change = clip[-1]["coverage"] - start
            stalled = stalled_repeat(clip, start)
            if abs(change) < .01 and not stalled:
                continue
            doc = dict(actions=[r["action"] for r in clip], change_pp=change, stalled=stalled,
                       after=clip[-1]["after"], seed=report["seed"])
            lesson = report.get("next_lesson")
            if lesson and lesson["first_step"] <= clip[-1]["step"] and lesson["last_step"] >= row["step"]:
                doc["lesson"] = lesson
            phase, features = describe(row["before"], start, rows[max(0,i-WINDOW-1):i], report["initial_pct"], report["observed_goal"])
            self.store.remember(f"{episode}:{row['step']}", phase, features, doc, change > 0 and not stalled,
                                str(report["seed"]))
        for review in reviews:
            self.store.review(review["id"], episode, review["verdict"])


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Reindex original PushT episode folders from pre-action state")
    parser.add_argument("database", type=Path)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    memory = PushTStructuredMemory(args.database)
    for folder in args.episodes:
        report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
        memory.remember(folder, report, reindex=True)
    print(f"{memory.store.collection.count()} cases")
