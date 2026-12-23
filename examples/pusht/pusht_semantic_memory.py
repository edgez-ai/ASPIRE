"""Semantic-memory adapter for the standard PushT goal."""
import hashlib
import json

from cap_harness.semantic_memory import SemanticMemory
from experience_memory import ExperienceMemory, GOAL, WINDOW, stalled_repeat


def describe(state, coverage, history):
    px, py, bx, by, angle = state
    return (f"Push T block onto goal. Pusher relative to block XY [{px-bx:.0f},{py-by:.0f}], "
            f"goal minus block XY [{GOAL[0]-bx:.0f},{GOAL[1]-by:.0f}], "
            f"block heading {angle:.2f} rad, goal heading {GOAL[2]:.2f} rad, "
            f"coverage {coverage:.1f} percent. Prior coverage percentages: "
            f"{[round(r['coverage'], 1) for r in history[-WINDOW:]]}.")


class PushTSemanticMemory:
    validate_reviews = staticmethod(ExperienceMemory.validate_reviews)

    def __init__(self, path, **options):
        self.store = SemanticMemory(path, "pusht_standard_goal", **options)
        self.path = self.store.path
        self.min_weight = self.store.min_weight
        self.max_distance = self.store.max_distance

    def recall(self, state, coverage, history, initial, seed):
        return self.store.recall("push", describe(state, coverage, history), exclude_episode=str(seed))

    def remember(self, folder, report):
        raw = (folder/"trajectory.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if not report["program_ok"] or not rows or len(rows) != report["steps"]:
            raise ValueError("Incomplete PushT trajectory")
        episode = hashlib.sha256(raw).hexdigest()
        reviews = report.get("weight_reviews", [])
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
            text = describe(row["before"], start, rows[max(0,i-WINDOW):i])
            self.store.remember(f"{episode}:{row['step']}", "push", text, doc, change > 0 and not stalled,
                                str(report["seed"]))
        for review in reviews:
            self.store.review(review["id"], episode, review["verdict"])
