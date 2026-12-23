"""Persistent Chroma vector memory for gym-pusht/PushT-v0 at the standard goal.

Install the optional dependency in the PushT environment: pip install chromadb==1.5.9
Build: python examples/pusht/experience_memory.py DB CAMPAIGN [CAMPAIGN ...]
Run: add --memory DB to direct.py or paired.py --geometry-only.
Queries use only information available
before the action; the following three commands and outcomes are evidence.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import chromadb

import numpy as np


GOAL = (256., 256., math.pi / 4)
WINDOW = 3


def vector(state, coverage, history, initial, goal=GOAL):
    px, py, bx, by, angle = state
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = px - bx, py - by
    error = goal[2] - angle
    # Pusher in block coordinates distinguishes the two contact sides.
    values = [(dx*c + dy*s)/80, (-dx*s + dy*c)/80,
              (goal[0]-bx)/100, (goal[1]-by)/100,
              math.sin(error), math.cos(error), coverage/100]
    for lag in range(1, WINDOW + 1):
        if len(history) < lag:
            values.extend([0.] * 7)
            continue
        row = history[-lag]
        a, b = np.asarray(row["before"]), np.asarray(row["after"])
        previous = history[-lag-1]["coverage"] if len(history) > lag else initial
        values.extend([0.5, *((b[:2]-a[:2])/80), *((b[2:4]-a[2:4])/40),
                       math.atan2(math.sin(b[4]-a[4]), math.cos(b[4]-a[4])),
                       (row["coverage"]-previous)/30])
    return np.asarray(values, dtype="<f4")


def stalled_repeat(clip, start_pct):
    """Conservative PushT heuristic: three near-identical commands with negligible response."""
    if len(clip) != WINDOW:
        return False
    start = clip[0]["before"]
    for row in clip:
        end = row["after"]
        angle = math.remainder(end[4] - start[4], 2 * math.pi)
        if (math.dist(row["action"], clip[0]["action"]) > 3 or
                math.dist(end[:2], start[:2]) > 2 or math.dist(end[2:4], start[2:4]) > 1 or
                abs(angle) > .01 or abs(row["coverage"] - start_pct) > .25):
            return False
    return True


class ExperienceMemory:
    def __init__(self, path, *, min_weight=.25, max_distance=2.5):
        if not (0 <= min_weight <= 1 and math.isfinite(max_distance) and max_distance >= 0):
            raise ValueError("min_weight must be in [0,1] and max_distance finite and nonnegative")
        self.min_weight = min_weight
        self.max_distance = max_distance
        self.path = Path(path)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            "pusht_v1", embedding_function=None, configuration={"hnsw": {"space": "l2"}})

    def initialize_weights(self):
        """One-time migration for databases built before weights were recorded."""
        for offset in range(0, self.collection.count(), 512):
            batch = self.collection.get(limit=512, offset=offset, include=["metadatas"])
            missing = [i for i, m in zip(batch["ids"], batch["metadatas"]) if "weight" not in m]
            if missing:
                self.collection.update(ids=missing, metadatas=[{"weight": .5} for _ in missing])

    @staticmethod
    def validate_reviews(rows, reviews):
        seen = set()
        for review in reviews:
            key = review["id"]
            start, end = review["adopted_step"], review["observed_step"]
            if (not 1 <= start <= end <= len(rows) or key in seen or
                    key not in rows[start-1].get("adopted", []) or
                    review["verdict"] not in ("supported", "contradicted", "uncertain") or
                    not review["basis"].strip()):
                raise ValueError(f"Invalid adoption evidence for {key}")
            seen.add(key)

    def apply_reviews(self, episode, reviews):
        if not reviews:
            return
        by_id = {r["id"]: r for r in reviews}
        cases = self.collection.get(ids=list(by_id), include=["metadatas"])
        if set(cases["ids"]) != set(by_id):
            raise ValueError("Import the reviewed source episodes before applying their feedback")
        updates = []
        for key, metadata in zip(cases["ids"], cases["metadatas"]):
            votes = json.loads(metadata.get("episode_votes", "{}"))
            votes[episode] = by_id[key]["verdict"]
            wins = sum(v == "supported" for v in votes.values())
            losses = sum(v == "contradicted" for v in votes.values())
            updates.append(dict(weight=(2+wins)/(4+wins+losses), episode_votes=json.dumps(votes)))
        self.collection.update(ids=cases["ids"], metadatas=updates)

    def remember(self, folder, report):
        trajectory = (folder / "trajectory.jsonl").read_bytes()
        rows = [json.loads(line) for line in trajectory.splitlines()]
        if not report["program_ok"] or not rows or len(rows) != report["steps"]:
            raise ValueError(f"Incomplete episode at {folder}")
        episode = hashlib.sha256(trajectory).hexdigest()
        reviews = report.get("weight_reviews", [])
        self.validate_reviews(rows, reviews)
        initial = report["initial_pct"]
        lesson = report.get("next_lesson")
        keys, documents, metadatas, ids = [], [], [], []
        for i, row in enumerate(rows):
            current = initial if i == 0 else rows[i-1]["coverage"]
            clip = rows[i:i+WINDOW]
            end = clip[-1]
            stalled = stalled_repeat(clip, current)
            evidence = dict(source=folder.name, seed=report["seed"], step=row["step"], end_step=end["step"],
                            start=row["before"], actions=[r["action"] for r in clip],
                            end_state=end["after"], start_pct=current, end_pct=end["coverage"],
                            change_pp=round(end["coverage"]-current, 3),
                            episode_success=report["task_success"])
            if "adopted" in row:
                evidence["first_action_adopted_ids"] = row["adopted"]
            if stalled:
                evidence["caution"] = "Repeating this target for three steps produced negligible motion. Reassess before repeating."
            if lesson and lesson["first_step"] <= end["step"] and lesson["last_step"] >= row["step"]:
                evidence["review_advice"] = lesson
            key = vector(row["before"], current, rows[max(0,i-WINDOW-1):i], initial)
            keys.append(key.tolist())
            documents.append(json.dumps(evidence))
            metadatas.append(dict(seed=report["seed"], change_pp=evidence["change_pp"],
                                  stalled=stalled, reviewed="review_advice" in evidence))
            ids.append(f"{episode}:{row['step']}")
        previous = self.collection.get(ids=ids, include=["metadatas"])
        old = dict(zip(previous["ids"], previous["metadatas"]))
        for key, metadata in zip(ids, metadatas):
            metadata["weight"] = old.get(key, {}).get("weight", .5)
            if "episode_votes" in old.get(key, {}):
                metadata["episode_votes"] = old[key]["episode_votes"]
        self.collection.upsert(ids=ids, embeddings=keys, metadatas=metadatas, documents=documents)
        self.apply_reviews(episode, reviews)

    def recall(self, state, coverage, history, initial, seed):
        query = vector(state, coverage, history, initial).tolist()
        hits = []
        # Retrieve the nearest case, then seek contrasting measured outcomes.
        filters = [{"reviewed": True}, None, {"change_pp": {"$gt": 0}},
                   {"$or": [{"change_pp": {"$lt": 0}}, {"stalled": True}]}]
        for outcome in filters:
            if outcome is None and hits:
                continue
            exclude = {"seed": {"$nin": [seed] + [hit["seed"] for hit in hits]}}
            conditions = [exclude, {"weight": {"$gte": self.min_weight}}]
            if outcome:
                conditions.append(outcome)
            where = {"$and": conditions}
            result = self.collection.query(query_embeddings=[query], where=where,
                                           n_results=8, include=["documents", "distances", "metadatas"])
            candidates = []
            for idx, squared in enumerate(result["distances"][0]):
                distance = math.sqrt(squared)
                if distance <= self.max_distance:
                    weight = result["metadatas"][0][idx].get("weight", .5)
                    candidates.append((distance/(.5+weight), idx, distance, weight))
            if candidates:
                _, idx, distance, weight = min(candidates)
                hits.append(dict(id=result["ids"][0][idx], distance=round(distance, 3),
                                 weight=weight, **json.loads(result["documents"][0][idx])))
        return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("campaigns", type=Path, nargs="+")
    args = parser.parse_args()
    memory = ExperienceMemory(args.database)
    for campaign in args.campaigns:
        for r in json.loads((campaign / "geometry-results.json").read_text()):
            memory.remember(campaign / f"{r['seed']}-geometry", r)
