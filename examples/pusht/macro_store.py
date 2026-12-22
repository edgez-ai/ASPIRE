"""Build and validate three-step PushT finishing macros in a dedicated Chroma collection."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import chromadb
import numpy as np

from experience_memory import vector


def program(offsets):
    return f"for dx, dy in {offsets!r}:\n    if push(dx, dy):\n        break"


class MacroStore:
    def __init__(self, path):
        self.collection = chromadb.PersistentClient(path=str(path)).get_or_create_collection(
            "pusht_endgame_macro_v1", embedding_function=None, configuration={"hnsw": {"space": "l2"}})

    def add(self, report, rows):
        if not report["task_success"] or len(rows) < 4 or rows[-4]["coverage"] < 65:
            return
        i = len(rows)-3
        offsets = [(np.array(r["action"])-r["before"][2:4]).tolist() for r in rows[i:]]
        doc = json.dumps(dict(offsets=offsets, python=program(offsets), first_step=i+1))
        emb = vector(rows[i]["before"], rows[i-1]["coverage"], rows[:i], report["initial_pct"])
        seed = report["seed"]
        key = f"{seed}-" + hashlib.sha256(doc.encode()+emb.tobytes()).hexdigest()[:16]
        if not self.collection.get(ids=[key], include=[])["ids"]:
            self.collection.add(ids=[key], documents=[doc], embeddings=[emb.tolist()],
                                metadatas=[dict(seed=seed, weight=.5, votes="{}", wins=0)])

    def matches(self, query, seed, *, validation=False):
        conditions = [{"seed": {"$ne": seed}}]
        if not validation:
            conditions.extend([{"weight": {"$gte": .65}}, {"wins": {"$gte": 2}}])
        where = conditions[0] if validation else {"$and": conditions}
        result = self.collection.query(query_embeddings=[query.tolist()], where=where,
                                       n_results=8, include=["metadatas","documents","distances"])
        found = []
        for key, meta, doc, squared in zip(result["ids"][0], result["metadatas"][0],
                                          result["documents"][0], result["distances"][0]):
            distance = math.sqrt(squared)
            if distance <= 2.5:
                found.append(dict(id=key, distance=distance, weight=meta["weight"], **json.loads(doc)))
        return sorted(found, key=lambda h: h["distance"]/(.5+h["weight"]))

    def record(self, key, seed, success):
        meta = self.collection.get(ids=[key], include=["metadatas"])["metadatas"][0]
        votes = json.loads(meta["votes"])
        votes[str(seed)] = bool(success)
        wins = sum(votes.values())
        self.collection.update(ids=[key], metadatas=[dict(votes=json.dumps(votes), wins=wins,
                                                          weight=(2+wins)/(4+len(votes)))])


if __name__ == "__main__":
    from endgame_macro import episodes, key, test
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("database", "training", "validation", "report"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    store = MacroStore(args.database)
    training = list(episodes(args.training))
    validation = list(episodes(args.validation))
    if {r["seed"] for r,_ in training} & {r["seed"] for r,_ in validation}:
        parser.error("Use separate training and validation seeds")
    for r, rows in training:
        store.add(r, rows)
    trials = []
    for r, rows in validation:
        tried = set()
        for i in range(1,len(rows)-2):
            if rows[i-1]["coverage"] < 65:
                continue
            for hit in store.matches(key(r,rows,i), r["seed"], validation=True):
                if hit["id"] in tried:
                    continue
                tried.add(hit["id"])
                outcome = test(r,rows,i,hit["offsets"])
                store.record(hit["id"], r["seed"], outcome["success"])
                trials.append(dict(id=hit["id"], seed=r["seed"], step=i+1, **outcome))
    args.report.write_text(json.dumps(trials, indent=2))
    print("trials",len(trials),"successful",sum(t["success"] for t in trials))
