"""Persistent, task-scoped experience recall using pre-action text descriptors."""
from pathlib import Path
import json
import math
import os
from functools import lru_cache
from urllib.request import Request, urlopen

import chromadb

MODEL = "text-embedding-3-small"


@lru_cache(maxsize=256)
def embedding(text):
    payload = {"model": MODEL, "input": text, "dimensions": 512}
    request = Request("https://api.openai.com/v1/embeddings", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json",
                               "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    vector = result["data"][0]["embedding"]
    if result["model"] != MODEL or len(vector) != 512 or not all(map(math.isfinite, vector)):
        raise ValueError("Unexpected embedding response")
    return vector



class SemanticMemory:
    """Adapters supply a scene description and measured evidence in their own units."""
    def __init__(self, path, domain, *, min_weight=.25, max_distance=.25, encode=embedding):
        if not (0 <= min_weight <= 1 and 0 <= max_distance <= 2):
            raise ValueError("Invalid weight or cosine distance threshold")
        self.min_weight = min_weight
        self.max_distance = max_distance
        self.encode = encode
        self.path = Path(path)
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            f"{domain}_text3small_512_v1", embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}})

    def recall(self, phase, text, *, exclude_episode=None):
        vector = self.encode(text)
        hits = []
        for success in (True, False):
            conditions = [{"phase": phase}, {"success": success}, {"weight": {"$gte": self.min_weight}}]
            if exclude_episode is not None:
                conditions.append({"episode": {"$ne": exclude_episode}})
            result = self.collection.query(query_embeddings=[vector], n_results=6,
                where={"$and": conditions}, include=["documents", "distances", "metadatas"])
            candidates = []
            for key, dist, doc, meta in zip(result["ids"][0], result["distances"][0],
                                             result["documents"][0], result["metadatas"][0]):
                weight = meta["weight"]
                if dist <= self.max_distance:
                    candidates.append((dist + .15*(1-weight), dict(id=key, distance=dist,
                                        weight=weight, **json.loads(doc))))
            if candidates:
                hits.append(min(candidates, key=lambda x: x[0])[1])
        return hits

    def remember(self, key, phase, text, evidence, success, episode):
        if self.collection.get(ids=[key], include=[])["ids"]:
            return
        self.collection.add(ids=[key], embeddings=[self.encode(text)],
            documents=[json.dumps(dict(evidence, scene=text, success=success))],
            metadatas=[dict(phase=phase, success=success, episode=episode, weight=.5)])

    def review(self, key, trial, verdict):
        if verdict not in {"supported", "contradicted", "uncertain"}:
            raise ValueError("Unknown experience verdict")
        row = self.collection.get(ids=[key], include=["metadatas"])
        if not row["ids"]:
            raise KeyError(key)
        votes = json.loads(row["metadatas"][0].get("votes", "{}"))
        votes[trial] = verdict
        wins = sum(v is True or v == "supported" for v in votes.values())
        losses = sum(v is False or v == "contradicted" for v in votes.values())
        weight = (2 + wins) / (4 + wins + losses)
        self.collection.update(ids=[key], metadatas=[dict(weight=weight, votes=json.dumps(votes))])
