"""Task-scoped retrieval over normalized, adapter-defined state coordinates."""
from pathlib import Path
import math
import os
import json

import chromadb


def state_vector(features):
    """Distances use scaled coordinates. Encode unknown values with a missingness flag."""
    values = []
    for value in features:
        if value is None:
            values.extend((0., 1.))
        else:
            if not math.isfinite(value):
                raise ValueError("Non-finite state coordinate")
            values.extend((float(value), 0.))
    if not values:
        raise ValueError("Empty state descriptor")
    return values


class StructuredMemory:
    """Adapters supply a scene description and measured evidence in their own units."""
    def __init__(self, path, domain, *, min_weight=.25, max_distance=2.5):
        if not (0 <= min_weight <= 1 and 0 <= max_distance and math.isfinite(max_distance)):
            raise ValueError("Invalid weight or L2 distance threshold")
        self.min_weight = min_weight
        self.max_distance = max_distance
        self.path = Path(path)
        self.client = chromadb.PersistentClient(path=str(path))
        plugin_id = os.getenv("ASPIRE_PLUGIN_ID")
        if plugin_id and not domain.startswith(plugin_id + "_"):
            domain = f"{plugin_id}_{domain}"
        self.collection = self.client.get_or_create_collection(
            f"{domain}_structured_v1", embedding_function=None,
            configuration={"hnsw": {"space": "l2"}})

    @classmethod
    def for_plugin(cls, domain="experience", **options):
        """Open this plugin's versioned collection in the host-selected database."""
        if not os.getenv("ASPIRE_PLUGIN_ID"):
            raise RuntimeError("Run via the ASPIRE task plugin host")
        return cls(os.environ["ASPIRE_MEMORY_DIR"], domain, **options)

    def recall(self, phase, features, *, exclude_episode=None):
        vector = state_vector(features)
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
                dist = math.sqrt(max(0., dist))
                weight = meta["weight"]
                if dist <= self.max_distance:
                    candidates.append((dist + .15*(1-weight), dict(id=key, distance=dist,
                                        weight=weight, **json.loads(doc))))
            if candidates:
                hits.append(min(candidates, key=lambda x: x[0])[1])
        return hits

    def remember(self, key, phase, features, evidence, success, episode):
        if self.collection.get(ids=[key], include=[])["ids"]:
            return
        self.collection.add(ids=[key], embeddings=[state_vector(features)],
            documents=[json.dumps(dict(evidence, state_features=features, success=success))],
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
