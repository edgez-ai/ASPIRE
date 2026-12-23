"""R1 phase descriptors and measured outcome attribution."""
import hashlib

from cap_harness.structured_memory import StructuredMemory

def describe(phase, positions, state, history=()):
    tool, obj = state["tool_xyz"], state["object_xyz"]
    goal = positions[phase]
    # Table-frame coordinates; scale relative offsets by grid pitch (5 cm).
    features = [(x-y)/.05 for x,y in zip(tool, obj)]
    features.extend((x-y)/.05 for x,y in zip(obj, goal))
    features.extend(x/.05 for x in goal)
    features.extend(x/.02 for x in state["finger_positions"])
    features.append((obj[2]-history[0]["before"]["object_xyz"][2])/.05 if history else None)
    features.append({"camera":0., "gripper_translation_estimate":1., "last_seen_static_estimate":2.}.get(state.get("object_source","camera")))
    return features


def phase_key(phase, features):
    lifted = features[5] > 1.1  # cube height above zero-height support in units of 5 cm
    closed = min(features[9:11]) <= -.1
    return f"{phase}:lifted={lifted}:closed={closed}"


class PhaseMemory:
    def __init__(self, path):
        self.store = StructuredMemory(path, "r1_rgbd_tracks_transfer")

    def recall(self, phase, features):
        return self.store.recall(phase_key(phase, features), features)

    def review(self, phase, query, events, success, reason, adopted, attempt):
        commands = [event["command"] for event in events]
        key = hashlib.sha256(f"{attempt}:{phase}".encode()).hexdigest()
        self.store.remember(key, phase_key(phase, query), query, dict(commands=commands, reason=reason,
                            after=events[-1]["after"]), success, attempt)
        for old in adopted:
            if old["commands"] == commands:
                verdict = "supported" if old["success"] == success else "contradicted"
                self.store.review(old["id"], key, verdict)
