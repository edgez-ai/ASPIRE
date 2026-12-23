"""R1 phase descriptors and measured outcome attribution."""
import hashlib

from cap_harness.semantic_memory import SemanticMemory

def describe(phase, positions, state):
    tool, obj = state["tool_xyz"], state["object_xyz"]
    goal = positions[phase]
    def offset(a, b):
        return [round(1000*(x-y)) for x, y in zip(a, b)]
    fingers = state["finger_positions"]
    return (f"Calibrated tabletop transfer. Phase {phase}. "
            f"Cube {'lifted' if obj[2] > .055 else 'near table'}. "
            f"Gripper {'open' if min(fingers) > -.002 else 'partly closed'}. "
            f"XYZ in mm: tool relative to cube {offset(tool, obj)}, "
            f"cube relative to phase goal {offset(obj, goal)}, "
            f"goal in table frame {offset(goal, (0,0,0))}.")


class PhaseMemory:
    def __init__(self, path):
        self.store = SemanticMemory(path, "r1_transfer")

    def recall(self, phase, text):
        return self.store.recall(phase, text)

    def review(self, phase, query, events, success, reason, adopted, attempt):
        commands = [event["command"] for event in events]
        key = hashlib.sha256(f"{attempt}:{phase}".encode()).hexdigest()
        self.store.remember(key, phase, query, dict(commands=commands, reason=reason,
                            after=events[-1]["after"]), success, attempt)
        for old in adopted:
            if old["commands"] == commands:
                verdict = "supported" if old["success"] == success else "contradicted"
                self.store.review(old["id"], key, verdict)
