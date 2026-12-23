import json
import sys
from pathlib import Path
from unittest.mock import patch

import sol_transfer_training as skill
from r1_seven import GRIP, Simulation

ROOT = Path("outputs/sampled-replay-ten")
BUNDLE = Path(__file__).parent / "samples/sampled-replay-ten/skills.json"


def block_network(event, args):
    if event == "socket.connect":
        raise RuntimeError("offline test")


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    sys.addaudithook(block_network)
    model = skill.scene(Path("outputs/r1-assets")/skill.REV)
    bundle = json.loads(BUNDLE.read_text())
    summary = []
    for trial in range(1,11):
        fault = trial % 2 == 0
        injection = []

        class TestSimulation(Simulation):
            def execute(self, resource, args):
                if fault and resource == GRIP and args[0] < -.002:
                    injection.append({"requested": args[0], "executed": .002})
                    return super().execute(resource, {0: .002})
                return super().execute(resource, args)

        with patch.object(skill, "Simulation", TestSimulation):
            result = skill.execute(model, bundle, 2, 5, audit_probability=.25, audit_seed=1000+trial)
        assert bool(injection) == fault
        samples = result["audit"]["samples"]
        deviation = [s["step"] for s in samples if s["verdict"]=="deviation"]
        assert not result["error"] or deviation
        record = dict(trial=trial, fault=fault, injection=injection, **result)
        (ROOT/f"trial-{trial:02}.json").write_text(json.dumps(record,indent=2))
        summary.append(dict(trial=trial, seed=1000+trial, fault=fault,
                            steps=result["audit"]["actions"], sampled=[s["step"] for s in samples],
                            deviation=deviation, placed=result["placement_verified"],
                            lift_seen=result["lift_witnessed"], verdict=result["verdict"]))
    print(json.dumps(summary))
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
