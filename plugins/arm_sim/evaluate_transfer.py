"""Assess recorded transfers with script checks, simulated proprioception, or Sol."""
import argparse
import json
from pathlib import Path

from cap_harness.episode_cost import episode_cost
from cap_harness.outcome_evaluation import evaluate_episode
from cap_harness.resource_environment import Feedback


def feedback(row, source, verdict, reason):
    return Feedback("episode", source, len(row["calls"]), verdict, verdict == "positive",
                    True, False, reason=reason)


def script_check(row):
    return feedback(row, row.get("observation_source","simulation-script"), row.get("verdict","positive" if row["success"] else "negative"),
                    row["error"] or "Evaluated lift, release, retreat and placement of all nine cubes.")


def sensor_check(row):
    m = row["measurements"]
    if min(m["fingers_m"]) <= -.002 or m["tool_height_m"] <= .055:
        return feedback(row, "simulated-arm-sensors", "negative", "Release or retreat incomplete.")
    return feedback(row, "simulated-arm-sensors", "uncertain",
                    "Finger and tool readings confirm opening and retreat; cube placement is unobserved.")


def model_check(row):
    from cap_harness.model_client import ask
    from sol_transfer_training import MODEL
    prompt = ("Independently assess the recorded transfer. All coordinates are metres. "
              "Require peak cube height > .055, both finger positions > -.002, "
              "final tool height > .055, and every cube within .008 Euclidean distance of its "
              "expected XYZ. A recorded execution error is failure. If evidence is insufficient "
              "report uncertain. Measurements: " + json.dumps(dict(
                  measurements=row["measurements"], execution_error=row["error"])))
    verdict = ask(prompt, {"verdict":{"type":"string","enum":["positive","negative","uncertain"]},
                           "reason":{"type":"string"}}, model=MODEL)
    return feedback(row, MODEL, verdict["verdict"], verdict["reason"])


EVALUATORS = {"script": script_check, "sensor": sensor_check, "model": model_check}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--methods", nargs="+", choices=EVALUATORS, default=["script", "sensor"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = []
    for row in json.loads(args.results.read_text()):
        with episode_cost(args.out.with_name(f"{args.out.stem}-{row['source']}-{row['target']}.cost.json")):
            scores = evaluate_episode(row, [EVALUATORS[key] for key in args.methods])
        report.append(dict(source=row["source"], target=row["target"],
                           evaluations=[score.payload() for score in scores]))
    args.out.write_text(json.dumps(report, indent=2))
