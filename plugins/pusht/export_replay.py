"""Export a successful Sol PushT episode as a standalone offline Python script."""
import argparse
import json
from pathlib import Path
from pprint import pformat

from cap_harness import execution_audit, resource_environment
from replay_runtime import replay


def export_replay(folder, report, rows):
    if not (report["model"] == "gpt-6.2-sol" and report["task_success"] and report["program_ok"]):
        raise ValueError("A successful Sol demonstration is required")
    if any("macro_id" in row for row in rows):
        raise ValueError("Expected a Sol-only demonstration")
    if not rows or len(rows) != report["steps"] or [r["step"] for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError("Incomplete trajectory")
    record = {k: report[k] for k in ("seed", "initial_state", "max_steps")}
    record["observation_source"] = report.get("observation_source", "legacy")
    record["steps"] = [{k: row[k] for k in ("before", "action", "after", "coverage")} for row in rows]
    result = replay(record)
    runtime = Path(__file__).with_name("replay_runtime.py").read_text(encoding="utf-8-sig")
    # Inline the local adapter and its contract to keep each exported script standalone.
    modules = Path(__file__).parent
    contract = Path(resource_environment.__file__).read_text(encoding="utf-8-sig")
    adapter = (modules / "pusht_resources.py").read_text(encoding="utf-8-sig")
    adapter = adapter.replace("from cap_harness.resource_environment import Binding, Feedback, Resource, ResourceEnvironment", contract)
    runtime = runtime.replace("from pusht_resources import pusht_environment", adapter)
    runtime = runtime.replace("from cap_harness.execution_audit import ExecutionAudit, add_sampling_argument",
                              Path(execution_audit.__file__).read_text(encoding="utf-8-sig"))
    source = runtime + "\n\nRECORD = " + pformat(record, sort_dicts=False)
    source += '\n\nif __name__ == "__main__":\n    import argparse\n    parser = argparse.ArgumentParser()\n    add_sampling_argument(parser, default=1.)\n    parser.add_argument("--audit-seed", type=int)\n    args = parser.parse_args()\n    print(json.dumps(replay(RECORD, observation_sample_rate=args.observation_sample_rate, audit_seed=args.audit_seed)))\n'
    path = folder / "replay.py"
    path.write_text(source, encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    folder = parser.parse_args().episode
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    print(json.dumps(export_replay(folder, report, rows)))
