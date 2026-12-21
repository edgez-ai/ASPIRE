"""Run one PushT episode through the ASPIRE ToolRegistry and ProgramExecutor.

Requires gym-pusht, gymnasium, numpy, opencv-python and OPENAI_API_KEY.
With this checkout's src directory on PYTHONPATH:
    python examples/pusht/direct.py --seed 10000001
"""
import argparse
import base64
import json
import os
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import gym_pusht  # register the environment
import gymnasium as gym
import numpy as np

from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor


def ask(prompt, fields, image=None):
    content = [{"type": "input_text", "text": prompt}]
    if image is not None:
        data = base64.b64encode(image).decode()
        content.append({"type": "input_image", "image_url": "data:image/png;base64," + data})
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    payload = dict(model="gpt-6-luna", store=False, reasoning={"effort": "none"},
                   input=[dict(role="user", content=content)], max_output_tokens=320,
                   text={"format":dict(type="json_schema", name="pusht", strict=True, schema=schema)})
    request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                      headers={"Content-Type":"application/json","Authorization":"Bearer " + os.environ["OPENAI_API_KEY"]})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    if result["status"] != "completed":
        raise RuntimeError("Incomplete OpenAI response")
    raw = "".join(p["text"] for item in result["output"] if item["type"]=="message"
                  for p in item["content"] if p["type"]=="output_text")
    return json.loads(raw)


def run(seed, limit, out):
    out.mkdir(parents=True, exist_ok=False)
    env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array", max_episode_steps=limit)
    try:
        state, _ = env.reset(seed=seed)
        initial = float(env.unwrapped._get_coverage()) * 100
        coverage = initial
        rows = []
        ended = reached = False
        registry = ToolRegistry(shared_public_names={"get_observation", "choose_target", "step"})

        @registry.register(name="get_observation", layer="sensing", capability="camera", public=True)
        def observe():
            frame = cv2.resize(env.render(), (224, 224))
            ok, png = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("Cannot encode observation")
            return png.tobytes()

        @registry.register(name="choose_target", layer="policy", capability="vision", public=True)
        def choose(frame):
            prompt = ("Push the gray T onto the green goal. Directly select the next absolute pusher "
                      "target x,y in [0,512]. Image x increases right, y down. State is pusher xy, "
                      "block xy and angle in radians. Goal block pose [256,256,0.7854]. "
                      "Reposition to a different contact side if repeated pushes fail. "
                      "Feedback contains coverage in percent. " +
                      json.dumps(dict(current=state.tolist(), coverage=coverage, recent=rows[-5:])))
            result = ask(prompt, {"x":{"type":"number"},"y":{"type":"number"}}, frame)
            return [result["x"], result["y"]]

        @registry.register(name="step", layer="control", capability="push", public=True)
        def move(action):
            nonlocal state, coverage, ended, reached
            command = np.asarray(action, dtype=env.action_space.dtype)
            if ended or not env.action_space.contains(command):
                raise ValueError(f"Invalid target or finished episode: {action}")
            previous = state
            state, _, reached, truncated, info = env.step(command)
            coverage = 100 * float(info["coverage"])
            ended = bool(reached or truncated)
            row = dict(step=len(rows)+1, before=previous.tolist(), action=command.tolist(),
                       after=state.tolist(), coverage=coverage)
            rows.append(row)
            with (out / "trajectory.jsonl").open("a", encoding="utf-8") as writer:
                writer.write(json.dumps(row) + "\n")
            return ended

        source = (Path(__file__).with_name("push_policy.py")).read_text(encoding="utf-8-sig")
        execution = ProgramExecutor(registry).execute_program(source.replace("STEP_BUDGET", str(limit)))
        summary = dict(seed=seed, model="gpt-6-luna", max_steps=limit, steps=len(rows),
                       program_ok=execution.ok, task_success=bool(reached), initial_pct=initial,
                       final_pct=coverage, peak_pct=max([initial]+[r["coverage"] for r in rows]),
                       net_progress_pp=coverage-initial, tool_calls=len(execution.calls))
        if not execution.ok:
            summary["error"] = execution.error.message
        path = out / "report.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if not execution.ok:
            raise RuntimeError(summary["error"])
        summary["review"] = ask("Review this simulated episode using actual coverage percentages. "
                                "Explain net progress and regression in one short sentence. " +
                                json.dumps(dict(summary=summary, series=[r["coverage"] for r in rows])),
                                {"label":{"type":"string","enum":["positive","negative","uncertain"]},
                                 "reason":{"type":"string"}})
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(path, json.dumps(summary), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10000001)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("outputs/pusht") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    args = parser.parse_args()
    if args.max_steps < 1 or not os.getenv("OPENAI_API_KEY"):
        parser.error("A positive step budget and OPENAI_API_KEY are required")
    run(args.seed, args.max_steps, args.out)
