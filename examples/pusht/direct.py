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
from lesson_library import FAMILIES, catalog, candidates


DEFAULT_MODEL = "gpt-6-luna"


def default_effort(model):
    return "low" if model == "gpt-6.2-sol" else "none"


def reasoning_effort(model):
    return os.environ.get("PUSHT_REASONING_EFFORT") or default_effort(model)


def ask(prompt, fields, image=None, *, model=DEFAULT_MODEL, output_budget=None):
    content = [{"type": "input_text", "text": prompt}]
    if image is not None:
        data = base64.b64encode(image).decode()
        content.append({"type": "input_image", "image_url": "data:image/png;base64," + data})
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    effort = reasoning_effort(model)
    payload = dict(model=model, store=False, reasoning={"effort": effort},
                   input=[dict(role="user", content=content)], max_output_tokens=output_budget or {"none": 320, "low": 2048, "medium": 4096}[effort],
                   text={"format":dict(type="json_schema", name="pusht", strict=True, schema=schema)})
    request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                      headers={"Content-Type":"application/json","Authorization":"Bearer " + os.environ["OPENAI_API_KEY"]})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    if result.get("reasoning", {}).get("effort") != effort and os.getenv("PUSHT_REASONING_EFFORT"):
        raise RuntimeError(f"API did not confirm requested reasoning effort {effort!r}")
    if result["status"] != "completed":
        raise RuntimeError(f"Incomplete OpenAI response: {result.get('incomplete_details')}")
    raw = "".join(p["text"] for item in result["output"] if item["type"]=="message"
                  for p in item["content"] if p["type"]=="output_text")
    return json.loads(raw)


def bounded_target(prompt, frame, space, step, out, *, model=DEFAULT_MODEL, offered=()):
    fields = {name: {"type": "number", "minimum": float(lo), "maximum": float(hi)}
              for name, lo, hi in zip(("x", "y"), space.low, space.high)}
    if offered:
        fields["adopted"] = {"type": "array", "items": {"type": "string", "enum": list(offered)}}
        prompt += (" Return adopted as the IDs of cases you actually used to select this target, "
                   "including a caution you acted on. Return [] if none applied.")
    for attempt in (1, 2):
        result = ask(prompt, fields, frame, model=model)
        if isinstance(result, dict) and set(result) == set(fields) and all(
            type(result[k]) in (int, float) and fields[k]["minimum"] <= result[k] <= fields[k]["maximum"]
            for k in ("x", "y")
        ):
            adopted = result.get("adopted", [])
            if isinstance(adopted, list) and all(i in offered for i in adopted) and len(set(adopted)) == len(adopted):
                return [result["x"], result["y"]], adopted
        with (out / "rejected.jsonl").open("a", encoding="utf-8") as writer:
            writer.write(json.dumps(dict(step=step, attempt=attempt, proposal=result)) + "\n")
        prompt += (" The previous proposal " + json.dumps(result) + " was rejected: each coordinate "
                   "must be a finite number within [0,512]; adopted IDs must be unique and offered. "
                   "No action was executed. Select again.")
    raise ValueError(f"Two invalid proposals for step {step}; stopping the experiment")


def goal_error(state, goal):
    xy = np.asarray(state[2:4]) - goal[:2]
    angle = (goal[2] - state[4] + np.pi) % (2 * np.pi) - np.pi
    return dict(distance=float(np.linalg.norm(xy)), signed_angle_rad=float(angle))


def run(seed, limit, out, *, geometry=False, expected_initial=None, model=DEFAULT_MODEL,
        learn_from_review=False, prior_lesson=None, lesson_history=None,
        memory=None, review_model=None, macro_store=None):
    out.mkdir(parents=True, exist_ok=False)
    env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array", max_episode_steps=limit)
    try:
        state, _ = env.reset(seed=seed)
        initial = float(env.unwrapped._get_coverage()) * 100
        reset_pose = state.tolist()
        goal = np.asarray(env.unwrapped.goal_pose)
        if expected_initial is not None and not np.array_equal(reset_pose, expected_initial):
            raise RuntimeError("Paired episodes reset to different states")
        coverage = initial
        groups = catalog(lesson_history or [])
        presented = []
        recalled = []
        adopted = []
        used_advice = {}
        rows = []
        ended = reached = False
        names = {"get_observation", "choose_target", "step"}
        if macro_store is not None:
            names.add("try_macro")
        registry = ToolRegistry(shared_public_names=names)
        active_macro = None
        attempted = set()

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
            if geometry:
                recent = []
                for row in rows[-5:]:
                    before = goal_error(row["before"], goal)
                    after = goal_error(row["after"], goal)
                    recent.append(dict(step=row["step"],
                                       distance_change=after["distance"] - before["distance"],
                                       absolute_angle_error_change=abs(after["signed_angle_rad"]) -
                                                                   abs(before["signed_angle_rad"])))
                prompt += (" Additional geometry: distance is in world units, signed angle is "
                           "goal minus block wrapped to [-pi,pi). Negative changes mean smaller errors. " +
                           json.dumps(dict(current_error=goal_error(state, goal), recent_changes=recent)))
            if lesson_history is not None and memory is None:
                matched = candidates(groups, coverage, rows[-2:], initial)
                presented[:] = [e["seed"] for g in matched for e in g["evidence"]]
                if matched:
                    levels = [initial] + [r["coverage"] for r in rows]
                    prompt += (" Earlier candidate corrections grouped by condition. Check their exact "
                               "thresholds against these measured coverage percentages (step 0 onward). "
                               "Use only applicable advice. Conflicting alternatives are unverified. " +
                               json.dumps(dict(coverage_history=levels, corrections=matched)))
            if prior_lesson is not None and memory is None:
                prompt += (" Previous episode's candidate correction: " + json.dumps(prior_lesson) +
                           ". Apply it when its trigger matches the current observation and recent history.")
            if memory is not None:
                recalled[:] = memory.recall(state, coverage, rows, initial, seed)
                if recalled:
                    prompt += (" Similar historical PushT situations and observed outcomes follow. "
                               "Compare contact side and recent motion before adapting a maneuver. "
                               "Coverage losses are counterexamples. Historical targets are in the "
                               "recorded scene's coordinates. " + json.dumps(recalled))
            target, selected = bounded_target(prompt, frame, env.action_space, len(rows) + 1,
                                              out, model=model, offered=[h["id"] for h in recalled])
            adopted[:] = selected
            for h in recalled:
                if h["id"] in adopted:
                    used_advice[h["id"]] = h
            return target

        @registry.register(name="step", layer="control", capability="push", public=True)
        def move(action):
            nonlocal state, coverage, ended, reached
            command = np.asarray(action, dtype=env.action_space.dtype)
            if ended or not env.action_space.contains(command):
                raise ValueError(f"Invalid target or finished episode: {action}")
            previous = state
            state, _, reached, truncated, info = env.step(command)
            coverage = 100 * float(info["coverage"])
            if (not np.isfinite(state).all() or not 0 <= coverage <= 100.000001 or
                    bool(reached) != (info["coverage"] > env.unwrapped.success_threshold)):
                raise RuntimeError("Simulator state, coverage or success flag inconsistent")
            ended = bool(reached or truncated)
            row = dict(step=len(rows)+1, before=previous.tolist(), action=command.tolist(),
                       after=state.tolist(), coverage=coverage)
            if active_macro is not None:
                row["macro_id"] = active_macro
            if lesson_history is not None:
                row["suggested_sources"] = list(presented)
            if memory is not None:
                row["recalled"] = [dict(id=h["id"], distance=h["distance"], weight=h["weight"]) for h in recalled]
                row["adopted"] = adopted.copy()
                row["change_pp"] = coverage - (rows[-1]["coverage"] if rows else initial)
            rows.append(row)
            with (out / "trajectory.jsonl").open("a", encoding="utf-8") as writer:
                writer.write(json.dumps(row) + "\n")
            return ended

        source = (Path(__file__).with_name("push_policy.py")).read_text(encoding="utf-8-sig")
        if macro_store is not None:
            from experience_memory import vector
            from macro_store import program

            @registry.register(name="try_macro", layer="policy", capability="push", public=True)
            def try_macro():
                nonlocal active_macro
                if coverage < 65 or limit-len(rows) < 3:
                    return 0
                hits = macro_store.matches(vector(state, coverage, rows, initial), seed)
                hit = next((h for h in hits if h["id"] not in attempted), None)
                if hit is None:
                    return 0
                attempted.add(hit["id"])
                inner = ToolRegistry(shared_public_names={"push"})
                @inner.register(name="push", layer="control", capability="push", public=True)
                def push(dx, dy):
                    target = np.asarray(state[2:4]+[dx, dy], dtype=env.action_space.dtype)
                    if not env.action_space.contains(target):
                        return True
                    prior = coverage
                    return move(target) or coverage < prior-2
                adopted.clear()
                recalled.clear()
                presented.clear()
                start = len(rows)
                active_macro = hit["id"]
                try:
                    result = ProgramExecutor(inner).execute_program(program(hit["offsets"]))
                    if not result.ok:
                        raise RuntimeError(result.error)
                finally:
                    active_macro = None
                macro_store.record(hit["id"], seed, reached)
                return 2 if ended else int(len(rows)>start)
            source = ("for index in range(STEP_BUDGET):\n"
                      "    status = try_macro()\n    if status == 2:\n        break\n"
                      "    if status == 0:\n        if step(choose_target(get_observation())):\n            break")
        execution = ProgramExecutor(registry).execute_program(source.replace("STEP_BUDGET", str(limit)))
        if execution.ok and (not ended or (macro_store is None and len(execution.calls) != 3 * len(rows))):
            raise RuntimeError("Policy ended without a terminal state or expected tool calls")
        summary = dict(seed=seed, initial_state=reset_pose, variant="geometry" if geometry else "baseline", model=model, reasoning_effort=reasoning_effort(model), max_steps=limit, steps=len(rows),
                       program_ok=execution.ok, task_success=bool(reached), initial_pct=initial,
                       final_pct=coverage, peak_pct=max([initial]+[r["coverage"] for r in rows]),
                       net_progress_pp=coverage-initial, tool_calls=len(execution.calls))
        if not execution.ok:
            summary["error"] = execution.error.message
        if macro_store is not None:
            summary["macro_steps"] = sum("macro_id" in row for row in rows)
            summary["llm_decisions"] = len(rows)-summary["macro_steps"]
        if memory is not None:
            summary["memory"] = str(memory.path.resolve())
            summary["memory_filter"] = dict(min_weight=memory.min_weight, max_distance=memory.max_distance)
        path = out / "report.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if not execution.ok:
            raise RuntimeError(summary["error"])
        return finish_review(out, summary, rows, review_model or model, memory, used_advice, learn_from_review, lesson_history, prior_lesson, groups)
    finally:
        env.close()


def finish_review(out, summary, rows, model, memory, used_advice, learn_from_review, lesson_history, prior_lesson, groups):
    summary["review_model"] = model
    summary["review_reasoning_effort"] = reasoning_effort(model)
    seed = summary["seed"]
    path = out / "report.json"
    summary["review"] = ask("Review this simulated episode using actual coverage percentages. "
                            "Explain net progress and regression in one short sentence. " +
                            json.dumps(dict(summary=summary, series=[r["coverage"] for r in rows])),
                            {"label":{"type":"string","enum":["positive","negative","uncertain"]},
                             "reason":{"type":"string"}}, model=model)
    if learn_from_review:
        # Compact full trajectory: credit assignment needs actual actions and pose changes.
        evidence = [[r["step"], r["before"], r["action"], r["after"], round(r["coverage"], 3)]
                    for r in rows]
        columns = ["step","before","action","after","coverage_pct"]
        if memory is not None:
            columns.extend(["offered_ids", "self_reported_adopted_ids", "measured_change_pp"])
            for entry, row in zip(evidence, rows):
                entry.extend([[hit["id"] for hit in row["recalled"]], row["adopted"], row["change_pp"]])
        family_field = {}
        guidance = ""
        if lesson_history is not None:
            family_field["family"] = {"type":"string","enum":list(FAMILIES)}
            guidance = (" Earlier instructions remain in the library. Classify the new instruction "
                        "as zero_overlap for zero-only triggers, losing_overlap for drops on the latest "
                        "step, or other for different or compound triggers. ")
        if used_advice:
            family_field["weight_reviews"] = {"type":"array", "items":{
                "type":"object", "additionalProperties":False,
                "properties":{"id":{"type":"string","enum":list(used_advice)},
                              "adopted_step":{"type":"integer","minimum":1,"maximum":len(rows)},
                              "observed_step":{"type":"integer","minimum":1,"maximum":len(rows)},
                              "verdict":{"type":"string","enum":["supported","contradicted","uncertain"]},
                              "basis":{"type":"string"}},
                "required":["id","adopted_step","observed_step","verdict","basis"]}}
            guidance += (" Assess adopted cases once each when there is evidence. Cite their adoption "
                         "step, a subsequent or same-step measured outcome and a brief factual basis. "
                         "Assess whether following the advice produced its expected effect, including "
                         "avoiding a warned-against outcome. Use uncertain for ambiguous attribution. "
                         "Omit cases with insufficient evidence or return an empty array. ")
        lesson = ask("Propose one actionable policy instruction for the next PushT episode. " + guidance +
                     "Review the previous instruction and executed trajectory. Return an observable "
                     "trigger, a change to the next action, an expected measurable effect, and an "
                     "inclusive evidence range. Treat causal interpretations as hypotheses. " +
                     json.dumps(dict(previous=(list(used_advice.values()) if memory is not None else
                                               groups if lesson_history is not None else prior_lesson), assessment=summary["review"],
                                     columns=columns,
                                     evidence=evidence)),
                     dict(trigger={"type":"string"}, action_change={"type":"string"},
                          expected_effect={"type":"string"},
                          first_step={"type":"integer","minimum":1,"maximum":len(rows)},
                          last_step={"type":"integer","minimum":1,"maximum":len(rows)}, **family_field), model=model, output_budget=12288 if used_advice else None)
        if (not 1 <= lesson["first_step"] <= lesson["last_step"] <= len(rows) or
                not all(lesson[k].strip() for k in ("trigger","action_change","expected_effect"))):
            raise ValueError("Invalid review correction; stop before changing the next policy")
        if memory is not None:
            summary["weight_reviews"] = lesson.pop("weight_reviews", [])
            memory.validate_reviews(rows, summary["weight_reviews"])
        summary["next_lesson"] = dict(source_seed=seed, **lesson)
        if lesson_history is None:
            summary["applied_lesson"] = prior_lesson
        else:
            summary["prior_lessons"] = list(lesson_history)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(path, json.dumps(summary), flush=True)
    if memory is not None:
        memory.remember(out, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10000001)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("outputs/pusht") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--geometry", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--review-model", help="episode reviewer (defaults to the action model)")
    parser.add_argument("--memory", type=Path, help="persistent Chroma experience directory")
    parser.add_argument("--macros", type=Path, help="Chroma directory containing validated endgame macros")
    parser.add_argument("--min-weight", type=float, default=.25)
    parser.add_argument("--max-distance", type=float, default=2.5)
    args = parser.parse_args()
    if args.max_steps < 1 or not os.getenv("OPENAI_API_KEY"):
        parser.error("A positive step budget and OPENAI_API_KEY are required")
    memory = None
    if args.memory:
        from experience_memory import ExperienceMemory
        memory = ExperienceMemory(args.memory, min_weight=args.min_weight, max_distance=args.max_distance)
        memory.initialize_weights()
    macros = None
    if args.macros:
        from macro_store import MacroStore
        macros = MacroStore(args.macros)
    run(args.seed, args.max_steps, args.out, geometry=args.geometry, model=args.model, memory=memory, macro_store=macros,
        learn_from_review=memory is not None, review_model=args.review_model)
