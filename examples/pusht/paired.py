"""Run five paired PushT episodes per policy, stopping on the first invalid run."""
import argparse
import json
from datetime import datetime
from pathlib import Path

from direct import DEFAULT_MODEL, default_effort, reasoning_effort, run
from lesson_library import save_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-only", action="store_true", help="run ten geometry episodes without baselines")
    parser.add_argument("--out", type=Path, help="directory; reuse completed episodes after an interruption")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--review-model", help="episode reviewer (defaults to the action model)")
    parser.add_argument("--memory", type=Path, help="Chroma experience directory for geometry episodes")
    parser.add_argument("--memory-mode", choices=["structured", "geometry"], default="structured")
    parser.add_argument("--min-weight", type=float, default=.25)
    parser.add_argument("--max-distance", type=float, default=2.5)
    parser.add_argument("--learn-from-review", action="store_true",
                        help="carry a trajectory-grounded correction between geometry episodes")
    parser.add_argument("--last-lesson-only", action="store_true", help="reproduce single-lesson control")
    parser.add_argument("--continue-from", type=Path, help="inherit a completed cumulative geometry campaign into a separate output directory")
    parser.add_argument("--extra-episodes", type=int, help="number of fresh seeds after the parent campaign")
    args = parser.parse_args()
    memory = None
    if args.memory:
        if not args.geometry_only:
            parser.error("--memory requires --geometry-only")
        if args.memory_mode == "structured":
            from pusht_structured_memory import PushTStructuredMemory
            memory = PushTStructuredMemory(args.memory, min_weight=args.min_weight, max_distance=args.max_distance)
        else:
            from experience_memory import ExperienceMemory
            memory = ExperienceMemory(args.memory, min_weight=args.min_weight, max_distance=args.max_distance)
            memory.initialize_weights()
        args.learn_from_review = True
    cumulative = args.learn_from_review and not args.last_lesson_only
    history = []
    if args.learn_from_review and not args.geometry_only:
        parser.error("Online corrections require a separate --geometry-only campaign")
    lesson = None
    out = args.out or Path("outputs/pusht") / datetime.now().strftime("campaign-%Y%m%d-%H%M%S")
    results = []
    seeds = [10000001, *range(12000001, 12000010 if args.geometry_only else 12000005)]
    if args.continue_from or args.extra_episodes is not None:
        if not (args.continue_from and cumulative and args.geometry_only and (args.extra_episodes or 0) > 0):
            parser.error("Continuation needs a parent, positive extra episode count, and cumulative geometry reviews")
        if out.resolve() == args.continue_from.resolve():
            parser.error("Use a separate output directory for the continuation")
        parent = json.loads((args.continue_from / "geometry-results.json").read_text(encoding="utf-8"))
        history = json.loads((args.continue_from / "lesson-library.json").read_text(encoding="utf-8"))["lessons"]
        if not parent or history != parent[-1]["prior_lessons"] + [parent[-1]["next_lesson"]] or not all(
            r["model"] == args.model and r["program_ok"] and r["review"] and r["next_lesson"] in history
            for r in parent
        ):
            raise ValueError("Parent episode reports and saved lesson history must agree")
        start = max(r["seed"] for r in parent) + 1
        seeds = range(start, start + args.extra_episodes)
    for pair, seed in enumerate(seeds):
        initial = None
        variants = (True,) if args.geometry_only else ((False, True) if pair % 2 == 0 else (True, False))
        for geometry in variants:
            variant = "geometry" if geometry else "baseline"
            folder = out / f"{seed}-{variant}"
            report = folder / "report.json"
            if report.exists():
                result = json.loads(report.read_text(encoding="utf-8"))
                if not (result["program_ok"] and result.get("review") and result["variant"] == variant
                        and result["seed"] == seed and result["max_steps"] == 100
                        and ("next_lesson" in result) == args.learn_from_review
                        and (result.get("prior_lessons") == history if cumulative else
                             ("prior_lessons" not in result and result.get("applied_lesson") == lesson))
                        and result["model"] == args.model
                        and result.get("review_model", result["model"]) == (args.review_model or args.model)
                        and result.get("review_reasoning_effort", result.get("reasoning_effort", default_effort(args.model))) == reasoning_effort(args.review_model or args.model)
                        and result.get("memory") == (str(memory.path.resolve()) if memory else None)
                        and (not memory or result.get("memory_mode", "geometry") == args.memory_mode)
                        and (not memory or result.get("memory_filter") == dict(
                            min_weight=memory.min_weight, max_distance=memory.max_distance))
                        and result.get("reasoning_effort", default_effort(args.model)) == reasoning_effort(args.model)
                        and (initial is None or initial == result["initial_state"])):
                    raise RuntimeError(f"Incompatible or incomplete saved run: {report}")
                if memory:
                    memory.remember(folder, result)
            else:
                result = run(seed, 100, folder, geometry=geometry, expected_initial=initial, model=args.model,
                             learn_from_review=args.learn_from_review, prior_lesson=None if cumulative else lesson,
                             lesson_history=history if cumulative else None, memory=memory, review_model=args.review_model)
            initial = result["initial_state"]
            result["partition"] = "development" if pair == 0 else "held_out"
            if args.learn_from_review:
                lesson = result["next_lesson"]
                if cumulative:
                    history.append(lesson)
                    save_library(out / "lesson-library.json", history)
                result["partition"] = "online"
            results.append(result)
            (out / ("geometry-results.json" if args.geometry_only else "results.json")).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
