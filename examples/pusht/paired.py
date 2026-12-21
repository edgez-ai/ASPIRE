"""Run five paired PushT episodes per policy, stopping on the first invalid run."""
import argparse
import json
from datetime import datetime
from pathlib import Path

from direct import DEFAULT_MODEL, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-only", action="store_true", help="run ten geometry episodes without baselines")
    parser.add_argument("--out", type=Path, help="directory; reuse completed episodes after an interruption")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--learn-from-review", action="store_true",
                        help="carry a trajectory-grounded correction between geometry episodes")
    args = parser.parse_args()
    if args.learn_from_review and not args.geometry_only:
        parser.error("Online corrections require a separate --geometry-only campaign")
    lesson = None
    out = args.out or Path("outputs/pusht") / datetime.now().strftime("campaign-%Y%m%d-%H%M%S")
    results = []
    seeds = [10000001, *range(12000001, 12000010 if args.geometry_only else 12000005)]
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
                        and result.get("applied_lesson") == lesson
                        and result["model"] == args.model
                        and (initial is None or initial == result["initial_state"])):
                    raise RuntimeError(f"Incompatible or incomplete saved run: {report}")
            else:
                result = run(seed, 100, folder, geometry=geometry, expected_initial=initial, model=args.model,
                             learn_from_review=args.learn_from_review, prior_lesson=lesson)
            initial = result["initial_state"]
            result["partition"] = "development" if pair == 0 else "held_out"
            if args.learn_from_review:
                lesson = result["next_lesson"]
                result["partition"] = "online"
            results.append(result)
            (out / ("geometry-results.json" if args.geometry_only else "results.json")).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
