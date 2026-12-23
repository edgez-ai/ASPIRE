"""Index immutable episode lessons without replacing earlier evidence."""
import json
from pathlib import Path


FAMILIES = ("zero_overlap", "losing_overlap", "other")


def family_of(lesson):
    if "family" in lesson:
        return lesson["family"]
    # Older reports contain only free text. Leave unfamiliar conditions unfiltered.
    text = lesson["trigger"].lower()
    if "0%" in text and "consecutive" in text:
        return "zero_overlap"
    if "coverage" in text and ("drop" in text or "decrease" in text):
        return "losing_overlap"
    return "other"


def catalog(lessons):
    groups = {}
    for lesson in lessons:
        family = family_of(lesson)
        key = (family, lesson["trigger"], lesson["action_change"], lesson["expected_effect"])
        record = groups.setdefault(key, dict(family=family, trigger=key[1], action_change=key[2],
                                             expected_effect=key[3], evidence=[]))
        record["evidence"].append(dict(seed=lesson["source_seed"], first_step=lesson["first_step"],
                                       last_step=lesson["last_step"]))
    return list(groups.values())


def candidates(groups, coverage, recent, initial):
    levels = [initial] + [r["coverage"] for r in recent]
    active = {"other"}
    if coverage <= 1e-8:
        active.add("zero_overlap")
    if len(levels) > 1 and coverage < levels[-2]:
        active.add("losing_overlap")
    # Coarse retrieval only. The policy checks the precise threshold and time window.
    return [g for g in groups if g["family"] in active]


def save_library(path, lessons):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(lessons=lessons, groups=catalog(lessons)), indent=2), encoding="utf-8")
    temp.replace(path)
