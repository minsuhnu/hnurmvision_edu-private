"""Score proposal-local neural labels against paired annotations in image replay."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from dual_vision_round3 import EVIDENCE, bounds, intersection_over_union, replay_rows


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image_center(corners):
    return [statistics.mean(axis) for axis in zip(*corners)]


def confirmed(item):
    return item["class_id"] >= 0 and item["score"] >= .55 and item["margin"] >= .10


def simulation_truth(batches):
    truth = {}
    for batch in batches:
        evidence = EVIDENCE / batch / "validation.json"
        for item in load_json(evidence)["frames"]:
            if not item["ros_exact_stamp_matched"] or not item["geometry"]:
                continue
            data = item["geometry"]
            truth[item["frame_uid"]] = {"reference": data["projected_gt"], "class_id": 2 + data["scene"]}
    return truth


def course_truth(manifest):
    truth = {}
    for image in load_json(manifest)["images"]:
        label = image["labels"][image["anchor"]]
        corners = [(x * image["width"], y * image["height"]) for x, y in label["corners"]]
        truth[Path(image["image"]).stem] = {"reference": bounds(corners), "class_id": label["class_id"]}
    return truth


def belongs(object_, reference, tolerance=8):
    if len(reference) == 2:
        return math.dist(image_center(object_["corners"]), reference) <= tolerance
    return intersection_over_union(bounds(object_["corners"]), reference) >= .5


def values_in_contexts(obj, scales):
    contexts = obj["contexts"]
    if scales is None:
        return [context for context in contexts if confirmed(context)]
    indexed = {context["scale"]: context for context in contexts}
    # Each individual view is evaluated on its own, without score pooling.
    return [indexed[scale] for scale in scales if scale in indexed and confirmed(indexed[scale])]


def record(counts, group, chosen, expected, geometry):
    count = counts.setdefault(group, Counter())
    count["frames"] += 1
    count["geometry_available"] += geometry
    count["correct_id"] += chosen == expected
    count["wrong_id"] += chosen is not None and chosen != expected
    count["unconfirmed"] += chosen is None


def score(manifest, replay, ordered_scales):
    per_scale = {}
    sequence = {}
    latencies = []
    context_calls = []
    for frame, output in replay_rows(replay, manifest):
        group = {2: "B3", 3: "B4", 6: "BS"}[frame["class_id"]]
        matching = [obj for obj in output["objects"] if belongs(obj, frame["reference"])]
        candidates = matching[0]["contexts"] if matching else []
        for context in candidates:
            record(per_scale.setdefault(str(context["scale"]), {}), group,
                   context["class_id"] if confirmed(context) else None, frame["class_id"], True)
        chosen = next((item for obj in matching for item in values_in_contexts(obj, ordered_scales)), None)
        record(sequence, group, chosen["class_id"] if chosen else None, frame["class_id"], bool(matching))
        chosen_background = [obj for obj in output["objects"] if not belongs(obj, frame["reference"])
                             and values_in_contexts(obj, ordered_scales)]
        sequence[group]["other_regions_with_label"] += len(chosen_background)
        latencies.append(output["elapsed_ms"])
        context_calls.append(sum(len(obj["contexts"]) for obj in output["objects"]))
    # Complete the per-scale denominator when the geometric proposal was absent.
    for groups in per_scale.values():
        for group, totals in sequence.items():
            absent = totals["frames"] - totals["geometry_available"]
            group_counts = groups.setdefault(group, Counter())
            group_counts["frames"] += absent
            group_counts["unconfirmed"] += absent
    return {"scales": per_scale, "selected_policy": sequence, "ordered_contexts": ordered_scales,
            "time_ms": {"median": statistics.median(latencies),
                        "p95": statistics.quantiles(latencies, n=100, method="inclusive")[94]},
            "median_context_evaluations": statistics.median(context_calls)}


def score_digits(manifest, replay):
    counts = {}
    elapsed = []
    for frame, output in replay_rows(replay, manifest):
        group = {2: "B3", 3: "B4", 6: "BS"}[frame["class_id"]]
        reference = frame["reference"]
        tolerance = frame.get("tolerance", 8)
        matching = [obj for obj in output["objects"] if belongs(obj, reference, tolerance)]
        candidate = matching[0] if matching else None
        digit = candidate["digit"] if candidate else None
        expected_digit = None if group == "BS" else frame["class_id"] + 1
        row = counts.setdefault(group, Counter())
        row["frames"] += 1
        row["geometry_available"] += bool(matching)
        row["correct_digit"] += digit is not None and digit == expected_digit
        row["wrong_digit"] += digit is not None and digit != expected_digit
        row["abstained"] += digit is None
        row["reason_" + (candidate["reason"] if candidate else "no_geometry")] += 1
        row["other_regions_with_digit"] += sum(obj["digit"] is not None and not belongs(obj, reference, tolerance)
                                                for obj in output["objects"])
        elapsed.append(output["elapsed_ms"])
    return {"groups": counts, "time_ms": {"median": statistics.median(elapsed),
                                        "p95": statistics.quantiles(elapsed, n=100, method="inclusive")[94]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("detections", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--course-manifest", type=Path)
    sources.add_argument("--digital-scale-manifest", type=Path)
    parser.add_argument("--scales", type=float, nargs="+")
    parser.add_argument("--digits", action="store_true")
    args = parser.parse_args()
    inputs = args.inputs.read_text(encoding="utf-8").splitlines()
    if args.digital_scale_manifest:
        truth = {row["image"]: {"reference": row["center"], "class_id": 2 + row["scene"],
                                "tolerance": max(2, 8 * row["scale"])}
                 for row in load_json(args.digital_scale_manifest)}
        manifest = [{"image": image, **truth[image]} for image in inputs]
    else:
        truth = course_truth(args.course_manifest) if args.course_manifest else simulation_truth(("run04", "run02"))
        manifest = [{"image": image, **truth[Path(image).stem]} for image in inputs]
    result = score_digits(manifest, args.detections) if args.digits else score(manifest, args.detections, args.scales)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
