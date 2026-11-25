"""Compare passive replay experiments against their original frame outputs."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from dual_vision_round3 import CLASSES, bounds, intersection_over_union, replay_rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(directory, manifest, group, measure, original, candidate):
    before = directory / f"{original}.jsonl"
    after = directory / f"{candidate}.jsonl"
    counts, timings, examples = {}, {}, []
    for (frame, baseline), (_, modified) in zip(replay_rows(before, manifest), replay_rows(after, manifest)):
        key = group(frame)
        bucket = counts.setdefault(key, Counter())
        sample_times = timings.setdefault(key, {"base": [], "experiment": []})
        sample_times["base"].append(baseline["elapsed_ms"])
        sample_times["experiment"].append(modified["elapsed_ms"])
        original_detections = baseline["detections"]
        experiment_detections = modified["detections"]
        old_match, old_id = measure(frame, original_detections)
        new_match, new_id = measure(frame, experiment_detections)
        bucket["frames"] += 1
        bucket["original_empty_frames"] += not original_detections
        bucket["original_geometry"] += old_match
        bucket["experiment_geometry"] += new_match
        bucket["original_correct_id"] += old_id
        bucket["experiment_correct_id"] += new_id
        bucket["preserved_original_outputs"] += experiment_detections[:len(original_detections)] == original_detections
        bucket["extra_candidates"] += max(0, len(experiment_detections) - len(original_detections))
        if old_match != new_match or old_id != new_id:
            examples.append({"image": frame["image"], "group": key,
                             "original": [old_match, old_id], "experiment": [new_match, new_id]})
    time_summary = {key: {name: {"median_ms": statistics.median(values),
                                 "p95_ms": statistics.quantiles(values, n=100, method="inclusive")[94]}
                          for name, values in values_by_mode.items() if len(values) >= 2}
                    for key, values_by_mode in timings.items()}
    return {"groups": counts, "timing": time_summary, "changed_examples": examples}


def measure_course(frame, detections):
    label = frame["labels"][frame["anchor"]]
    reference = bounds([(x * frame["width"], y * frame["height"]) for x, y in label["corners"]])
    candidates = [(intersection_over_union(reference, bounds(item["corners"])), item["class_id"])
                  for item in detections]
    overlap, class_id = max(candidates, key=lambda item: item[0], default=(0, -1))
    return overlap >= .5, overlap >= .5 and class_id == label["class_id"]


def course_annotation_review(directory, frames, mode):
    totals = Counter()
    for frame, result in replay_rows(directory / f"course.{mode}.jsonl", frames):
        labels = frame["labels"]
        references = [bounds([(x * frame["width"], y * frame["height"]) for x, y in item["corners"]])
                      for item in labels]
        detected = result["detections"]
        overlaps = [(intersection_over_union(bounds(item["corners"]), reference), i, j)
                    for i, item in enumerate(detected) for j, reference in enumerate(references)]
        seen_detections, seen_labels = set(), set()
        for overlap, i, j in sorted(overlaps, reverse=True):
            if overlap < .5:
                break
            if i in seen_detections or j in seen_labels:
                continue
            seen_detections.add(i)
            seen_labels.add(j)
            key = "matching_id" if detected[i]["class_id"] == labels[j]["class_id"] else "different_id"
            totals[key] += 1
        totals["unmatched_detections"] += len(detected) - len(seen_detections)
        totals["unmatched_annotations"] += len(labels) - len(seen_labels)
    return totals


def measure_simulation(frame, detections):
    tolerance = max(2, 8 * frame["scale"])
    matches = [item for item in detections if math.dist(
        [sum(coordinates) / 4 for coordinates in zip(*item["corners"])], frame["center"]
    ) <= tolerance]
    return bool(matches), any(item["class_id"] == 2 + frame["scene"] for item in matches)


def simulation_high_scores(directory, frames, mode):
    totals = {"B3": 0, "B4": 0}
    for frame, result in replay_rows(directory / f"plain.{mode}.jsonl", frames):
        above_floor = [item for item in result["detections"] if item["confidence"] >= .55]
        _, correct = measure_simulation(frame, above_floor)
        totals["B3" if frame["scene"] == 0 else "B4"] += correct
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path)
    args = parser.parse_args()
    directory = args.replay_dir
    course = read_json(directory / "course.manifest.json")["images"]
    scaled = read_json(directory / "scaled.manifest.json")
    plain = [row for row in scaled if row["scale"] == 1]
    summary = {"opencv": {}, "course_pose": {}, "simulation_pose": {}}
    for mode in ("opencv-upsample", "opencv-recover"):
        summary["opencv"][mode] = compare(directory, scaled, lambda f: str(f["scale"]),
                                         measure_simulation, "scaled.opencv-fused", f"scaled.{mode}")
    for mode in ("pose-tiles", "pose-recover"):
        summary["course_pose"][mode] = compare(
            directory, course, lambda f: CLASSES[f["labels"][f["anchor"]]["class_id"]],
            measure_course, "course.pose", f"course.{mode}")
        summary["simulation_pose"][mode] = compare(
            directory, plain, lambda f: "B3" if f["scene"] == 0 else "B4",
            measure_simulation, "plain.pose", f"plain.{mode}")
    summary["course_all_annotations"] = {mode: course_annotation_review(directory, course, mode)
                                         for mode in ("pose", "pose-tiles", "pose-recover")}
    summary["simulation_correct_id_at_confidence_0.55"] = {
        mode: simulation_high_scores(directory, plain, mode)
        for mode in ("pose", "pose-tiles", "pose-recover")
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
