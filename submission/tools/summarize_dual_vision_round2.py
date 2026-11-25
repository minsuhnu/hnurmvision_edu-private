"""Summarize paired, detection-only replay of the two teaching captures."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


SCENES = {0: ("static", 2), 1: ("translation", 3)}  # B3 and B4 in the recorded scene.


def read_trials(path, input_list, truth):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    names = [Path(row["image"]).stem for row in rows]
    expected = [Path(line).stem for line in input_list.read_text().splitlines()]
    if names != expected or len(set(names)) != len(names):
        raise ValueError(f"{path.name} does not match its input list")
    if any(name not in truth for name in names):
        raise ValueError(f"{path.name} contains frames without paired truth")
    return [(row, truth[name]) for row, name in zip(rows, names)]


def timing(values):
    return {
        "median_ms": statistics.median(values),
        "p95_ms": statistics.quantiles(values, n=100, method="inclusive")[94],
    }


def center_distance(corners, reference):
    center = [statistics.mean(coordinates) for coordinates in zip(*corners)]
    return math.dist(center, reference)


def scene_counts(trials, evaluate_ids):
    counts = {name: Counter() for name, _ in SCENES.values()}
    errors = {name: [] for name in counts}
    for row, truth in trials:
        scene, expected_id = SCENES[truth["scene"]]
        reference = truth["projected_gt"]
        matches = [detection for detection in row["detections"]
                   if center_distance(detection["corners"], reference) <= 8]
        counts[scene]["frames"] += 1
        counts[scene]["frames_with_match"] += bool(matches)
        if matches:
            errors[scene].append(min(center_distance(detection["corners"], reference)
                                     for detection in matches))
        counts[scene]["outlying_candidates"] += sum(
            center_distance(detection["corners"], reference) > 15
            for detection in row["detections"]
        )
        if evaluate_ids:
            counts[scene]["frames_with_expected_id"] += any(
                detection["class_id"] == expected_id for detection in matches
            )
            counts[scene]["frames_with_wrong_id"] += any(
                detection["class_id"] not in (-1, expected_id) for detection in matches
            )
            observations = row["hybrid_observations"]
            closest = min(observations, key=lambda item: center_distance(
                item["proposal"]["corners"], reference
            ), default=None)
            if closest and center_distance(closest["proposal"]["corners"], reference) <= 8:
                counts[scene][f"closest_proposal_{closest['outcome']}"] += 1
                if closest["outcome"] == "low_confidence":
                    id_result = "expected" if closest["class_id"] == expected_id else "wrong"
                    counts[scene][f"low_confidence_{id_result}_id"] += 1
    for scene, values in errors.items():
        if len(values) >= 2:
            counts[scene]["matched_center_error_p95_px"] = statistics.quantiles(
                values, n=100, method="inclusive"
            )[94]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path)
    args = parser.parse_args()
    work = args.replay_dir
    evidence = Path(__file__).resolve().parents[1] / "lesson04_evidence"
    summary = {"protocol": {
        "center_match_radius_px": 8,
        "outlying_candidate_radius_px": 15,
        "conditions": {"plain": "unchanged", "dim": "BGR gain 0.45",
                       "warm": "B gain 0.70, R gain 1.25", "blur": "9x1 horizontal box filter"},
        "timing": "Detection only, two OpenCV threads, first sample excluded",
        "hybrid": "Classification cache off, original geometry and acceptance thresholds",
    }}
    for batch in ("run04", "run02"):
        validation = json.loads((evidence / batch / "validation.json").read_text())
        truth = {frame["frame_uid"]: frame["geometry"] for frame in validation["frames"]}
        batch_results = {"opencv": {}, "hybrid": {}}
        for condition in ("plain", "dim", "warm", "blur"):
            trials = read_trials(work / f"{batch}.opencv.{condition}.jsonl",
                                 work / f"{batch}.inputs.txt", truth)
            comparisons = [row["comparison"] for row, _ in trials]
            batch_results["opencv"][condition] = {
                "exact_frames": sum(item["equal"] for item in comparisons),
                "scenes": scene_counts(trials, evaluate_ids=False),
                "baseline": timing([item["baseline_ms"] for item in comparisons[1:]]),
                "fused": timing([item["fused_ms"] for item in comparisons[1:]]),
            }
        for mode in ("hybrid-fresh", "hybrid-gamma", "hybrid-clahe",
                     "hybrid-gamma-light", "hybrid-gamma-strong", "pose"):
            trials = read_trials(work / f"{batch}.{mode}.jsonl",
                                 work / f"{batch}.spaced.inputs.txt", truth)
            results = {
                "scenes": scene_counts(trials, evaluate_ids=True),
                "timing": timing([row["elapsed_ms"] for row, _ in trials[1:]]),
            }
            if mode == "pose":
                batch_results["pose"] = results
            else:
                batch_results["hybrid"][mode] = results
        summary[batch] = batch_results
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
