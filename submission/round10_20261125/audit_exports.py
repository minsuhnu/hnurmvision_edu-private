"""Recalculate archived results and check camera logs. This script runs no detector."""

from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import cv2 as cv
import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        csvfile = csv.DictWriter(stream, fieldnames=rows[0].keys())
        csvfile.writeheader()
        csvfile.writerows(rows)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_detections(cases, indexes, tolerance):
    for key, row in cases.items():
        _, _, backend, condition, capture, scene, frame = key
        group, fixture = indexes[capture, scene, int(frame)]
        require(row["source"] == fixture["image"] and int(row["expected_id"]) == group["class_id"], key)
        predictions = json.loads(row["detections_json"])
        distances = [math.dist(fixture["reference_center"], rec["center"]) for rec in predictions]
        matched = [i for i, distance in enumerate(distances) if distance <= tolerance]
        outside = len(predictions) - len(matched)
        regions = sum(415 <= rec["center"][1] <= 457
                      and (270 <= rec["center"][0] <= 333 or 1088 <= rec["center"][0] <= 1151)
                      for rec in predictions)
        observed = ""
        outcome = "located" if matched else "not_located"
        if matched and backend == "hybrid":
            observed_id = predictions[min(matched, key=distances.__getitem__)]["class_id"]
            observed = str(observed_id)
            outcome = {group["class_id"]: "correct", -1: "unknown"}.get(observed_id, "wrong_class")
        require((outside, regions, observed, outcome) ==
                (int(row["outside_reference"]), int(row["background_candidates"]),
                 row["observed_id"], row["outcome"]), f"Archived result mismatch: {key}")


def verify_timings(folder, report, cases):
    clips = defaultdict(list)
    raw_keys = set()
    flattened = []
    for clip in read_jsonl(folder / "timings.jsonl"):
        round_no, backend = clip["round"], clip["backend"]
        clips[round_no, backend].append(clip)
        for item in clip["frames"]:
            key = (str(round_no), clip["device"], backend, clip["condition"],
                   clip["capture"], clip["scene"], str(item["frame"]))
            require(key in cases and key not in raw_keys, f"Invalid timing frame: {key}")
            raw_keys.add(key)
        require([frame["frame"] for frame in clip["frames"]] == list(range(1, len(clip["frames"]) + 1)),
                "Timing clip order mismatch")
    require(raw_keys == cases.keys(), f"Timing and case coverage mismatch: {folder}")
    for run in report["rounds"]:
        number = run["round"]
        for backend, stats in run["backend_timing"].items():
            batch = clips[number, backend]
            frames = (("first_frames", [clip["frames"][0] for clip in batch]),
                      ("later_frames", [frame for clip in batch for frame in clip["frames"][1:]]))
            require(math.isclose(sum(clip["wall_ms"] for clip in batch), stats["child_wall_ms"]),
                    f"Timing clip wall sum mismatch: {folder}")
            for phase, values in frames:
                require(len(values) == stats[phase]["frames"], f"Timing sample count mismatch: {folder}")
                for metric in ("read_ms", "detect_ms", "write_ms"):
                    raw = [frame[metric] for frame in values]
                    p50 = statistics.median(raw)
                    p95 = statistics.quantiles(raw, n=20, method="inclusive")[18] if len(raw) > 1 else raw[0]
                    require(p50 == stats[phase][metric]["p50"] and p95 == stats[phase][metric]["p95"],
                            f"Raw percentile mismatch: {folder} {phase} {metric}")
                    flattened.append({"device": report["device"], "variant": folder.name, "round": number,
                                      "backend": backend, "phase": phase, "metric": metric, "samples": len(raw),
                                      "p50_ms": p50, "p95_ms": p95, "child_wall_ms": stats["child_wall_ms"],
                                      "batch_wall_seconds": run["wall_seconds"],
                                      "prep_ms": run["preparation_ms"]})
    return flattened


def fixture_and_images(output, cases, indexes, sample_dir, transform):
    fixtures = {}
    for key, row in cases.items():
        identity = key[3:]
        require(fixtures.setdefault(identity, row["input_sha256"]) == row["input_sha256"],
                f"Non-identical encoding across a clip: {identity}")
    require(len(fixtures) == 336, "Expected 48 images across seven conditions")
    hashes = []
    select = {("background_lights", "opencv"): "background-centers.png",
              ("shadow", "hybrid"): "shadow-unknown.png"}
    for identity, expected in fixtures.items():
        condition, capture, scene, frame = identity
        _, fixture = indexes[capture, scene, int(frame)]
        source = sample_dir / fixture["image"]
        image = cv.imread(str(source))
        require(image is not None and image.shape[:2] == (1080, 1440), f"Invalid source: {source}")
        if condition == "baseline":
            got = digest(source)
        else:
            image = transform(image, condition, fixture["reference_center"], int(frame) - 1)
            ok, encoded = cv.imencode(".png", image)
            require(ok, f"Failed PNG encoding: {source}, {condition}")
            got = hashlib.sha256(encoded).hexdigest()
        require(got == expected, f"Prepared-frame mismatch: {identity}")
        hashes.append({"condition": condition, "capture": capture, "scene": scene, "frame": frame,
                       "source": source.name, "encoding": "JPEG" if condition == "baseline" else "PNG",
                       "input_sha256": got})
        if fixture["image"] == "run04_translation_08.jpg":
            for (selected, backend), filename in select.items():
                if condition != selected:
                    continue
                row = cases[("1", "cuda", backend, *identity)]
                draw_sample(image, fixture, row, filename, output / filename)
    write_csv(output / "fixture-hashes.csv", hashes)


def draw_sample(image, fixture, row, filename, destination):
    frame = image.copy()
    is_background = filename.startswith("background")
    if is_background:
        for x0, x1 in ((270, 333), (1088, 1151)):
            cv.rectangle(frame, (x0, 415), (x1, 457), (30, 183, 255), 2)
    for rec in json.loads(row["detections_json"]):
        x, y = map(round, rec["center"])
        match = math.dist(rec["center"], fixture["reference_center"]) <= 8
        color = (127, 240, 136) if match else (45, 179, 255)
        cv.drawMarker(frame, (x, y), color, cv.MARKER_CROSS, 22, 2)
        if match:
            label = "Reference center: " + ("unknown ID (expected B4)" if not is_background else "located")
        else:
            label = "Extra candidate center"
        cv.putText(frame, label, (x + 12, y + (26 if match else -12)), cv.FONT_HERSHEY_SIMPLEX, 0.57,
                   (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(frame, label, (x + 12, y + (26 if match else -12)), cv.FONT_HERSHEY_SIMPLEX, 0.57,
                   color, 1, cv.LINE_AA)
    title = "OpenCV | bright background strips" if is_background else "Hybrid | local darkening"
    frame = cv.copyMakeBorder(frame, 50, 0, 0, 0, cv.BORDER_CONSTANT, value=(16, 22, 32))
    cv.putText(frame, title + " | Round 9 archived centers", (22, 33), cv.FONT_HERSHEY_SIMPLEX,
               0.88, (240, 245, 250), 2, cv.LINE_AA)
    require(cv.imwrite(str(destination), frame), f"Unable to create {destination}")


def audit_replay(repo, model, output):
    sys.path.insert(0, str(model / "scripts"))
    from benchmark import transform
    from compare_benchmarks import compare, read_run

    round9 = repo / "submission/round9_20261125"
    sample_dir = model / "samples"
    manifest = sample_dir / "manifest.json"
    groups = read_json(manifest)
    indexes = {(group["capture"], group["scene"], i): (group, fixture)
               for group in groups for i, fixture in enumerate(group["cases"], 1)}
    require(len(indexes) == 48, "Expected 48 source views")
    weight_digests = {str(path.relative_to(model)): digest(path)
                      for path in (model / "models/best.pt", model / "models/armor_pose_640.onnx")}
    timing_rows = []
    result = {"scored_identity": "Round 9 archived output; no new detector execution",
              "model_sha256": weight_digests, "fixture_rows": len(indexes) * 7}
    for device in ("cuda", "cpu"):
        folders = [round9 / (device + "-" + variant) for variant in ("baseline", "candidate")]
        comparison = compare(*folders)
        require(json.loads(json.dumps(comparison)) == read_json(round9 / (device + "_comparison.json")),
                f"Saved comparison differs: {device}")
        for folder in folders:
            summary, cases, _ = read_run(folder)
            require(summary["manifest_sha256"] == digest(manifest), "Sample manifest hash mismatch")
            require(summary["model_sha256"] == weight_digests, "Model weight hash mismatch")
            verify_detections(cases, indexes, summary["reference_tolerance_px"])
            timing_rows.extend(verify_timings(folder, summary, cases))
        result[device] = comparison
        if device == "cuda":
            require(cv.__version__ == summary["python_opencv_version"], "Use archived OpenCV fixture encoder version")
            fixture_and_images(output, cases, indexes, sample_dir, transform)
    earlier = repo / "submission/round8_20261125/baseline-cuda"
    _, _, early = read_run(earlier)
    result["earlier_cuda_wall_clock"] = [row for row in early if row["round"] == 1]
    result["archived_dataset_audit"] = read_json(repo / "submission/round8_20261125/dataset_audit/summary.json")["dataset"]
    write_csv(output / "historical-latency.csv", timing_rows)
    write_json(output / "replay-audit.json", result)


def audit_scores(repo, output, course):
    panel_rows, exits = [], []
    for group, parent in (("historical_assessment", repo / "submission/assessment_20261124_irK8Rd"),
                          ("round7", repo / "experiments/round7")):
        for name, details in course[group]["sessions"].items():
            folder = parent / name
            run = read_json(folder / "run.json")
            for config, checksum in details["config_sha256"].items():
                require(digest(folder / config) == checksum, f"Archived config changed: {folder / config}")
            exitfile = folder / "process_returns.json"
            raw_returns = {role.split("@")[0]: val for role, val in read_json(exitfile).items()}
            require(raw_returns == details["process_returncodes"], f"Exit files disagree: {folder}")
            export_count = 0
            for item in run["attempts"]:
                stem = item["stem"]
                selected = [row for row in run["actions"] if row["purpose"].startswith(f"export scores ({stem},")]
                require(selected and min(row["t"] for row in selected) > item["end"], f"No post-window export: {stem}")
                export_count += 1
                scene, attempt = item["scene"], item["attempt"]
                record = details["attempts"][scene][attempt - 1]
                path = Path(record["panel"])
                require(path == folder / f"{stem}_scores.json", f"Panel pathname mismatch: {path}")
                active = next(value for value in read_json(path)["targets"] if value["test_seconds"] > 0)
                score = active["damage"] / active["test_seconds"]
                require(score == record["dps"] and digest(path) == record["panel_sha256"],
                        f"Panel changed after course audit: {path}")
                panel_rows.append({"group": group, "session": name, "backend": run["detector"],
                                   "scene": scene, "attempt": attempt, "window_seconds": active["test_seconds"],
                                   "damage": active["damage"], "dps": score,
                                   "sim_exit": raw_returns["simulator"], "scores_sha256": record["panel_sha256"],
                                   "tracking_sha256": details["config_sha256"]["tracking_config.yaml"],
                                   "toml_sha256": details["config_sha256"]["config.toml"],
                                   "simulation_yaml_sha256": details["config_sha256"]["simulation.yaml"],
                                   "panel": str(path.relative_to(repo))})
            notes = run.get("notes", [])
            exits.append({"group": group, "session": name, "exported_panels": export_count,
                          "sim_exit": raw_returns["simulator"], "training_exit": raw_returns["training"],
                          "notes": " | ".join(notes), "raw_exit": str(exitfile.relative_to(repo))})
    write_csv(output / "historical-panels.csv", panel_rows)
    write_csv(output / "historical-exits.csv", exits)
    write_json(output / "exit-counts.json", {
        group: dict(Counter(str(row["sim_exit"]) for row in exits if row["group"] == group))
        for group in ("historical_assessment", "round7")})


def audit_observer(directory, output):
    summary = read_json(directory / "runs/summary.json")
    processes = read_json(directory / "processes.json")
    require(summary["observer_mode"] and processes["inputs_unchanged"] and not processes["remaining"],
            "Observer launch or process audit failed")
    observed = {Path(row["cwd"]).name: row for row in processes["observed"]}
    require(observed.keys() == summary["results"].keys(), "Missing or extra observer process")
    rows = []
    for run, result in summary["results"].items():
        folder = directory / "runs" / run
        captured = read_jsonl(folder / "frames.jsonl")
        rejected = read_jsonl(folder / "rejected_frames.jsonl")
        stamps = [row["header_stamp_ns"] for row in captured]
        require(all(right > left for left, right in zip(stamps, stamps[1:])), "Accepted old frame")
        require(not result["frames_during_pause"] and result["close_method"] == "window_close"
                and result["returncode"] == 0 and not result["invalid_frames"], f"Observer run failed: {run}")
        require(digest(folder / "config.toml") == result["config_sha256"] and
                digest(folder / "dds.xml") == result["dds_profile_sha256"], f"Observer input mismatch: {run}")
        require("auto_aim_enabled = false" in (folder / "config.toml").read_text(), "Auto control present")
        resume = [row for row in captured if row["phase"] == "after_interrupt"]
        before = [row for row in captured if row["phase"] == "before_interrupt"]
        stale = [row for row in rejected if row["reason"] == "captured_before_resume"]
        require(len(stale) == result["pre_resume_frames_discarded"] and
                all(row["header_stamp_ns"] < resume[0]["header_stamp_ns"] for row in stale),
                f"Resume did not use a new capture: {run}")

        def capture_rate(samples):
            return (len(samples) - 1) * 1e9 / (samples[-1]["header_stamp_ns"] - samples[0]["header_stamp_ns"])

        rows.append({"round": run, "pid": observed[run]["pid"], "first_frame_s": result["first_frame_s"],
                     "before_frames": len(before), "before_capture_hz": capture_rate(before),
                     "before_receive_hz": result["before_interrupt"]["rate_hz"],
                     "first_new_capture_ns": resume[0]["header_stamp_ns"],
                     "first_new_receive_monotonic_s": resume[0]["received_monotonic_s"],
                     "resume_ms": result["resumed_first_frame_ms"],
                     "after_frames": len(resume), "after_capture_hz": capture_rate(resume),
                     "after_receive_hz": result["after_interrupt"]["rate_hz"],
                     "rejected_stale": len(stale), "close_ms": result["close_ms"],
                     "exit_code": result["returncode"], "residual_processes": len(processes["remaining"])})
    write_csv(output / "observer-summary.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--course-audit", required=True, type=Path)
    parser.add_argument("--observer", required=True, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    audit_replay(args.repo.resolve(), args.model.resolve(), args.output)
    audit_scores(args.repo.resolve(), args.output, read_json(args.course_audit))
    audit_observer(args.observer, args.output)
    print("Verified archives, encoded fixtures, score panels and observer timestamps.")


if __name__ == "__main__":
    main()
