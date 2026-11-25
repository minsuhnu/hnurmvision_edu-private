"""Prepare and score passive vision replay with unused labels and digital scaling."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


CLASSES = {2: "B3", 3: "B4", 6: "BS"}
SCALES = (1.0, 0.75, 0.50, 0.35, 0.25)
EVIDENCE = Path(__file__).resolve().parents[1] / "lesson04_evidence"
BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_list(path, images):
    path.write_text("".join(f"{image}\n" for image in images), encoding="utf-8")


def image_fingerprint(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        size = image.size
        image.draft("L", (32, 32))
        thumbnail = image.convert("L").resize((32, 32), BILINEAR)
    low_freq = cv2.dct(np.asarray(thumbnail, dtype=np.float32))[:8, :8].reshape(-1)[1:]
    perceptual = int.from_bytes(np.packbits(low_freq > np.median(low_freq)).tobytes(), "big")
    return digest, perceptual, size


def read_labels(path):
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        class_text, *coords = line.split()
        class_id = int(class_text)
        coords = [float(value) for value in coords]
        if len(coords) != 12 or not all(math.isfinite(value) for value in coords):
            raise ValueError(f"Invalid four-point label: {path}")
        # Dataset label order is top-left, bottom-left, bottom-right, top-right.
        points = np.asarray(coords[4:]).reshape(4, 2)[[0, 3, 2, 1]].tolist()
        labels.append({"class_id": class_id, "corners": points})
    return labels


def co_label_counts(dataset, reserved):
    pairs = {(2, 3): "B3+B4", (2, 6): "B3+BS", (3, 6): "B4+BS"}
    result = {}
    for split in ("train", "val"):
        counts = {name: {"frames": 0, "outside_previous_names": 0} for name in pairs.values()}
        for path in (dataset / split / "labels").glob("*.txt"):
            class_ids = {label["class_id"] for label in read_labels(path)}
            for pair, name in pairs.items():
                if set(pair) <= class_ids:
                    counts[name]["frames"] += 1
                    counts[name]["outside_previous_names"] += f"{path.stem}.jpg" not in reserved
        result[split] = counts
    return result


def build_holdout(dataset, used_split, output, per_class):
    used = json.loads(used_split.read_text(encoding="utf-8"))
    reserved = {filename for split in ("train", "val") for filename in used[split]["filenames"]}
    digests, signatures = set(), []
    for split in ("train", "val"):
        for filename in sorted(used[split]["filenames"]):
            digest, perceptual, _ = image_fingerprint(dataset / split / "images" / filename)
            digests.add(digest)
            signatures.append(perceptual)

    # Rank images before inference. The seed keeps selection stable across machines.
    images = sorted((dataset / "val" / "images").glob("*.jpg"),
                    key=lambda path: hashlib.sha256(f"round3:{path.name}".encode()).digest())
    counts, excluded = Counter(), Counter()
    selected = []
    for path in images:
        if path.name in reserved:
            excluded["previous_split_name"] += 1
            continue
        label_path = dataset / "val" / "labels" / f"{path.stem}.txt"
        labels = read_labels(label_path)
        available = [label for label in labels if label["class_id"] in CLASSES
                     and counts[label["class_id"]] < per_class]
        if not available:
            continue
        digest, perceptual, (width, height) = image_fingerprint(path)
        if digest in digests:
            excluded["exact_bytes"] += 1
            continue
        nearest = min((perceptual ^ other).bit_count() for other in signatures)
        if nearest <= 5:
            excluded["perceptual_hash_distance_le_5"] += 1
            continue
        anchor = min(available, key=lambda label: (counts[label["class_id"]], label["class_id"]))
        counts[anchor["class_id"]] += 1
        selected.append({"image": str(path), "image_sha256": digest, "width": width, "height": height,
                         "label": str(label_path), "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                         "nearest_hash_distance": nearest, "anchor": labels.index(anchor), "labels": labels})
        digests.add(digest)
        signatures.append(perceptual)
        if len(selected) == per_class * len(CLASSES):
            break

    write_list(output / "course.inputs.txt", [row["image"] for row in selected])
    write_json(output / "course.manifest.json", {"previous_split_sha256": hashlib.sha256(used_split.read_bytes()).hexdigest(),
               "previous_unique_names": len(reserved), "requested_per_class": per_class,
               "selected_counts": counts, "excluded_in_scan": excluded,
               "source_annotation_cooccurrence": co_label_counts(dataset, reserved), "images": selected})


def build_scale_proxy(output):
    rows = []
    for batch in ("run04", "run02"):
        root = EVIDENCE / batch
        capture, = root.glob("part2c2_dataset_*")
        verified = json.loads((root / "validation.json").read_text(encoding="utf-8"))["frames"]
        indexed = {frame["frame_uid"]: frame for frame in verified}
        for source in sorted((capture / "images").glob("*.png"))[::10]:
            verification = indexed[source.stem]
            if not verification["ros_exact_stamp_matched"] or not verification["geometry"]:
                raise ValueError(f"Source frame has no verified reference: {source}")
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode source frame: {source}")
            height, width = image.shape[:2]
            x, y = verification["geometry"]["projected_gt"]
            for scale in SCALES:
                if scale == 1:
                    destination, center = source, (x, y)
                else:
                    reduced_width, reduced_height = round(width * scale), round(height * scale)
                    reduced = cv2.resize(image, (reduced_width, reduced_height), interpolation=cv2.INTER_AREA)
                    left, top = (width - reduced_width) // 2, (height - reduced_height) // 2
                    canvas = np.zeros_like(image)
                    canvas[top:top + reduced_height, left:left + reduced_width] = reduced
                    center = (left + (x + 0.5) * reduced_width / width - 0.5,
                              top + (y + 0.5) * reduced_height / height - 0.5)
                    destination = output / f"{batch}-{source.stem}-{round(scale * 100):02d}.png"
                    if not cv2.imwrite(str(destination), canvas):
                        raise OSError(f"Cannot write stress test image: {destination}")
                rows.append({"image": str(destination), "source": str(source), "batch": batch,
                             "scene": verification["geometry"]["scene"], "scale": scale, "center": center})
    write_list(output / "scaled.inputs.txt", [row["image"] for row in rows])
    write_json(output / "scaled.manifest.json", rows)


def replay_rows(path, manifest):
    with path.open(encoding="utf-8") as stream:
        output = [json.loads(line) for line in stream]
    if [row["image"] for row in output] != [row["image"] for row in manifest]:
        raise ValueError(f"Replay order or image list differs from manifest: {path}")
    return zip(manifest, output)


def bounds(corners):
    x, y = zip(*corners)
    return min(x), min(y), max(x), max(y)


def intersection_over_union(first, second):
    a, b, c, d = first
    e, f, g, h = second
    intersection = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
    union = (c - a) * (d - b) + (g - e) * (h - f) - intersection
    return intersection / union if union > 0 else 0


def score_course(path, manifest):
    summary = {name: Counter() for name in CLASSES.values()}
    failures = []
    for frame, row in replay_rows(path, manifest):
        anchor = frame["labels"][frame["anchor"]]
        label = CLASSES[anchor["class_id"]]
        counter = summary[label]
        truth = bounds([(x * frame["width"], y * frame["height"]) for x, y in anchor["corners"]])
        candidates = [(intersection_over_union(truth, bounds(d["corners"])), d["class_id"])
                      for d in row["detections"]]
        overlap, detected_id = max(candidates, key=lambda result: result[0], default=(0, -1))
        counter["frames"] += 1
        counter["located"] += overlap >= 0.5
        counter["correct_id"] += overlap >= 0.5 and detected_id == anchor["class_id"]
        counter["wrong_id"] += overlap >= 0.5 and detected_id not in (-1, anchor["class_id"])
        if overlap < 0.5 or detected_id != anchor["class_id"]:
            failures.append({"image": frame["image"], "expected": label, "observed_id": detected_id,
                             "iou": overlap})
    return {"counts": summary, "examples_to_review": failures}


def score_scale(path, manifest):
    summary = {}
    for frame, row in replay_rows(path, manifest):
        scale = frame["scale"]
        scene = {0: "static", 1: "translation"}[frame["scene"]]
        bucket = summary.setdefault(str(scale), {}).setdefault(scene, Counter())
        tolerance = max(2, 8 * scale)
        distances = [math.dist([sum(axis) / 4 for axis in zip(*d["corners"])], frame["center"])
                     for d in row["detections"]]
        bucket["frames"] += 1
        bucket["matched"] += any(distance <= tolerance for distance in distances)
        bucket["exact_pair"] += row["comparison"]["equal"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("dataset", type=Path)
    prepare.add_argument("used_split", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--per-class", type=int, default=18)
    score = commands.add_parser("score")
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    output = args.output.resolve()
    if args.action == "prepare":
        if args.per_class < 1 or output.exists():
            parser.error("Use a positive sample count and a new output directory")
        output.mkdir()
        build_holdout(args.dataset.resolve(), args.used_split, output, args.per_class)
        build_scale_proxy(output)
    else:
        course = json.loads((output / "course.manifest.json").read_text(encoding="utf-8"))
        scaled = json.loads((output / "scaled.manifest.json").read_text(encoding="utf-8"))
        summary = {"course": {mode: score_course(output / f"course.{mode}.jsonl", course["images"])
                              for mode in ("pose", "hybrid-fresh")},
                   "digital_scale_proxy": score_scale(output / "scaled.opencv-compare.jsonl", scaled)}
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
