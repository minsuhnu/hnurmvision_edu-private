"""Offline A/B on synthetic printed wayfinding signs and a font-held-out digit baseline."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version


FONTS = {
    "train": {
        "DejaVu": ["truetype/dejavu/DejaVuSans.ttf", "truetype/dejavu/DejaVuSerif.ttf",
                   "truetype/dejavu/DejaVuSansMono.ttf"],
    },
    "development": {
        "GNU FreeFont": ["truetype/freefont/FreeSans.ttf", "truetype/freefont/FreeSerif.ttf"],
    },
    "holdout": {
        "Liberation": ["truetype/liberation2/LiberationSans-Regular.ttf",
                       "truetype/liberation2/LiberationSerif-Regular.ttf",
                       "truetype/liberation2/LiberationMono-Regular.ttf"],
        "URW": ["opentype/urw-base35/NimbusRoman-Regular.otf"],
    },
}
CONDITIONS = ("neutral", "bright-strips", "thin-border", "oblique", "exposure",
              "low-light", "blur", "small-print", "washed-out")
METHODS = ("value-only", "value-plus-saturation")
MIN_VALUE, MIN_SATURATION = 92, 72
WIDTH, HEIGHT = 144, 96
CANONICAL = np.float32([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]])
BOX_TOLERANCE = 10.0
GLYPH_MIN_CONTRAST, GLYPH_MIN_MARGIN = 24, 0.025


def fonts(root, split):
    for source, names in FONTS[split].items():
        for name in names:
            yield source, root / name


def glyph_mask(digit, path, size):
    font = ImageFont.truetype(str(path), size)
    image = Image.new("L", (64, 64), 0)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = draw.textbbox((0, 0), str(digit), font=font)
    draw.text(((64 - x1 + x0) // 2 - x0, (64 - y1 + y0) // 2 - y0),
              str(digit), fill=255, font=font)
    return np.asarray(image)


def render(path, digit, condition, seed):
    rng = np.random.default_rng(seed)
    image = np.full((240, 320, 3), 29, np.uint8)
    stripes = (((18, 25), (112, 63)), ((198, 165), (299, 220)))
    if condition == "bright-strips":
        for top_left, bottom_right in stripes:
            cv.rectangle(image, top_left, bottom_right, (199, 201, 202), -1)
    sign = np.full((HEIGHT, WIDTH, 3), 55, np.uint8)
    border = 2 if condition == "thin-border" else 6
    border_bgr = (184, 195, 183) if condition == "washed-out" else (70, 226, 128)
    cv.rectangle(sign, (0, 0), (WIDTH - 1, HEIGHT - 1), border_bgr, 2 * border - 1)
    mask = glyph_mask(digit, path, 16 if condition == "small-print" else 55)
    sign[16:80, 40:104] = (55 + mask.astype(np.float32)[..., None] * (180 / 255)).astype(np.uint8)
    corners = np.float32([[120, 68], [263, 68], [263, 163], [120, 163]])
    if condition == "oblique":
        corners += np.float32([[25, 2], [-8, -18], [7, 8], [-16, 7]])
    if condition == "small-print":
        corners = (corners - corners.mean(axis=0)) * 0.66 + corners.mean(axis=0)
    corners += rng.integers(-4, 5, corners.shape)
    mapping = cv.getPerspectiveTransform(CANONICAL, corners)
    cv.warpPerspective(sign, mapping, (320, 240), dst=image, borderMode=cv.BORDER_TRANSPARENT)
    if condition == "blur":
        image = cv.GaussianBlur(image, (13, 13), 3.1)
    exposure = {"exposure": 0.55, "low-light": 0.32}.get(condition, 1.0)
    image = np.clip(image * exposure + rng.normal(0, 2.0, image.shape[:2])[..., None], 0, 255).astype(np.uint8)
    return image, corners


def segment(image, method):
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (0, MIN_SATURATION if method == METHODS[1] else 0, MIN_VALUE),
                      (179, 255, 255))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    quadrilaterals = []
    for contour in contours:
        if cv.contourArea(contour) < 500:
            continue
        polygon = cv.approxPolyDP(contour, 0.018 * cv.arcLength(contour, True), True)
        if len(polygon) == 4 and cv.isContourConvex(polygon):
            points = polygon.reshape(4, 2)
            offsets = points - points.mean(axis=0)
            angles = np.arctan2(offsets[:, 1], offsets[:, 0])
            points = points[np.argsort(angles)]
            quadrilaterals.append(np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0))
    return sorted(quadrilaterals, key=lambda points: tuple(points.ravel()))


def geometry(image, truth, method):
    candidates = segment(image, method)
    errors = [float(np.linalg.norm(quad - truth, axis=1).mean()) for quad in candidates]
    best = min(range(len(errors)), key=errors.__getitem__, default=None)
    matched = best is not None and errors[best] <= BOX_TOLERANCE
    return matched, errors[best] if matched else None, candidates


def features(image):
    positions = cv.findNonZero(image)
    if positions is None:
        return None
    x, y, width, height = cv.boundingRect(positions)
    scale = 24 / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    patch = cv.resize(image[y:y + height, x:x + width], size, interpolation=cv.INTER_AREA)
    answer = np.zeros((28, 28), np.float32)
    x0, y0 = (28 - size[0]) // 2, (28 - size[1]) // 2
    answer[y0:y0 + size[1], x0:x0 + size[0]] = patch / 255
    return answer


def classify(image, truth, templates):
    transform = cv.getPerspectiveTransform(truth, CANONICAL)
    gray = cv.cvtColor(cv.warpPerspective(image, transform, (WIDTH, HEIGHT)), cv.COLOR_BGR2GRAY)
    crop = gray[17:79, 43:101]
    if np.percentile(crop, 99.8) - np.median(crop) < GLYPH_MIN_CONTRAST:
        return None, None, None
    _, mask = cv.threshold(crop, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    glyph = features(mask)
    if glyph is None:
        return None, None, None
    per_digit = {digit: min(float(np.square(glyph - candidate).mean()) for candidate in digits)
                 for digit, digits in templates.items()}
    first, second = sorted(per_digit, key=per_digit.get)[:2]
    gap = per_digit[second] - per_digit[first]
    return first if gap >= GLYPH_MIN_MARGIN else None, per_digit[first], gap


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def better_summary(rows):
    summary = []
    for condition in CONDITIONS:
        for method in METHODS:
            subset = [row for row in rows if row["condition"] == condition and row["method"] == method]
            errors = [row["corner_mae_px"] for row in subset if row["localized"]]
            summary.append({
                "condition": condition, "method": method, "images": len(subset),
                "localized": len(errors), "missed": len(subset) - len(errors),
                "extra_candidates": sum(row["extra_candidates"] for row in subset),
                "images_with_extras": sum(row["extra_candidates"] != 0 for row in subset),
                "corner_mae_px": float(np.mean(errors)) if errors else None,
                "corner_mae_p95_px": float(np.percentile(errors, 95)) if errors else None,
            })
    return summary


def annotate(image, truth, candidates, heading):
    panel = image.copy()
    cv.polylines(panel, [np.rint(truth).astype(np.int32)], True, (255, 194, 64), 1)
    for quad in candidates:
        cv.polylines(panel, [quad], True, (89, 155, 250), 2)
    canvas = cv.copyMakeBorder(panel, 28, 0, 0, 0, cv.BORDER_CONSTANT, value=(18, 23, 38))
    cv.putText(canvas, heading, (8, 19), cv.FONT_HERSHEY_SIMPLEX, 0.50, (234, 242, 252), 1, cv.LINE_AA)
    return canvas


def run(out, font_root):
    cv.setNumThreads(1)
    out.mkdir(parents=True)
    (out / "samples").mkdir()
    templates = {digit: [features(glyph_mask(digit, path, 55)) for _, path in fonts(font_root, "train")]
                 for digit in range(10)}
    cases = []
    numbers, rows, timings = [], [], []
    saturation_evidence = {"colored_border": [], "neutral_strip": [], "washed_out_border": []}
    confusion = {str(digit): Counter({str(i): 0 for i in range(10)} | {"unknown": 0}) for digit in range(10)}
    for split in ("development", "holdout"):
        for source, path in fonts(font_root, split):
            for digit in range(10):
                for condition in CONDITIONS:
                    seed = 3419 + len(cases) + len(numbers)
                    image, truth = render(path, digit, condition, seed)
                    name = f"{path.stem}-{digit}-{condition}"
                    input_hash = hashlib.sha256(image.tobytes()).hexdigest()
                    label, distance, gap = classify(image, truth, templates)
                    outcome = "unknown" if label is None else ("correct" if label == digit else "wrong")
                    numbers.append({"case": name, "split": split, "source_group": source, "font": path.name,
                                    "condition": condition, "seed": seed, "decoded_sha256": input_hash,
                                    "expected": digit, "observed": label, "outcome": outcome,
                                    "min_distance": distance, "margin": gap})
                    if split == "holdout":
                        confusion[str(digit)][str(label) if label is not None else "unknown"] += 1
                        cases.append((name, source, condition, digit, seed, image, input_hash, truth))
                    elif condition in ("neutral", "bright-strips", "washed-out"):
                        hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
                        if condition == "bright-strips":
                            saturation_evidence["neutral_strip"].extend(hsv[33:48, 33:99, 1].ravel())
                        else:
                            group = "colored_border" if condition == "neutral" else "washed_out_border"
                            rectify = cv.getPerspectiveTransform(truth, CANONICAL)
                            panel = cv.warpPerspective(hsv, rectify, (WIDTH, HEIGHT),
                                                       flags=cv.INTER_NEAREST)
                            saturation_evidence[group].extend(panel[2:4, 12:105, 1].ravel())

    for round_no in range(1, 4):
        methods = METHODS if round_no != 2 else METHODS[::-1]
        for method in methods:
            wall = time.perf_counter_ns()
            raw = []
            for _, _, _, _, _, image, _, truth in cases:
                start = time.perf_counter_ns()
                geometry(image, truth, method)
                raw.append((time.perf_counter_ns() - start) / 1e6)
            wall_ms = (time.perf_counter_ns() - wall) / 1e6
            timings.append({"round": round_no, "method": method, "samples": len(raw),
                            "first_ms": raw[0], "later_p50_ms": float(np.percentile(raw[1:], 50)),
                            "later_p95_ms": float(np.percentile(raw[1:], 95)),
                            "wall_ms": wall_ms,
                            "geometry_ms": sum(raw), "per_frame_ms": raw})

    for name, source, condition, digit, seed, image, input_hash, truth in cases:
        predictions = {}
        for method in METHODS:
            match, error, candidates = geometry(image, truth, method)
            predictions[method] = candidates
            rows.append({
                "case": name, "source_group": source, "condition": condition, "digit": digit,
                "seed": seed, "decoded_sha256": input_hash, "method": method, "localized": int(match),
                "corner_mae_px": error, "candidate_count": len(candidates),
                "extra_candidates": len(candidates) - int(match),
                "ground_truth_xy": json.dumps(truth.tolist()),
                "candidates_xy": json.dumps([quad.tolist() for quad in candidates]),
            })
        if name.startswith("LiberationSans-Regular-") and digit == 4:
            left = annotate(image, truth, predictions[METHODS[0]], "Value only")
            right = annotate(image, truth, predictions[METHODS[1]], "Value + saturation")
            cv.imwrite(str(out / "samples" / (condition + ".png")), np.hstack((left, right)))
    write_csv(out / "geometry.csv", rows)
    write_csv(out / "digits.csv", numbers)
    digit_summary = [{"split": split, "condition": condition, **{
        outcome: sum(row["split"] == split and row["condition"] == condition and row["outcome"] == outcome
                     for row in numbers) for outcome in ("correct", "unknown", "wrong")}}
        for split in ("development", "holdout") for condition in CONDITIONS]
    summary = {
        "runtime": {"python": platform.python_version(), "opencv": cv.__version__, "numpy": np.__version__,
                    "pillow": pillow_version, "opencv_threads": cv.getNumThreads()},
        "condition_count": len(CONDITIONS), "holdout_frames": len(cases), "development_frames": len(numbers) - len(cases),
        "matching_corner_mae_max_px": BOX_TOLERANCE, "value_min": MIN_VALUE, "saturation_min": MIN_SATURATION,
        "development_saturation": {group: {"pixels": len(values),
                                           "p05": float(np.percentile(values, 5)),
                                           "p95": float(np.percentile(values, 95))}
                                   for group, values in saturation_evidence.items()},
        "digit_margin_min": GLYPH_MIN_MARGIN, "digit_contrast_min": GLYPH_MIN_CONTRAST,
        "font_sources": {split: [{"provider": source, "file": str(path.relative_to(font_root)),
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                 for source, path in fonts(font_root, split)] for split in FONTS},
        "geometry": better_summary(rows), "digits": digit_summary, "holdout_confusion": confusion,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(f"Generated {len(cases)} held-out sign images; wrote {len(rows)} geometry and {len(numbers)} digit rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font-root", type=Path, default=Path("/usr/share/fonts"))
    args = parser.parse_args()
    run(args.out, args.font_root)
