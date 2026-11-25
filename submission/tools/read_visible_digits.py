"""Read printed digits from saved image crops using a font-only neural model."""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_ROOT = Path("/usr/share/fonts/truetype")
TRAIN_FONTS = ("dejavu/DejaVuSans-Bold.ttf", "dejavu/DejaVuSansMono-Bold.ttf",
               "dejavu/DejaVuSerif-Bold.ttf", "liberation/LiberationSans-Bold.ttf",
               "liberation/LiberationMono-Bold.ttf")
TEST_FONTS = ("dejavu/DejaVuSansCondensed.ttf", "liberation/LiberationSerif-Bold.ttf")
SIZE = 28


def centered(image, width, height, shift=(0, 0)):
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    x = (SIZE - width) // 2 + shift[0]
    y = (SIZE - height) // 2 + shift[1]
    canvas[y:y + height, x:x + width] = resized
    return canvas


def font_samples(fonts, count, rng, reject_other):
    features, labels = [], []
    glyph_classes = [(str(digit), digit, count) for digit in range(10)]
    if reject_other:
        glyph_classes.extend((symbol, 10, max(2, count // 3)) for symbol in "ABCEHIKMNOPRSTXYZ*+?")
    for name in fonts:
        font = ImageFont.truetype(str(FONT_ROOT / name), 68)
        for symbol, class_id, examples in glyph_classes:
            glyph = Image.new("L", (100, 100))
            ImageDraw.Draw(glyph).text((12, 5), symbol, fill=255, font=font)
            glyph = np.asarray(glyph.crop(glyph.getbbox()))
            for _ in range(examples):
                height = int(rng.integers(22, 25))
                width = min(24, max(4, round(height * glyph.shape[1] / glyph.shape[0] * rng.uniform(.83, 1.19))))
                shift = tuple(int(x) for x in rng.integers(-1, 2, size=2))
                example = centered(glyph, width, height, shift)
                transform = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), rng.uniform(-10, 10), 1)
                example = cv2.warpAffine(example, transform, (SIZE, SIZE))
                features.append(example.reshape(-1) / 255.0)
                labels.append(class_id)
    return np.asarray(features, np.float32), np.asarray(labels, np.int32)


def train(output, reject_other):
    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(42)
    cv2.setRNGSeed(42)
    data, labels = font_samples(TRAIN_FONTS, 28, rng, reject_other)
    classes = 11 if reject_other else 10
    targets = np.full((len(labels), classes), -1, np.float32)
    targets[np.arange(len(labels)), labels] = 1
    model = cv2.ml.ANN_MLP_create()
    model.setLayerSizes(np.array([SIZE * SIZE, 36, classes], dtype=np.int32))
    model.setActivationFunction(cv2.ml.ANN_MLP_SIGMOID_SYM, 1, 1)
    model.setTrainMethod(cv2.ml.ANN_MLP_RPROP)
    model.setTermCriteria((cv2.TERM_CRITERIA_COUNT, 32, 0))
    started = time.perf_counter()
    if not model.train(data, cv2.ml.ROW_SAMPLE, targets):
        raise RuntimeError("ANN training failed")
    test, expected = font_samples(TEST_FONTS, 12, rng, reject_other)
    _, raw = model.predict(test)
    model.save(str(output))
    print(json.dumps({"train_samples": len(labels), "held_out_font_samples": len(expected),
                      "held_out_font_accuracy": float(np.mean(raw.argmax(axis=1) == expected)),
                      "seconds": time.perf_counter() - started,
                      "training_fonts": TRAIN_FONTS, "test_fonts": TEST_FONTS,
                      "has_non_digit_class": reject_other}))


def extract_glyph(gray, offset):
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = np.uint8(gray > threshold + offset)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = gray.shape
    viable = []
    for i, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if width < .12 * w or height < .37 * h or area < .04 * w * h:
            continue
        if left == 0 or left + width == w or top == 0 or top + height == h:
            continue
        # Favor a large, central connected glyph, with room for an unrecognized result.
        cx, cy = centers[i]
        centrality = math.hypot((cx - w / 2) / w, (cy - h / 2) / h)
        if centrality <= .26:
            viable.append((area / (1 + 3 * centrality), i))
    if not viable:
        return None
    _, label = max(viable)
    x, y, width, height, _ = stats[label]
    shape = np.uint8(labels[y:y + height, x:x + width] == label) * 255
    factor = 24 / max(width, height)
    return centered(shape, max(1, round(width * factor)), max(1, round(height * factor)))


def classify(model, image, corners):
    points = np.asarray(corners, dtype=np.float32)
    center = tuple(float(x) for x in points.mean(axis=0))
    width = (np.linalg.norm(points[1] - points[0]) + np.linalg.norm(points[2] - points[3])) / 2
    height = (np.linalg.norm(points[3] - points[0]) + np.linalg.norm(points[2] - points[1])) / 2
    crop_width = round(.82 * width)
    crop_height = round(max(2.55 * height, 1.02 * width))
    if min(crop_width, crop_height) < 10 or max(crop_width, crop_height) > max(image.shape[:2]):
        return {"reason": "crop_size", "digit": None}
    crop = cv2.getRectSubPix(image, (crop_width, crop_height), center)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if np.percentile(gray, 95) - np.percentile(gray, 35) < 14:
        return {"reason": "contrast", "digit": None}
    glyphs = [extract_glyph(gray, offset) for offset in (-4, 4)]
    if any(glyph is None for glyph in glyphs):
        return {"reason": "glyph_geometry", "digit": None}
    samples = np.asarray(glyphs, dtype=np.float32).reshape(2, -1) / 255
    _, responses = model.predict(samples)
    best = responses.argmax(axis=1)
    top = np.sort(responses, axis=1)[:, -2:]
    minimum_activation = float(top[:, 1].min())
    minimum_margin = float((top[:, 1] - top[:, 0]).min())
    if (best == 10).any():
        return {"reason": "non_digit_glyph", "digit": None}
    if best[0] != best[1] or minimum_activation < .25 or minimum_margin < .30:
        return {"reason": "uncertain", "digit": None, "view_digits": best.tolist(),
                "activation": minimum_activation, "margin": minimum_margin}
    return {"reason": "read", "digit": int(best[0]), "activation": minimum_activation, "margin": minimum_margin}


def apply_condition(image, condition):
    if condition == "dim":
        return cv2.convertScaleAbs(image, alpha=.45)
    if condition == "warm":
        return cv2.transform(image, np.diag([.70, 1, 1.25]).astype(np.float32))
    if condition == "blur":
        return cv2.blur(image, (9, 1))
    return image


def read(model_path, detection_path, condition):
    model = cv2.ml.ANN_MLP_load(str(model_path))
    with detection_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            image = cv2.imread(row["image"], cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode {row['image']}")
            image = apply_condition(image, condition)
            started = time.perf_counter()
            objects = [{"corners": item["corners"], **classify(model, image, item["corners"])}
                       for item in row["detections"]]
            print(json.dumps({"image": row["image"], "objects": objects,
                              "elapsed_ms": (time.perf_counter() - started) * 1000}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("train")
    training.add_argument("model", type=Path)
    training.add_argument("--reject-other-glyphs", action="store_true")
    reader = commands.add_parser("read")
    reader.add_argument("model", type=Path)
    reader.add_argument("detections", type=Path)
    reader.add_argument("--condition", choices=("plain", "dim", "warm", "blur"), default="plain")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.action == "train":
        train(args.model, args.reject_other_glyphs)
    else:
        read(args.model, args.detections, args.condition)


if __name__ == "__main__":
    main()
