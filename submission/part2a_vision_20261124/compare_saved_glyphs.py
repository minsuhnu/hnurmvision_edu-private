"""Compare written-digit readers on saved, reference-cropped teaching images."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from read_visible_digits import classify

EVIDENCE = ROOT / 'lesson04_evidence'
MODEL = ROOT / 'neural_replay_round5/font_digits_reject.xml'
CAPTURES = ('run02', 'run04')
CONDITIONS = ('original', 'dim_45', 'dim_25', 'horizontal_blur', 'small_blurred', 'blank')
EXPECTED = {0: 3, 1: 4}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def extract_patch(image, x, y):
    left, top = int(x) - 48, int(y) - 48
    patch = image[top:top + 96, left:left + 96]
    if left < 0 or top < 0 or patch.shape != (96, 96, 3):
        raise ValueError('Reference crop is outside the saved image')
    cx, cy = x - left, y - top
    corners = [[cx - 32, cy - 13.5], [cx + 32, cy - 13.5],
               [cx + 32, cy + 13.5], [cx - 32, cy + 13.5]]
    return patch, corners


def condition_patch(patch, name):
    if name == 'original':
        return patch
    if name == 'dim_45':
        return cv2.convertScaleAbs(patch, alpha=.45)
    if name == 'dim_25':
        return cv2.convertScaleAbs(patch, alpha=.25)
    if name == 'horizontal_blur':
        return cv2.blur(patch, (9, 1), borderType=cv2.BORDER_REFLECT_101)
    if name == 'small_blurred':
        reduced = cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)
        return cv2.resize(reduced, (96, 96), interpolation=cv2.INTER_LINEAR)
    if name == 'blank':
        # Same mean intensity as the crop, with its spatial glyph signal removed.
        return np.broadcast_to(patch.mean(axis=(0, 1)).round().astype(np.uint8), patch.shape).copy()
    raise ValueError(name)


def compare(model, patch, corners):
    baseline = classify(model, patch, corners)
    if baseline['digit'] is not None:
        return baseline, baseline
    gray = cv2.cvtColor(patch[14:82, 24:72], cv2.COLOR_BGR2GRAY)
    dark, bright = np.percentile(gray, (25, 95))
    span = bright - dark
    if span < 6.0 or span >= 95.0:
        return baseline, baseline
    gain = min(4.0, 110.0 / span)
    boosted = np.uint8(np.clip((patch.astype(np.float32) - dark) * gain, 0, 255))
    return baseline, classify(model, boosted, corners)


def add_outcome(counter, result, expected):
    counter['samples'] += 1
    digit = result['digit']
    if digit is None:
        counter['abstained'] += 1
        counter[f"abstained_{result['reason']}"] += 1
        bucket = 'correct' if expected is None else 'missed'
    elif digit == expected:
        bucket = 'correct'
    else:
        bucket = 'wrong'
    counter[bucket] += 1


def audit_capture(capture, model):
    folder = EVIDENCE / capture
    manifest, = folder.glob('part2c2_dataset_*/manifest.json')
    validation = folder / 'validation.json'
    verified = {frame['frame_uid']: frame for frame in json_file(validation)['frames']}
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    hashes = set()

    for frame in json_file(manifest)['frames']:
        reference = verified[frame['frame_uid']]
        if not reference['ros_exact_stamp_matched'] or reference['geometry'] is None:
            raise ValueError(f"Unverified reference for {frame['frame_uid']}")
        source = (manifest.parent / frame['image_path']).read_bytes()
        fingerprint = sha256(source)
        if fingerprint != frame['image_sha256']:
            raise ValueError(f"Incorrect image hash for {frame['frame_uid']}")
        if fingerprint in hashes:
            raise ValueError(f"Duplicate image in {capture}")
        hashes.add(fingerprint)
        image = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Invalid image for {frame['frame_uid']}")
        geometry = reference['geometry']
        digit = EXPECTED[geometry['scene']]
        patch, corners = extract_patch(image, *geometry['projected_gt'])
        for condition in CONDITIONS:
            expected = None if condition == 'blank' else digit
            sample = condition_patch(patch, condition)
            raw, enhanced = compare(model, sample, corners)
            for method, result in (('original', raw), ('contrast_retry', enhanced)):
                add_outcome(scores[condition][str(digit)][method], result, expected)

    return {'images': len(hashes), 'counts': scores, 'manifest_sha256': sha256(manifest.read_bytes()),
            'reference_sha256': sha256(validation.read_bytes())}, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    model = cv2.ml.ANN_MLP_load(str(MODEL))
    reports = {}
    seen = set()
    for capture in CAPTURES:
        report, digests = audit_capture(capture, model)
        if seen & digests:
            raise ValueError(f'Duplicate image bytes across captures at {capture}')
        seen.update(digests)
        reports[capture] = report
    output = {
        'purpose': 'Offline written-digit classification in reference-supplied crops. Aggregate outputs only.',
        'model_sha256': sha256(MODEL.read_bytes()),
        'opencv_version': cv2.__version__,
        'unique_image_file_hashes': len(seen),
        'notes': [
            'Both methods use the same saved ANN weights and reference crop.',
            'Contrast retry runs only when the original reader abstains.',
            'The two recordings were already part of earlier project evaluations.',
            'Dim, blur, downsampled and blank inputs are synthetic stress conditions, not new captures.',
            'Digit and motion are confounded: 3 is static, 4 translates in both captures.',
            'No coordinates, detector output, or live control interfaces are exported.',
        ],
        'captures': reports,
    }
    with args.output.open('x', encoding='utf-8') as target:
        json.dump(output, target, indent=2)
        target.write('\n')


if __name__ == '__main__':
    main()
