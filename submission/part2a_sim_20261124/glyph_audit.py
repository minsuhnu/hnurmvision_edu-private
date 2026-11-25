"""Audit the existing font reader on saved simulator images with supplied crops."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'submission/tools'))
from read_visible_digits import apply_condition, classify

SUBMISSION = REPO / 'submission'
MODEL = SUBMISSION / 'neural_replay_round5/font_digits_reject.xml'
RUNS = ('run02', 'run04')
CONDITIONS = ('plain', 'dim', 'blur')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def audit_run(run, model):
    directory = SUBMISSION / 'lesson04_evidence' / run
    manifest_path, = directory.glob('part2c2_dataset_*/manifest.json')
    manifest = load_json(manifest_path)
    validation_path = directory / 'validation.json'
    reference = {row['frame_uid']: row for row in load_json(validation_path)['frames']}
    groups = {}
    image_hashes = set()
    for frame in manifest['frames']:
        paired = reference[frame['frame_uid']]
        frame_reference = paired['geometry']
        if not paired['ros_exact_stamp_matched'] or frame_reference is None:
            raise ValueError(f"Missing verified image-reference pairing on {frame['frame_uid']}")
        expected = {0: 3, 1: 4}[frame_reference['scene']]
        image_path = manifest_path.parent / frame['image_path']
        payload = image_path.read_bytes()
        fingerprint = sha256(payload)
        if fingerprint != frame['image_sha256']:
            raise ValueError(f'Mismatched image hash on {image_path}')
        image_hashes.add(fingerprint)
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Unable to decode {image_path}')

        # These are an externally supplied center and a fixed teaching-image crop,
        # not locations estimated by the reader. The program outputs counts only.
        x, y = frame_reference['projected_gt']
        corners = [[x-32, y-13.5], [x+32, y-13.5], [x+32, y+13.5], [x-32, y+13.5]]
        for condition in CONDITIONS:
            sample = apply_condition(image, condition)
            outcome = classify(model, sample, corners)
            group = groups.setdefault(condition, {}).setdefault(str(expected), Counter())
            group['n'] += 1
            predicted = outcome['digit']
            group['correct'] += predicted == expected
            group['wrong'] += predicted is not None and predicted != expected
            group['abstain'] += predicted is None
            if predicted is None:
                group['abstain_' + outcome['reason']] += 1

    for groups_by_digit in groups.values():
        for counters in groups_by_digit.values():
            assert counters['n'] == counters['correct'] + counters['wrong'] + counters['abstain']
    return dict(counts=groups, verified_image_count=len(manifest['frames']),
                unique_image_file_hashes=len(image_hashes),
                manifest_sha256=sha256(manifest_path.read_bytes()),
                validation_sha256=sha256(validation_path.read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    model = cv2.ml.ANN_MLP_load(str(MODEL))
    results = dict(scope='Saved teaching simulator images only, given reference crop, classification counts only.',
                   model_sha256=sha256(MODEL.read_bytes()), opencv_version=cv2.__version__,
                   original_capture_sessions=RUNS,
                   notes=['Fixed image crop, not a localization or end-to-end test.',
                          'No retraining. Frames within each recording are temporally correlated.',
                          'Dim and blur are synthetic perturbations, not new camera captures.'],
                   runs={run: audit_run(run, model) for run in RUNS})
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(results, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
