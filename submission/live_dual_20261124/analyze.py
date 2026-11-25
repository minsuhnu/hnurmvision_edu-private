"""Summarize exported scores and same-window frame logs, then decode every recording."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

import cv2

ROOT = Path(__file__).resolve().parent
CLASSES = ('B1', 'B2', 'B3', 'B4', 'B5', 'BO', 'BS', 'R1', 'R2', 'R3', 'R4', 'R5', 'RO', 'RS')


def jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def distributions(values):
    if not values:
        return {}
    ordered = sorted(values)
    def quantile(fraction):
        index = fraction * (len(ordered)-1)
        low = int(index)
        high = min(low+1, len(ordered)-1)
        return ordered[low] + (index-low) * (ordered[high]-ordered[low])
    return dict(n=len(ordered), mean=statistics.fmean(ordered), p50=quantile(.5),
                p95=quantile(.95), p99=quantile(.99), max=ordered[-1])


def video_metadata(path):
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), path
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = 0
    try:
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            frames += 1
    finally:
        capture.release()
    recorder_metadata = json.loads(Path(str(path)+'.recording.json').read_text())
    assert frames == declared == recorder_metadata['frames'] and fps > 0, (path, frames, declared)
    return dict(frames=frames, width=width, height=height, fps=fps, duration_s=frames/fps,
                wall_duration_s=recorder_metadata['wall_duration_s'],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def scene_metrics(folder, scene, number, index, mode_logs, verify_videos):
    name = f'{scene}_{number}'
    trial = json.loads((folder/f'{name}_timing.json').read_text())
    score = json.loads((folder/f'{name}_scores.json').read_text())['targets'][index]
    start, stop = trial['start'], trial['stop']
    aims, timing, det = ([entry for entry in log if start <= entry['t'] < stop]
                         for log in mode_logs)
    assert aims and timing and det, (folder, name, [len(aims), len(timing), len(det)])
    classes = Counter(CLASSES[x['class_id']] if 0 <= x['class_id'] < len(CLASSES) else 'unknown'
                      for entry in det for x in entry['detections'])
    observations = [entry for entry in aims if entry['observed']]
    control_intervals = [start, *[entry['t'] for entry in aims if entry['control']], stop]
    counts = Counter(len(entry['detections']) for entry in det)
    result = dict(backend=folder.name, scene=scene, attempt=number, score=score,
                  timed_wall_s=stop-start, score_verified=True, failures=trial['failures'],
                  processed_frames=len(aims), processed_fps=len(aims)/(stop-start),
                  observed_frames=len(observations), observed_ratio=len(observations)/len(aims),
                  velocity_valid_frames=sum(bool(x['velocity_valid']) for x in aims),
                  control_frames=sum(bool(x['control']) for x in aims),
                  max_interval_without_control_s=max(b-a for a,b in zip(control_intervals,control_intervals[1:])),
                  processing_ms=distributions([x['processing_ms'] for x in aims]),
                  processed_age_ms=distributions([x['age_ms'] for x in aims]),
                  preview_sampled_latest_result_age_ms=distributions(
                      [x['result_age_ms'] for x in timing if x['result_age_ms'] >= 0]),
                  result_ages_over_150_count=sum(x['age_ms'] > 150 for x in aims),
                  preview_ages_over_150_count=sum(x['result_age_ms'] > 150 for x in timing),
                  preview_samples=len(timing), detection_objects_per_logged_frame=counts,
                  detection_frames=len(det), detection_classes=classes,
                  overwritten_delta=timing[-1]['overwritten']-timing[0]['overwritten'])
    if verify_videos:
        result['video'] = video_metadata(folder/f'{name}.mp4')
    return result


def main():
    verify_videos = '--no-decode' not in sys.argv
    results = []
    for mode in ('opencv','hybrid'):
        folder = ROOT/mode
        if not (folder/'session.json').is_file() and not verify_videos:
            continue
        assert (folder/'session.json').is_file(), folder
        logs = [jsonl(folder/file) for file in ('aim.jsonl','timing.jsonl','detections.jsonl')]
        results.extend(scene_metrics(folder, scene, attempt, index, logs, verify_videos)
                       for index, scene in enumerate(('static','translation')) for attempt in (1, 2))
    best = [max(group, key=lambda row: row['score']['dps']) for mode in ('opencv','hybrid')
            for scene in ('static','translation')
            if (group := [r for r in results if (r['backend'],r['scene']) == (mode,scene)])]
    print(json.dumps({'attempts': results, 'best': best}, indent=2, ensure_ascii=False), file=sys.stdout)
    if not verify_videos:
        return
    (ROOT/'summary.json').write_text(json.dumps({'attempts': results, 'best': best}, indent=2) + '\n')
    rows = []
    for result in results:
        score = result['score']
        row = {key:result[key] for key in ('backend','scene','attempt','processed_frames',
              'processed_fps','observed_frames','observed_ratio','velocity_valid_frames',
              'control_frames','detection_frames','overwritten_delta','preview_samples',
              'max_interval_without_control_s','result_ages_over_150_count','preview_ages_over_150_count')}
        row.update({key: score[key] for key in ('test_seconds','shots','hits','off_target','damage','accuracy_percent','dps')})
        for metric in ('processed_age_ms','processing_ms','preview_sampled_latest_result_age_ms'):
            row.update({f'{metric}_{suffix}': value for suffix, value in result[metric].items()})
        row.update({f'video_{key}': value for key,value in result['video'].items()})
        rows.append(row)
    with (ROOT/'comparison.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
