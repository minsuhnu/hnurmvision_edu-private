"""Record an isolated run of the existing training simulator and its score panel."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'submission/tools'))
import desktop
from run_lesson04_acceptance import focus, request_close, wait_window

spec = importlib.util.spec_from_file_location('prior_acceptance', ROOT/'submission/week05/run_acceptance.py')
acceptance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acceptance)

SIM = ROOT/'simulation/simulator/target/release/daedalus'
TRAIN = Path((OUT/'build_directory.txt').read_text().strip())/'build/training'
PRIOR = ROOT/'submission/week05/final_20261121'
WEIGHTS = Path('/home/minsu/RM/week3/week3_submission/03_improved_pose/weights/best.pt')
CUDA_PY = Path('/home/minsu/miniforge3/envs/rm-vision/bin/python')
DURATION = 30


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wait_for(path, process, seconds, min_size=1):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'{process.args[0]} exited with {process.returncode} before {path}')
        if path.exists() and path.stat().st_size >= min_size:
            return
        time.sleep(.05)
    raise TimeoutError(f'Timed out waiting for {path}')


def stop_process(process, first=signal.SIGINT, seconds=8):
    if process.poll() is None:
        process.send_signal(first)
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    return process.returncode


def run_mode(mode, base_env, runtime):
    folder = OUT/mode
    folder.mkdir(exist_ok=False)
    for name in ('config.toml', 'simulation.yaml'):
        shutil.copyfile(OUT/'inputs'/name, folder/name)
    env = dict(base_env, RM_DETECTOR=mode, RM_AIM_LOG=str(folder/'aim.jsonl'),
               RM_TIMING_LOG=str(folder/'timing.jsonl'), RM_DETECTION_LOG=str(folder/'detections.jsonl'),
               TRAINING_HIT_LOG=str(folder/'hits.jsonl'))
    processes = []
    actions = []
    sim = None
    simwin = None

    def launch(args, log, cwd=ROOT, child_env=env):
        with (folder/log).open('x') as stream:
            process = subprocess.Popen(args, cwd=cwd, env=child_env, stdout=stream, stderr=subprocess.STDOUT)
        processes.append((str(log), process))
        return process

    def key(name):
        focus(simwin)
        before = time.monotonic()
        desktop.key(name)
        after = time.monotonic()
        actions.append(dict(key=name, monotonic_before=before, monotonic_after=after))
        return (before + after) / 2

    def shot(xid, path):
        try:
            focus(xid)
            acceptance.snapshot(xid, path)
        except Exception as error:
            print(f'Screenshot {path.name}: {error}', flush=True)

    try:
        if mode == 'hybrid':
            env['RM_POSE_SOCKET'] = str(runtime/'pose.sock')
            ready = folder/'cuda_ready.json'
            pose = launch([str(CUDA_PY), str(ROOT/'scripts/pose_gpu_server.py'), '--weights', str(WEIGHTS),
                           '--socket', env['RM_POSE_SOCKET'], '--ready', str(ready)], 'pose_gpu.log')
            wait_for(ready, pose, 60, 50)
            assert json.loads(ready.read_text())['weights_sha256'] == digest(WEIGHTS)
        sim = launch([str(SIM)], 'simulator.log', folder)
        simwin = wait_window('daedalus', 25)
        training = launch([str(TRAIN), str(folder/'simulation.yaml')], 'training.log')
        trainwin = wait_window('RoboMaster training', 25)
        wait_for(folder/'timing.jsonl', training, 30, 300)
        time.sleep(1.5)
        shot(trainwin, folder/'backend_preview.png')
        if mode == 'hybrid':
            focus(simwin)
            desktop.move(simwin, 100, 160, 1600, 900)
            time.sleep(.8)
            details = subprocess.check_output(['xwininfo', '-id', str(simwin)], text=True)
            (folder/'x11_geometry.txt').write_text(details)
        for index, scene in enumerate(('static', 'translation')):
            if index:
                key('F6')
                time.sleep(1.5)
            for attempt in (1, 2):
                stem = f'{scene}_{attempt}'
                key('F8')
                time.sleep(.3)
                mp4 = folder/f'{stem}.mp4'
                stop_file = runtime/f'{mode}_{stem}.stop'
                recorder = launch(['/usr/bin/python3', str(OUT/'record_x11.py' if mode == 'hybrid' else
                                       ROOT/'submission/tools/record_lesson04_window.py'),
                                   str(simwin), str(mp4), str(stop_file)], f'{stem}_record.log')
                wait_for(mp4, recorder, 8, 1)
                time.sleep(.6)
                start = key('F7')
                print(f'{mode} {stem} began', flush=True)
                failures = {}
                deadline = start + DURATION
                while time.monotonic() < deadline:
                    for role, process in (('simulator', sim), ('training', training), ('recorder', recorder)):
                        if role not in failures and process.poll() is not None:
                            failures[role] = {'returncode': process.returncode, 'at': time.monotonic()}
                    time.sleep(max(0, min(.15, deadline-time.monotonic())))
                if sim.poll() is not None:
                    write_json(folder/f'{stem}_timing.json', dict(start=start, stop=deadline, failures=failures))
                    raise RuntimeError('Simulator exited before pause or export')
                end = key('F7')
                time.sleep(.45)
                export = folder/'training_scores.json'
                assert not export.exists()
                key('F9')
                wait_for(export, sim, 6)
                score_output = folder/f'{stem}_scores.json'
                export.rename(score_output)
                time.sleep(.4)
                stop_file.touch()
                recorder.wait(timeout=12)
                if recorder.returncode != 0:
                    raise RuntimeError(f'Recording failed for {mode} {stem}')
                score = json.loads(score_output.read_text())['targets']
                assert all(row['test_seconds'] == 0 for slot, row in enumerate(score) if slot != index)
                row = score[index]
                assert abs(row['test_seconds'] - (end - start)) < 1.0, row
                assert abs(row['dps'] - row['damage']/row['test_seconds']) < 1e-8, row
                write_json(folder/f'{stem}_timing.json', dict(scene=scene, attempt=attempt, score_slot=index,
                     start=start, stop=end, failures=failures, recording_returncode=recorder.returncode))
                shot(simwin, folder/f'{stem}_panel.png')
                if training.poll() is None:
                    shot(trainwin, folder/f'{stem}_detection.png')
                print(f'{mode} {stem} completed {row}', flush=True)
                if training.poll() is not None and attempt == 1:
                    training = launch([str(TRAIN), str(folder/'simulation.yaml')], 'training_restart.log')
                    trainwin = wait_window('RoboMaster training', 25)
    finally:
        if sim is not None and sim.poll() is None and simwin:
            try:
                request_close(simwin)
                sim.wait(timeout=6)
            except (RuntimeError, subprocess.TimeoutExpired):
                pass
        codes = {label: stop_process(process) for label, process in reversed(processes)}
        write_json(folder/'session.json', dict(actions=actions, process_returns=codes))


def main():
    resume_hybrid = sys.argv[1:] == ['--recover-hybrid']
    if not resume_hybrid:
        (OUT/'inputs').mkdir()
        for name in ('config.toml', 'simulation.yaml'):
            shutil.copyfile(PRIOR/name, OUT/'inputs'/name)
        shutil.copyfile(ROOT/'configs/lesson05_tracking.yaml', OUT/'inputs'/'tracking.yaml')
        shutil.copyfile(ROOT/'configs/lesson04_lamp_meshes.json', OUT/'inputs'/'lesson04_lamp_meshes.json')
        xml = (ROOT/'configs/fastdds_local.xml').read_text()
        assert xml.count('<type>UDPv4</type>') == 1
        (OUT/'inputs'/'dds_local.xml').write_text(xml.replace('<type>UDPv4</type>', '<type>UDPv4</type>'
             '<interfaceWhiteList><address>127.0.0.1</address></interfaceWhiteList>'))
    env = {key: value for key, value in os.environ.items() if not
           (key.startswith(('RM_', 'DAEDALUS_', 'TRAINING_')) or key in ('WAYLAND_DISPLAY', 'WAYLAND_SOCKET'))}
    env.update(ROS_DOMAIN_ID='137', ROS_LOCALHOST_ONLY='1',
               FASTRTPS_DEFAULT_PROFILES_FILE=str(OUT/'inputs'/'dds_local.xml'),
               BEVY_ASSET_ROOT=str(ROOT/'simulation/simulator'),
               LD_LIBRARY_PATH=str(ROOT/'simulation/simulator/bin/lib') + ':' + env.get('LD_LIBRARY_PATH',''),
               RUST_LOG='warn', MALLOC_ARENA_MAX='2', PYTHONDONTWRITEBYTECODE='1',
               RM_TRACKING_CONFIG=str(OUT/'inputs'/'tracking.yaml'))
    tracked_dirs = [ROOT/name for name in ('src', 'lessons', 'io', 'include')]
    inputs = [SIM, TRAIN, WEIGHTS, ROOT/'CMakeLists.txt', ROOT/'scripts/pose_gpu_server.py',
              OUT/'replay_protocol.py', *sorted((OUT/'inputs').iterdir())]
    inputs += [file for directory in tracked_dirs for file in sorted(directory.rglob('*')) if file.is_file()]
    manifest_name = 'hybrid_recapture_manifest.json' if resume_hybrid else 'manifest.json'
    if resume_hybrid:
        inputs.append(OUT/'record_x11.py')
    write_json(OUT/manifest_name, {
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status_before_run': subprocess.check_output(['git','--no-optional-locks','status','--short'],
                                                         cwd=ROOT, text=True).splitlines(),
        'sha256': {str(path): digest(path) for path in inputs},
        'duration_requested_s': DURATION, 'attempts_per_scene': 2,
        'ros_domain_id': env['ROS_DOMAIN_ID'], 'ros_localhost_only': True,
        'scenarios': ['static at the saved teaching distance', 'translation at the saved teaching distance'],
        'notes': 'Simulator and program binaries are separate. Only the documented scoring keys were used.'
    })
    with tempfile.TemporaryDirectory(prefix='rmdual24-') as temp:
        runtime = Path(temp)
        env['YOLO_CONFIG_DIR'] = str(runtime/'ultralytics')
        for mode in (('hybrid',) if resume_hybrid else (sys.argv[1:] or ('opencv', 'hybrid'))):
            run_mode(mode, env, runtime)


if __name__ == '__main__':
    main()
