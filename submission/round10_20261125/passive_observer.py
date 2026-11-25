"""Run the camera-only probe on an isolated X11 display with input disabled."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha256_stream(stream)


def sha256_stream(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def observer_processes(binary):
    processes = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if (proc / "exe").readlink() != binary:
                continue
            stat = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
            try:
                cwd = str((proc / "cwd").readlink())
            except FileNotFoundError:
                cwd = None
            processes.append({"pid": int(proc.name), "start_ticks": int(stat[19]), "cwd": cwd})
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return sorted(processes, key=lambda row: row["pid"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True)
    binary = (repo / "simulation/simulator/target/release/daedalus").resolve(strict=True)
    config = (repo / "simulation/simulator/config.toml").resolve(strict=True)
    probe = repo / "experiments/camera_lifecycle.py"
    inputs = (binary, config, probe, repo / "configs/fastdds_local.xml")
    before = {str(path): digest(path) for path in inputs}
    with (out / "inputs-before.json").open("x") as manifest:
        json.dump(before, manifest, indent=2)
    preexisting = observer_processes(binary)
    if preexisting:
        raise RuntimeError(f"Observer binary already running: {preexisting}")

    # Xephyr permits a normal WM_DELETE_WINDOW without forwarding keyboard or mouse.
    reader, writer = os.pipe()
    xephyr = None
    try:
        with (out / "xephyr.log").open("x") as log:
            xephyr = subprocess.Popen([
                shutil.which("Xephyr") or "Xephyr", "-displayfd", str(writer),
                "-screen", "1280x900", "-no-host-grab", "-nolisten", "tcp",
                "-noreset", "-extension", "XTEST",
            ], pass_fds=(writer,), stdout=log, stderr=subprocess.STDOUT)
        os.close(writer)
        writer = None
        if not select.select([reader], [], [], 8)[0]:
            raise RuntimeError("Xephyr failed to provide a display")
        display = ":" + os.read(reader, 32).decode().strip()
        if not display[1:].isdecimal():
            raise RuntimeError(f"Invalid Xephyr display: {display!r}")
        env = dict(os.environ, DISPLAY=display, ROS_LOCALHOST_ONLY="1")
        devices = ("Xephyr virtual keyboard", "Xephyr virtual mouse")
        command = [sys.executable, "-B", str(probe), str(out / "runs"), "--repo", str(repo),
                   "--binary", str(binary), "--observer-mode", "--seconds", "4", "--pause", "1",
                   "--repeats", "3", "--domain", "213"]
        print("Running read-only camera probe with input disabled", flush=True)
        with (out / "display-input.txt").open("x") as log:
            for device in devices:
                subprocess.run(["xinput", "disable", device], env=env, check=True, timeout=5)
                report = subprocess.check_output(["xinput", "list-props", device],
                                                 env=env, text=True, timeout=5)
                disabled = any("Device Enabled" in line and line.split()[-1] == "0"
                               for line in report.splitlines())
                if not disabled:
                    raise RuntimeError(f"Input device remains active: {device}")
                log.write(report + "\n")
            extensions = subprocess.check_output(["xdpyinfo", "-queryExtensions"], env=env,
                                                 text=True, timeout=5)
            if "XTEST " in extensions or "\n    XTEST" in extensions:
                raise RuntimeError("Synthetic keyboard input is available")
            log.write(extensions)
        seen = {}
        with (out / "probe.log").open("x") as log:
            with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as run:
                while run.poll() is None:
                    for row in observer_processes(binary):
                        seen.setdefault((row["pid"], row["start_ticks"]), row)
                    time.sleep(0.05)
        after = {str(path): digest(path) for path in inputs}
        remaining = observer_processes(binary)
        result = {"command": command, "display": display, "probe_exit": run.returncode,
                  "inputs_unchanged": before == after, "before": preexisting,
                  "observed": list(seen.values()), "remaining": remaining}
        (out / "processes.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return int(run.returncode != 0 or before != after or len(seen) != 3 or bool(remaining))
    finally:
        if writer is not None:
            os.close(writer)
        os.close(reader)
        if xephyr is not None and xephyr.poll() is None:
            xephyr.terminate()
            xephyr.wait(timeout=5)


if __name__ == "__main__":
    sys.exit(main())
