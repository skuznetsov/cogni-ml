#!/usr/bin/env python3
"""Run a serial Studio A/B panel bracketed by powermetrics samples on macOS."""
import argparse
import json
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def samples(stream):
    """powermetrics emits XML plists separated by a NUL."""
    document = bytearray()
    for line in stream:
        if not document:
            line = line.lstrip(b"\0 \t\r\n")
            if not line.startswith(b"<?xml"):
                continue
        document.extend(line)
        if line.strip() != b"</plist>":
            continue
        received = time.monotonic()
        row = plistlib.loads(document)
        document.clear()
        if "gpu_energy" not in row["gpu"]:
            raise ValueError("Missing powermetrics GPU energy counter")
        yield dict(receive_monotonic_s=received, elapsed_ns=row["elapsed_ns"],
                   gpu=row["gpu"], thermal_pressure=row.get("thermal_pressure"))


def stop(child):
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=45)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def collect(root, bin_dir):
    log = root/"thermal/power.jsonl"
    log.parent.mkdir(parents=True)
    command = ["/usr/bin/sudo", "-n", "/usr/bin/powermetrics", "-i", "1000",
               "-n", "18000", "-s", "gpu_power,thermal", "-f", "plist"]
    run = [sys.executable, "-B", str(HERE/"capture.py"), str(root), "--bin-dir", str(bin_dir)]
    panel = None
    with log.open("x", buffering=1) as out:
        sensor = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        try:
            stream = samples(sensor.stdout)
            for sample in stream:
                print(json.dumps(sample, allow_nan=False), file=out)
                if panel is None:
                    panel = subprocess.Popen(run)
                elif panel.poll() is not None:
                    if panel.returncode:
                        raise subprocess.CalledProcessError(panel.returncode, run)
                    # Retain a sample strictly after observing completion.
                    next_sample = next(stream, None)
                    if next_sample is None:
                        raise RuntimeError("Missing final sample")
                    print(json.dumps(next_sample, allow_nan=False), file=out)
                    return
            raise RuntimeError(f"powermetrics exited before completion ({sensor.wait()})")
        finally:
            stop(panel)
            sensor.stdout.close()
            stop(sensor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin-dir", type=Path, default=HERE.parents[1]/"build")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    collect(root, args.bin_dir.resolve())
    subprocess.run([sys.executable, "-B", str(HERE/"report.py"), str(root)], check=True)


if __name__ == "__main__":
    main()
