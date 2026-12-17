#!/usr/bin/env python3
"""Acquire serial warmed Studio A/B samples. Run with power.py for energy capture."""
import argparse
from array import array
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
import zlib

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODELS = ("QWEN_IMAGE21_MODEL_DIR", "QWEN_IMAGE21_GGUF",
          "IDEOGRAM46_BF16_MODEL_DIR", "IDEOGRAM46_PACKED_MODEL_DIR")
BLOCKS = (
    ("q-A01", "qwen-image21", "A", (0, 1)),
    ("q-B01", "qwen-image21", "B", (0, 1)),
    ("q-B23", "qwen-image21", "B", (2, 3)),
    ("q-A23", "qwen-image21", "A", (2, 3)),
    ("i-B01", "ideogram46", "B", (0, 1)),
    ("i-A01", "ideogram46", "A", (0, 1)),
    ("i-A23", "ideogram46", "A", (2, 3)),
    ("i-B23", "ideogram46", "B", (2, 3)),
)
HTTP = build_opener(ProxyHandler({}))
GENERATOR = "qwen_image21_generate_latents"
BINARIES = ("qwen_image21_studio_bench", GENERATOR, "qwen_image21_decode_latent",
            "qwen_image21_prepare_native_conditioning", "qwen_image21_prepare_native_edit",
            "ideogram46-prepare-native-input", "ideogram46-generate-latents",
            "ideogram46_decode_latent")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def instrument(output, source):
    """Preserve worker stderr, normally discarded on a successful request."""
    dest = output / "bin"
    dest.mkdir()
    for name in BINARIES:
        require((source / name).is_file() and os.access(source / name, os.X_OK),
                f"missing executable: {source / name}")
        (dest / (name + "-real" if name == GENERATOR else name)).symlink_to(source / name)
    launcher = dest / GENERATOR
    launcher.write_text('#!/bin/sh\nexec "$0-real" "$@" 2>>"${COGNI_STUDIO_BENCH_EVIDENCE:?}/qwen-worker-metal.log"\n')
    launcher.chmod(0o700)
    return dest


def environment(directory, bin_dir, model, arm, paths):
    flags = read(HERE / "baseline-env.json")
    flags.update(paths)
    flags.update(QWEN_IMAGE21_BIN_DIR=str(bin_dir), IDEOGRAM46_BIN_DIR=str(bin_dir),
                 COGNI_STUDIO_BENCH_EVIDENCE=str(directory))
    staging = str(directory / "staging-steps")
    flags["QWEN_IMAGE21_STEP_LATENT_DIR"] = staging
    if model == "qwen-image21":
        flags["QWEN_IMAGE21_ATTENTION_DIRECT"] = str(int(arm == "B"))
    else:
        flags.update(COGNI_IMAGE_GPU_RESIDENT_LATENTS="0",
                     IDEOGRAM46_ATTENTION_LONG_DIRECT=str(int(arm == "B")),
                     IDEOGRAM46_STEP_LATENT_DIR=staging, IDEOGRAM46_STEP_TIMING="1",
                     COGNI_IMAGE_VAE_CONV_CONTIGUOUS="1", COGNI_IMAGE_VAE_IMPLICIT_MMA="1",
                     COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE="0")
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL") if k in os.environ}
    env.update(flags)
    return env, flags


def get(base, path, payload=None, timeout=6):
    headers = {} if payload is None else {"Origin": base, "Content-Type": "application/json"}
    data = None if payload is None else json.dumps(payload).encode()
    with HTTP.open(Request(base + path, data, headers), timeout=timeout) as response:
        return response.status, response.read(), response.headers


def descendants(pid):
    lines = subprocess.check_output(["/bin/ps", "-axo", "pid=,ppid="], text=True).splitlines()
    parents = dict(tuple(map(int, line.split())) for line in lines if line.strip())
    found = {pid}
    while True:
        expanded = found | {p for p, parent in parents.items() if parent in found}
        if expanded == found:
            return found
        found = expanded


@contextmanager
def studio(directory, bin_dir, model, arm, paths):
    env, flags = environment(directory, bin_dir, model, arm, paths)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    argv = [str(REPO / "scripts/run_safe.sh"), str(bin_dir / "qwen_image21_studio_bench"),
            "7200", "45000", paths["QWEN_IMAGE21_MODEL_DIR"], paths["QWEN_IMAGE21_GGUF"],
            str(directory / "library"), str(port)]
    save(directory / "launch.json", dict(argv=argv, flags=flags))
    logfile = directory / "studio.log"
    with logfile.open("wb") as log:
        guard = subprocess.Popen(argv, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
        pid = None
        try:
            deadline = time.monotonic() + 290
            while time.monotonic() < deadline:
                require(guard.poll() is None, f"guard exited: {logfile}")
                match = re.search(r"^bench_studio_pid=(\d+)$", logfile.read_text(), re.M)
                if match:
                    pid = int(match[1])
                    try:
                        code, body, _ = get(base, "/api/status", timeout=1)
                    except (URLError, TimeoutError):
                        pass
                    else:
                        status = json.loads(body)
                        require(code == 200 and pid in descendants(guard.pid), "unowned Studio")
                        require(all(any(m["id"] == name and m["can_generate"] for m in status["models"])
                                    for name in ("qwen-image21", "ideogram46")), "models unavailable")
                        save(directory / "status.json", status)
                        yield base, pid, guard
                        break
                time.sleep(.25)
            else:
                raise TimeoutError(f"Studio startup: {logfile}")
        finally:
            if guard.poll() is None:
                if pid and pid in descendants(guard.pid):
                    os.kill(pid, signal.SIGTERM)
                else:
                    guard.terminate()
                try:
                    guard.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    guard.terminate()
                    try:
                        guard.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        guard.kill()
                        guard.wait()
            save(directory / "guard-exit.json", dict(returncode=guard.returncode))
    require(guard.returncode == 0, f"guard shutdown failed: {logfile}")


def png_size(png):
    require(png[:8] == b"\x89PNG\r\n\x1a\n" and png[12:16] == b"IHDR", "invalid PNG")
    size = struct.unpack(">II", png[16:24])
    offset, idat = 8, False
    while offset + 12 <= len(png):
        length = int.from_bytes(png[offset:offset + 4], "big")
        end = offset + 12 + length
        require(end <= len(png), "truncated PNG")
        kind = png[offset + 4:offset + 8]
        require(zlib.crc32(png[offset + 4:end - 4]) == int.from_bytes(png[end - 4:end], "big"),
                "PNG CRC mismatch")
        idat |= kind == b"IDAT"
        offset = end
        if kind == b"IEND":
            require(idat and offset == len(png), "invalid PNG end")
            return size
    raise RuntimeError("missing PNG end")


def generate(base, pid, guard, directory, model, arm, case, warm):
    label = "warmup" if warm else case["id"]
    staging = directory / "staging-steps"
    require(not staging.exists(), "stale step directory")
    request = dict(model=model, width=1024, height=1024, steps=12,
                   seed=case["seed"], prompt=case["prompt"])
    started = time.monotonic()
    code, body, _ = get(base, "/api/generations", request, timeout=15)
    require(code == 202, f"enqueue failed: {label}")
    state = json.loads(body)
    doc, job = state["id"], state["job"]["id"]
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", job), "invalid job ID")
    while state["job"]["status"] == "running":
        require(time.monotonic() - started < 2400 and guard.poll() is None, f"job timeout: {label}")
        time.sleep(.1)
        try:
            _, body, _ = get(base, f"/api/documents/{doc}")
        except (URLError, TimeoutError):
            continue
        state = json.loads(body)
    ended = time.monotonic()
    path = directory / job
    path.mkdir(exist_ok=True)
    save(path / "request.json", request)
    save(path / "terminal.json", state)
    require(state["job"]["status"] == "succeeded" and state["job"]["steps"] == 12
            and (state["width"], state["height"]) == (1024, 1024)
            and state["revision_models"][state["revision"]] == model, f"job failed: {label}")
    _, png, headers = get(base, state["image_url"], timeout=20)
    (path / "studio.png").write_bytes(png)
    require(headers.get_content_type() == "image/png" and png_size(png) == (1024, 1024)
            and png == (path / "native.png").read_bytes(), f"PNG mismatch: {label}")
    native = (path / "native.log").read_text()
    require("fallback=true" not in native and "worker_failure=" not in native, f"fallback: {label}")
    cond = re.findall(r"^conditioning_worker_pid=(\d+) conditioning_request_ms=([\d.]+)$", native, re.M)
    require(len(cond) == 1, f"conditioning PID missing: {label}")
    timing = {"conditioning_s": float(cond[0][1]) / 1000}
    for line in native.splitlines():
        if line.startswith("timing "):
            timing.update({k + "_s": float(v) / 1000
                           for k, v in re.findall(r"([a-z_]+)_ms=([\d.]+)", line)})
    gen_pid, cache = None, None
    if model == "qwen-image21":
        gen = re.findall(r"^generation_worker_pid=(\d+) generation_request_ms=([\d.]+) "
                         r"generation_vae_cache_hit=(true|false) generation_metal_bytes=(\d+) "
                         r"generation_buffer_peak_bytes=(\d+)$", native, re.M)
        require(len(gen) == 1 and "resident_path=1" in native and "studio_stage=decoding" in native,
                f"resident route absent: {label}")
        gen_pid, cache = int(gen[0][0]), gen[0][2] == "true"
        timing["generation_request_s"] = float(gen[0][1]) / 1000
        trace = list(map(int, re.findall(r"^denoising_step index=(\d+) ", native, re.M)))
        require(trace == list(range(12)), f"Qwen step trace: {label}")
        meta = read(path / "latents.json")
        require(meta["prompt"] == case["prompt"] and meta["seed"] == case["seed"]
                and meta["denoising_steps"] == 12 and meta["image_width"] == 1024
                and meta["image_height"] == 1024 and (path / "latents.bin").stat().st_size == 1048576
                and meta["conditioning_payload_sha256"] ==
                hashlib.sha256((path / "conditioning.bin").read_bytes()).hexdigest(),
                f"Qwen latent manifest: {label}")
        values = array("f", (path / "latents.bin").read_bytes())
        require(all(math.isfinite(x) for x in values) and any(values), f"invalid Qwen latent: {label}")
        require(("vae_reclaim_scratch=1" in native) == (not warm), f"Qwen reclaim: {label}")
    else:
        trace = list(map(int, re.findall(r"^step=(\d+) seconds=", native, re.M)))
        require(trace == list(range(1, 13)) and (path / "latents.bin").stat().st_size == 2097152
                and "ideogram_vae_reclaim=1" in native, f"Ideogram trace: {label}")
        for key, value in re.findall(r"^([a-z_]+)_seconds=([\d.]+)$", native, re.M):
            timing[key + "_s"] = float(value)
    require(staging.is_dir(), f"missing step captures: {label}")
    staging.rename(path / "steps")
    captures = sorted((path / "steps").glob("*.bin"))
    require([p.name for p in captures] == [f"step-{i:03d}.bin" for i in range(12)],
            f"incomplete step captures: {label}")
    if model == "ideogram46":
        require(all(p.stat().st_size == 2097152 for p in captures)
                and captures[-1].read_bytes() == (path / "latents.bin").read_bytes(),
                f"Ideogram step bytes: {label}")
    else:
        require(all(p.stat().st_size == 1048576 for p in captures)
                and captures[-1].read_bytes() == (path / "latents.bin").read_bytes(),
                f"Qwen step bytes: {label}")
    row = dict(case=label, prompt_id=case["id"], model=model, arm=arm, warmup=warm,
               studio_pid=pid, conditioning_pid=int(cond[0][0]), generation_pid=gen_pid,
               vae_cache_hit=cache, job_id=job, document_id=doc, start_monotonic_s=started,
               end_monotonic_s=ended, wall_s=ended-started, timing=timing)
    save(path / "result.json", row)
    print(f"{model} {arm} {label}: {row['wall_s']:.3f}s", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bin-dir", type=Path, default=REPO / "build")
    args = parser.parse_args()
    paths = {}
    for key in MODELS:
        require(bool(os.environ.get(key)), f"set {key}")
        path = Path(os.environ[key]).expanduser().resolve()
        require(path.is_file() if key == "QWEN_IMAGE21_GGUF" else path.is_dir(), f"invalid {key}")
        paths[key] = str(path)
    cases = read(HERE / "cases.json")["cases"]
    require([c["id"] for c in cases] == ["type", "layout", "materials", "scene"], "invalid cases")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    require(not (output / "runs").exists(), "runs already exists")
    bin_dir = instrument(output, args.bin_dir.resolve())
    (output / "runs").mkdir()
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    for block, model, arm, indices in BLOCKS:
        directory = output / "runs" / block
        directory.mkdir()
        with studio(directory, bin_dir, model, arm, paths) as (base, pid, guard):
            warm_case = cases[3 if indices == (0, 1) else 0]
            warm = generate(base, pid, guard, directory, model, arm, warm_case, True)
            results = []
            for index in indices:
                row = generate(base, pid, guard, directory, model, arm, cases[index], False)
                require(row["conditioning_pid"] == warm["conditioning_pid"], "conditioning worker restarted")
                if model == "qwen-image21":
                    require(row["generation_pid"] == warm["generation_pid"] and row["vae_cache_hit"],
                            "Qwen worker restarted or VAE cache missed")
                results.append(row)
        save(directory / "summary.json", dict(model=model, arm=arm, warmup=warm, results=results))


if __name__ == "__main__":
    main()
