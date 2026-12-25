"""Observe macOS GPU active frequency with bounded, noninteractive powermetrics.

Delivery timestamps use CLOCK_MONOTONIC_RAW milliseconds. Each sample's end
is approximated by the arrival of its closing plist tag. Call summarize with
boundaries from the same clock. Results are active-time-weighted MHz.
"""

from contextlib import contextmanager
import math
import plistlib
import signal
import subprocess
import threading
import time
from xml.parsers.expat import ExpatError


COMMAND = (
    "/usr/bin/sudo", "-n", "/usr/bin/powermetrics", "-i", "100", "-n", "3100",
    "-s", "gpu_power", "-b", "0", "-f", "plist",
)
MARGIN_MS = 25.0
MIN_INTERVAL_MS = 50.0
MAX_INTERVAL_MS = 250.0
MIN_COVERAGE = 0.70
MIN_INTERVALS = 3
MAX_EDGE_GAP_MS = 175.0


def now_ms():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) / 1_000_000


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("invalid numeric GPU sample field")
    return value


def _metrics(sample):
    """Validate a record and return (duration ms, active ratio, active MHz)."""
    received = _number(sample["received_ms"])
    elapsed = _number(sample["elapsed_ns"])
    if received <= 0 or elapsed <= 0:
        raise ValueError("invalid sample timestamp or duration")
    idle = _number(sample["idle_ratio"])
    reported = _number(sample["freq_hz"])
    if not 0 <= idle <= 1 or not 0 <= reported < 10_000:
        raise ValueError("invalid GPU idle ratio or frequency")
    states = sample["dvfm_states"]
    if not isinstance(states, list) or not states:
        raise ValueError("missing GPU frequency states")
    used = 0
    weighted = 0.0
    for state in states:
        freq = _number(state["freq"])
        ns = _number(state["used_ns"])
        if not 0 < freq < 10_000 or ns < 0:
            raise ValueError("invalid GPU frequency state")
        used += ns
        weighted += freq * ns
    active = 1.0 - idle
    if abs(used - elapsed * active) > max(1_000_000, elapsed * 0.02):
        raise ValueError("GPU state residency disagrees with idle ratio")
    if used == 0:
        if active > 0.00001 or reported != 0:
            raise ValueError("GPU frequency has no active residency")
        return elapsed / 1_000_000, active, 0.0
    frequency = weighted / used
    # The plist key is named freq_hz but this host reports MHz. Cross-check
    # against the independently weighted DVFM frequencies to catch unit drift.
    if abs(reported - frequency) > max(2.0, frequency * 0.01):
        raise ValueError("GPU frequency disagrees with frequency states")
    if active <= 0:
        raise ValueError("GPU state residency without active time")
    return elapsed / 1_000_000, active, frequency


def _record(plist, received_ms):
    if not isinstance(plist, dict) or plist.get("is_delta") is not True:
        raise ValueError("GPU sample is not an interval delta")
    gpu = plist["gpu"]
    record = {
        "received_ms": received_ms,
        "elapsed_ns": plist["elapsed_ns"],
        "freq_hz": gpu["freq_hz"],
        "idle_ratio": gpu["idle_ratio"],
        "dvfm_states": [{"freq": s["freq"], "used_ns": s["used_ns"]} for s in gpu["dvfm_states"]],
    }
    _metrics(record)
    return record


def _read_samples(stream, samples, errors, ready, stopping, clock=now_ms):
    buffer = b""
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            received = clock()
            buffer += chunk
            # The NUL separator can arrive with the *next* sample. Parse on
            # the closing tag so that the timestamp belongs to this sample.
            while b"</plist>" in buffer:
                end = buffer.index(b"</plist>") + len(b"</plist>")
                block, buffer = buffer[:end].strip(b"\0 \t\r\n"), buffer[end:]
                try:
                    samples.append(_record(plistlib.loads(block), received))
                    ready.set()
                except (ValueError, KeyError, TypeError, OverflowError, ExpatError, plistlib.InvalidFileException):
                    # Localize malformed intervals so a later or earlier
                    # benchmark phase can still use its valid samples.
                    samples.append({"received_ms": received, "invalid": True})
            if len(buffer) > 1_048_576:
                samples.append({"received_ms": received, "invalid": True})
                buffer = b""
        if not stopping.is_set():
            samples.append({"received_ms": clock(), "invalid": True})
    except (OSError, ValueError) as error:
        errors.append(f"powermetrics reader failed: {error}")
        samples.append({"received_ms": clock(), "invalid": True})
    finally:
        ready.set()


def _stop(process):
    if process.poll() is not None:
        return
    # sudo forwards these signals to its command. Allow the sampler to exit
    # before escalating, so no privileged cleanup command is needed.
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)


@contextmanager
def observe():
    """Collect validated samples until the context exits. Starts no GPU work."""
    process = subprocess.Popen(COMMAND, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               bufsize=0, start_new_session=True)
    samples, errors = [], []
    ready, stopping = threading.Event(), threading.Event()
    reader = threading.Thread(target=_read_samples,
                              args=(process.stdout, samples, errors, ready, stopping), daemon=True)
    failed = False
    try:
        reader.start()
        if not ready.wait(timeout=8) or not any(not s.get("invalid") for s in samples) or errors or process.poll() is not None:
            raise RuntimeError("powermetrics did not start with a valid GPU sample")
        yield samples
    except BaseException:
        failed = True
        raise
    finally:
        stopping.set()
        try:
            _stop(process)
        finally:
            if reader.ident is not None:
                reader.join(timeout=3)
            process.stdout.close()
        if not failed and reader.is_alive():
            raise RuntimeError("powermetrics reader failed to stop")


def summarize(samples, start_ms, end_ms, *, include_utilization=False):
    """Return (active MHz, interval count, coverage) or None if insufficient.

    Use only complete interior windows. Delivery gaps or clock anomalies make
    the result unavailable. Coverage is the union of selected sample windows
    divided by the benchmark duration. Optionally append the device's
    busy percentage over the same complete sample intervals.
    """
    try:
        start, end = _number(start_ms), _number(end_ms)
        if start <= 0 or end <= start:
            return None
        previous = None
        selected = []
        for sample in samples:
            received = _number(sample["received_ms"])
            if received < start + MARGIN_MS or received > end - MARGIN_MS:
                continue
            if sample.get("invalid"):
                return None
            duration, active, frequency = _metrics(sample)
            if not MIN_INTERVAL_MS <= duration <= MAX_INTERVAL_MS:
                return None
            left = received - duration
            if left < start + MARGIN_MS:
                continue
            if previous is not None:
                gap = received - previous
                if gap <= 0 or abs(gap - duration) > MARGIN_MS:
                    return None
            previous = received
            selected.append((left, received, duration * active, frequency))
        if len(selected) < MIN_INTERVALS:
            return None
        if selected[0][0] - start > MAX_EDGE_GAP_MS or end - selected[-1][1] > MAX_EDGE_GAP_MS:
            return None
        covered = 0.0
        last = start
        for left, right, _, _ in selected:
            covered += max(0.0, right - max(left, last))
            last = max(last, right)
        coverage = covered / (end - start)
        active_ms = sum(row[2] for row in selected)
        if coverage < MIN_COVERAGE or active_ms < max(100.0, (end - start) * 0.10):
            return None
        mean = sum(row[2] * row[3] for row in selected) / active_ms
        result = mean, len(selected), min(1.0, coverage)
        if include_utilization:
            elapsed_ms = sum(right - left for left, right, _, _ in selected)
            return (*result, 100 * active_ms / elapsed_ms)
        return result
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None
