"""Integrate device-wide powermetrics GPU samples over a monotonic window."""

import math


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"Invalid {name}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Invalid {name}")
    return result


def integrate_gpu(samples: list[dict], start: float, end: float) -> dict:
    """Clip samples to the window. Earlier samples own overlapping time.

    Energy is in millijoules per sample. Sensor averages use only intervals
    with that sensor available; DVFM frequency is weighted by active residency.
    """
    start = _number(start, "start")
    end = _number(end, "end")
    if end <= start or not math.isfinite(end - start):
        raise ValueError("Invalid window")

    covered = joules = frequency_sum = residency = 0.0
    temp_sum = temp_time = busy_sum = busy_time = heavy_sum = pressure_time = 0.0
    previous_right = None
    intervals = []
    for row in samples:
        right = _number(row.get("receive_monotonic_s"), "sample clock")
        duration_ns = _number(row.get("elapsed_ns"), "sample duration")
        if duration_ns <= 0 or (previous_right is not None and right < previous_right):
            raise ValueError("Invalid or reversed sample interval")
        duration = duration_ns / 1e9
        left = right - duration
        gpu = row.get("gpu") or {}
        energy = _number(gpu.get("gpu_energy"), "GPU energy")
        if energy < 0:
            raise ValueError("Negative GPU energy")
        previous_right = right
        left, clipped_right = max(left, start), min(right, end)
        if clipped_right <= left:
            continue
        # Samples are ordered by right edge. Merge their covered intervals
        # while charging only time not already owned by an earlier sample.
        overlap = clipped_right - left
        merged_left = left
        while intervals and intervals[-1][1] >= merged_left:
            old_left, old_right = intervals.pop()
            overlap -= max(0.0, old_right - max(left, old_left))
            merged_left = min(merged_left, old_left)
        intervals.append((merged_left, clipped_right))
        if overlap <= 0:
            continue

        covered += overlap
        joules += energy / 1000 * (overlap / duration)
        idle = gpu.get("idle_ns")
        if idle is not None:
            idle_fraction = _number(idle, "GPU idle time") / duration_ns
            # powermetrics may report idle slightly above elapsed time.
            if not 0 <= idle_fraction <= 1.002:
                raise ValueError("Invalid GPU idle fraction")
            busy_sum += overlap * (1 - min(1.0, idle_fraction))
            busy_time += overlap

        states = gpu.get("dvfm_states")
        if states is not None:
            for state in states:
                used = _number(state.get("used_ns"), "DVFM residency")
                freq = _number(state.get("freq"), "DVFM frequency")
                if used < 0 or freq < 0:
                    raise ValueError("Invalid DVFM state")
                weight = used * (overlap / duration)
                residency += weight
                frequency_sum += freq * weight

        temp = row.get("pmu_tdie_c")
        if temp is not None:
            temp_sum += overlap * _number(temp, "PMU temperature")
            temp_time += overlap
        pressure = row.get("thermal_pressure")
        if pressure is not None:
            heavy_sum += overlap * (pressure == "Heavy")
            pressure_time += overlap

    coverage = covered / (end - start)
    if coverage < 0.98 or not covered:
        raise ValueError(f"Insufficient GPU telemetry coverage: {coverage:.3f}")
    return {
        "gpu_joules": joules,
        "gpu_mean_w": joules / covered,
        "coverage": coverage,
        "active_mhz": frequency_sum / residency if residency else None,
        "pmu_c": temp_sum / temp_time if temp_time else None,
        "busy_fraction": busy_sum / busy_time if busy_time else None,
        "heavy_fraction": heavy_sum / pressure_time if pressure_time else None,
    }
