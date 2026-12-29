#!/usr/bin/env python3
"""Replay matched diagnostic Six projections. Never rank them as inference builds."""

import argparse
from pathlib import Path
import tempfile

import bench_projections as bench


# A direct-ID shader reads unmodified records but ignores their ID bits. Its
# control decodes identity IDs from rewritten records with the original shader.
PROBES = {
    "real": ("real_ids_real_gaussian", "original"),
    "identity": ("real_ids_real_gaussian", "identity"),
    "tiled": ("real_ids_real_gaussian", "tiled"),
    "aliased": ("aliased", "original"),
    "direct": ("direct_ids_real_gaussian", "original"),
    "cheap": ("real_ids_cheap_gaussian", "original"),
    "cheapid": ("real_ids_cheap_gaussian", "identity"),
    "cheapdirect": ("direct_ids_cheap_gaussian", "original"),
    "floor": ("load_floor", "original"),
}
PAIRS = (("base", "real"), ("identity", "direct"), ("cheapid", "cheapdirect"), ("tiled", "aliased"))


def check_outputs(digests):
    """Require equal outputs within pairs and different outputs between interventions."""
    if set(digests) != {"base", *PROBES}:
        raise ValueError("Incomplete Six probe set")
    for control, probe in PAIRS:
        if digests[control] != digests[probe]:
            raise ValueError(f"Different FP32 outputs for {control} and {probe}")
    if len(set(digests.values())) != len(digests) - len(PAIRS):
        raise ValueError("Indistinguishable Six interventions")


def replay(runner, sources, trial, captures):
    """Run two isolated sweeps. Validate all contrasts before selecting timings."""
    cmd = [bench.ROOT / "scripts/run_safe.sh", runner, "240", "16384"]
    # Use the embedded Six implementation once as a bit oracle. Strict mode
    # requires a distinct replacement source but never runs it in the base arm.
    command = [*cmd, "six", bench.ROOT, sources[PROBES["direct"][0]], trial, captures, "base"]
    _, _, footer = bench.collect(command, "six", "base")
    digests = {"base": footer.split()[-1]}
    results = {}
    for sweep, keys in enumerate((PROBES, reversed(PROBES)), 1):
        for key in keys:
            shader, data = PROBES[key]
            command = [*cmd, "six-probe", bench.ROOT, sources[shader], trial, captures, data]
            rows, samples, footer = bench.collect(command, "six", "candidate", diagnostic=data)
            digest = footer.split()[-1]
            if digests.setdefault(key, digest) != digest:
                raise ValueError(f"Unstable Six output for {key}")
            results[sweep, key] = rows, samples
        check_outputs(digests)

    # Report a complete set or fail. The unchanged "real" probe supplies the
    # timing reference under exactly the same guards as every intervention.
    lines = []
    for (sweep, key), (rows, samples) in results.items():
        best = bench.best_samples(rows, samples, "candidate", "six")
        if not best:
            raise ValueError(f"No eligible 1370 MHz repeat for sweep {sweep} {key}")
        us, mhz, busy, coverage, index = best["candidate"]
        lines.append(f"diagnostic sweep={sweep} {key} {index} us={us:.4f} MHz={mhz:.2f} "
                     f"busy={busy:.1f}% coverage={coverage:.3f} sha256={digests[key]}")
    print("\n".join(lines))


def main():
    from g32_six_probes import generate_variants

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "six_source", "trial", "captures"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sources = generate_variants(args.six_source.read_text())
    with tempfile.TemporaryDirectory(dir=args.runner.resolve().parent) as tmp:
        paths = {name: Path(tmp, name + ".metal") for name in sources}
        for name, source in sources.items():
            paths[name].write_text(source)
        replay(args.runner.resolve(strict=True), paths, args.trial.resolve(strict=True),
               args.captures.resolve(strict=True))


if __name__ == "__main__":
    main()
