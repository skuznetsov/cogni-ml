"""Diagnose paired center motion with the frozen output heads and causal swaps."""

import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scene_pivot_trace import (
    ARMS,
    LAYERS,
    SIGNS,
    PAIRS,
    SIGMA,
    SUPPORTS,
    activations,
    center_rows,
    digest,
    fields,
    load_field,
    name,
    read,
    save,
)
from scene_pivot_intervention import contrast, counts, unit

BRANCHES = ("attn", "ffn")
SPLIT = 4


def to_center(projected, mask):
    """Discard subcells outside the original mask after unpacking Ideogram tokens."""
    rows = center_rows(mask)
    stride = len(mask) // 32
    y, x = np.nonzero(mask)
    ids = np.searchsorted(rows, y // stride * 32 + x // stride)
    sub = (y % stride) * stride + x % stride
    return projected.reshape(len(projected), len(rows), stride**2, -1)[
        :, ids, sub
    ].astype(float)


def response(work, kind, arm, i, view, prefix=""):
    plus, minus = (
        load_field(work / (prefix + name(arm, i, view, sign) + ".clean"), kind)
        for sign in SIGNS
    )
    return minus.astype(float) - plus


def profile(response_stack, templates, mask, reference_norm=None):
    a, b = (unit(templates[side][mask]) for side in SUPPORTS)
    magnitudes = np.linalg.norm(response_stack.reshape(len(response_stack), -1), axis=1)
    scale = np.maximum(
        magnitudes, 0.1 * (magnitudes[-1] if reference_norm is None else reference_norm)
    )
    if magnitudes[-1] == 0 or not np.isfinite(scale).all():
        raise ValueError("Degenerate final direction")
    return (response_stack * (a - b)).sum((1, 2)) / scale, magnitudes / magnitudes[-1]


def select(gaps):
    """Select by absolute mean branch increment on the first four real pairs."""
    if (
        gaps.ndim != 3
        or gaps.shape[:2] != (8, 2)
        or gaps.shape[2] % 2 != 1
        or not np.isfinite(gaps).all()
    ):
        raise ValueError("Expected finite pair, view, residual slot array")
    increments = np.diff(gaps[:SPLIT, 0] - gaps[:SPLIT, 1], axis=1).mean(axis=0)
    return {
        branch: int(np.argmax(np.abs(increments[j::2])))
        for j, branch in enumerate(BRANCHES)
    }


def project(work, kind, runner, *, expected_ids=None, ideogram_time=None):
    """Only pass residual states through the output head. Never mix token rows."""
    runs = [j for j in read(work / "jobs.json") if "trace" in j]
    stamps = read(work / "hashes.json")
    base_ids = [
        name(arm, i, v, s)
        for arm in ARMS
        for i in PAIRS
        for v in SUPPORTS
        for s in SIGNS
    ]
    actual = [j["id"] for j in runs]
    if expected_ids is not None:
        if actual != expected_ids or len(set(actual)) != len(actual) or not actual:
            raise ValueError("Unexpected projection subset")
    elif work.name == "patch":
        if sorted(actual) != sorted(
            b + "-" + stem for stem in base_ids for b in BRANCHES
        ):
            raise ValueError("Missing swap profiles")
    elif actual != base_ids:
        raise ValueError("Incomplete or disordered profiles")
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        source, dest = Path(tmp) / "rows.f32", Path(tmp) / "velocity.f32"
        with source.open("wb") as out:
            for j in runs:
                if any(digest(Path(j[k])) != v for k, v in stamps[j["id"]].items()):
                    raise ValueError("Modified trace or sample")
                a = activations(Path(j["trace"]), kind, j["rows"])
                a[::2].tofile(out)
        command = [runner, source, dest]
        if ideogram_time is not None:
            if kind != "ideo" or not 0 < ideogram_time < 1:
                raise ValueError("Unexpected Ideogram model time")
            command.append(str(float(ideogram_time)))
        subprocess.run(command, check=True)
        out = np.fromfile(dest, dtype="<f4").reshape(-1, 64 if kind == "qwen" else 128)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite lens")
        pos = 0
        for j in runs:
            size = (1 + 2 * LAYERS[kind]) * len(j["rows"])
            out[pos : pos + size].tofile(work / (j["id"] + ".velocity"))
            pos += size
        if pos != len(out):
            raise ValueError("Incomplete velocity stream")


def measure(base, previous, root, kind, *, fixed_sites=None):
    work = root / kind / "trace"
    prev = previous / kind
    hashes = read(prev / "fields.json")
    data = {}
    for arm in ARMS:
        results = []
        for i in PAIRS:
            _, _, _, templates, _, mask, rot = fields(base, prev, kind, i, hashes)
            rows = center_rows(mask)
            velocity = []
            raw = []
            final = []
            for view in SUPPORTS:
                delta = projected_response(work, kind, arm, i, view, mask)
                actual = response(work, kind, arm, i, view)
                e = np.linalg.norm(delta[-1] - actual[mask]) / np.linalg.norm(
                    actual[mask]
                )
                gaps, scale = profile(delta, templates, mask)
                velocity.append(
                    dict(
                        gaps=gaps.tolist(), relative_norm=scale.tolist(), error=float(e)
                    )
                )
                final.append(actual)
                a, b = (
                    activations(work / (name(arm, i, view, s) + ".trace"), kind, rows)
                    for s in SIGNS
                )
                if not np.array_equal(a[0], b[0]):
                    raise ValueError("Initial center states differ")
                raw.append(a[1::2].astype(float) - b[1::2])
            interaction = np.linalg.norm(
                (raw[0] - raw[1]).reshape(2 * LAYERS[kind], -1), axis=1
            )
            norm = sum(
                np.linalg.norm(d.reshape(2 * LAYERS[kind], -1), axis=1) for d in raw
            )
            rel = np.divide(interaction, norm, out=np.zeros_like(norm), where=norm > 0)
            results.append(
                dict(
                    pair=i,
                    views=velocity,
                    final=contrast(final, templates, mask),
                    positive=contrast(rot, templates, mask),
                    interaction=rel.tolist(),
                )
            )
        data[arm] = results
    errors = [v["error"] for cases in data.values() for r in cases for v in r["views"]]
    print("max relative error", max(errors), flush=True)
    if max(errors) > 0.001:
        raise ValueError("Check final output head before selecting layers")
    real = np.array([[v["gaps"] for v in r["views"]] for r in data["real"]])
    sites = select(real) if fixed_sites is None else fixed_sites
    save(root / kind / "profiles.json", dict(sites=sites, arms=data))
    print(kind, sites)
    for arm, cases in data.items():
        print(arm, counts([r["final"] for r in cases]))


def swap_metrics(before, after):
    """Track physical polarity separately from imitation of a biased donor."""
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if before.shape != after.shape:
        raise ValueError("Mismatched paired scores")
    base, post = counts(before), counts(after)
    target = before[:, ::-1]
    shift = after - before
    m = (shift[:, 1] - shift[:, 0]) / 2
    return dict(
        before=base,
        after=post,
        both_far=int(np.all(after < 0, axis=1).sum()),
        toward=int(((target - before) * shift > 0).sum()),
        closer=int((np.abs(after - target) < np.abs(before - target)).sum()),
        correct_shift=int((shift[:, 0] < 0).sum() + (shift[:, 1] > 0).sum()),
        sign_changes=int((after * before < 0).sum()),
        both_correct_shift=int(((shift[:, 0] < 0) & (shift[:, 1] > 0)).sum()),
        mean_signed=float(m.mean()),
        mean_abs=float(np.abs(shift).mean()),
        pair_shift=m.tolist(),
    )


def projected_response(work, kind, arm, i, view, mask, prefix=""):
    rows = center_rows(mask)
    velocity = []
    for sign in SIGNS:
        stem = prefix + name(arm, i, view, sign)
        values = np.fromfile(work / (stem + ".velocity"), dtype="<f4").reshape(
            1 + 2 * LAYERS[kind], len(rows), -1
        )
        velocity.append(to_center(values, mask))
    return float(SIGMA) * (velocity[0] - velocity[1])


def propagation(work, kind, branch, arm, i, mask, templates, view, original):
    """Track the intervention through every downstream residual, with a fixed floor."""
    moved = projected_response(work, kind, arm, i, view, mask, branch + "-")
    actual = response(work, kind, arm, i, view, branch + "-")[mask]
    error = np.linalg.norm(moved[-1] - actual) / np.linalg.norm(actual)
    if not np.isfinite(error) or error > 0.001:
        raise ValueError("Invalid transplanted final readout")
    return profile(moved, templates, mask, np.linalg.norm(original[mask]))[
        0
    ].tolist(), float(error)


def score(base, previous, root, kind, lens=None):
    work = root / kind / "patch"
    verified = read(work / "verified.json")
    profile_path = work.parent / "profiles.json"
    if verified["profiles"] != digest(profile_path):
        raise ValueError("Modified layer selection")
    data = read(profile_path)
    if lens is not None:
        project(work, kind, lens)
    stamps = read(work / "hashes.json")
    prev = previous / kind
    hashes = read(prev / "fields.json")
    report = dict(sites=verified["sites"], arms={})
    for arm in ARMS:
        cases = data["arms"][arm]
        before = [c["final"] for c in cases]
        out = {}
        for branch in BRANCHES:
            after = []
            trajectories = []
            errors = []
            for i in PAIRS:
                _, _, _, templates, _, mask, _ = fields(base, prev, kind, i, hashes)
                trajectory = []
                for v in SUPPORTS:
                    original = response(work.parent / "trace", kind, arm, i, v)
                    values, error = propagation(
                        work, kind, branch, arm, i, mask, templates, v, original
                    )
                    errors.append(error)
                    trajectory.append(values)
                    for s in SIGNS:
                        stem = branch + "-" + name(arm, i, v, s)
                        if stamps[stem]["output"] != digest(work / (stem + ".clean")):
                            raise ValueError("Mismatched clean output")
                trajectories.append(trajectory)
                after.append(
                    contrast(
                        [
                            response(work, kind, arm, i, v, branch + "-")
                            for v in SUPPORTS
                        ],
                        templates,
                        mask,
                    )
                )
            slot = 1 + 2 * verified["sites"][branch] + int(branch == "ffn")
            pre = [[v["gaps"][slot] for v in item["views"]] for item in cases]
            post = np.array(trajectories)[:, :, slot].tolist()
            out[branch] = dict(
                gaps=after,
                trajectories=trajectories,
                max_error=max(errors),
                immediate=swap_metrics(pre, post),
                immediate_held=swap_metrics(pre[SPLIT:], post[SPLIT:]),
                all=swap_metrics(before, after),
                held=swap_metrics(before[SPLIT:], after[SPLIT:]),
            )
            print(kind, arm, branch, out[branch]["all"])
        report["arms"][arm] = out
    save(root / kind / "swaps.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("project", "measure", "score"))
    cli.add_argument("kind", choices=LAYERS)
    cli.add_argument("base", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--lens", type=Path)
    a = cli.parse_args()
    if a.action == "project":
        if not a.lens:
            cli.error("project requires --lens")
        project(a.root / a.kind / "trace", a.kind, a.lens.resolve())
    elif a.action == "score":
        score(a.base, a.previous, a.root, a.kind, a.lens or a.root / (a.kind + "-lens"))
    else:
        measure(a.base, a.previous, a.root, a.kind)


if __name__ == "__main__":
    main()
