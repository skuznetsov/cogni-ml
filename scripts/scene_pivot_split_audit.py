"""Audit saved equal-strength split transplants without executing a model."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np

from scene_pivot_intervention import fields, key_for, load_field
from scene_pivot_trace import LAYERS, WIDTH, center_rows, read

ARMS = ("real", "decoy")
VIEWS = ("near", "far")
SIGNS = ("plus", "minus")
BRANCHES = ("attn", "ffn")
PAIRS = range(16, 24)
MODES = ("support", "context")
TOL = 1e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stem(arm, pair, view, sign):
    return f"{arm}-{pair:03d}-{view}-{sign}"


def signed_step(recipient, donor):
    """Return the displacement for the recipient's plus branch in float64."""
    r = np.asarray(recipient, dtype=np.float64)
    d = np.asarray(donor, dtype=np.float64)
    require(r.shape == d.shape and r.shape[0] == 2, "Unmatched signed pair")
    require(np.isfinite(r).all() and np.isfinite(d).all(), "Nonfinite branch")
    return 0.5 * ((d[0] - d[1]) - (r[0] - r[1]))


def expected_patch(recipient, donor, target):
    r = np.asarray(recipient, dtype=np.float64)
    step = signed_step(r, donor)
    norm = float(np.linalg.norm(step))
    require(np.isfinite(target) and 0 < target <= norm * (1 + 1e-12), "Invalid target")
    scaled = (target / norm) * step
    return np.stack((r[0] + scaled, r[1] - scaled)).astype("<f4")


def check_patch(recipient, donor, actual, target):
    expected = expected_patch(recipient, donor, target)
    actual = np.asarray(actual)
    require(
        actual.dtype == np.dtype("<f4") and actual.shape == expected.shape,
        "Invalid patch shape or dtype",
    )
    require(actual.tobytes() == expected.tobytes(), "Incorrect signed transplant")
    effects = actual.astype(np.float64) - np.asarray(recipient, dtype=np.float64)
    norms = [
        np.linalg.norm(effects[0]),
        np.linalg.norm(effects[1]),
        np.linalg.norm(0.5 * (effects[0] - effects[1])),
    ]
    err = max(abs(float(n) / target - 1) for n in norms)
    require(err <= TOL, f"Rounded transplant norm differs by {err:g}")
    return err


def same_bytes(a, b):
    # Compare bits, including signed zero, without copying whole traces.
    return a.shape == b.shape and np.array_equal(a.view("<u4"), b.view("<u4"))


def trace_at(folder, id_, kind, rows):
    shape = (1 + 4 * LAYERS[kind], len(rows), WIDTH[kind])
    path = folder / (id_ + ".trace")
    require(path.stat().st_size == 4 * int(np.prod(shape)), f"Wrong trace size {path}")
    return np.memmap(path, dtype="<f4", mode="r", shape=shape)


def check_hashes(folder):
    jobs = read(folder / "jobs.json")
    hashes = read(folder / "hashes.json")
    require(len({j["id"] for j in jobs}) == len(jobs), f"Duplicate jobs in {folder}")
    require(set(hashes) == {j["id"] for j in jobs}, f"Incomplete hashes in {folder}")
    for job in jobs:
        keys = {k for k in ("input", "output", "trace", "patch") if k in job}
        require(set(hashes[job["id"]]) == keys, f"Incomplete hash keys {job['id']}")
        for key in keys:
            require(
                sha256(Path(job[key])) == hashes[job["id"]][key],
                f"Changed {key} {job['id']}",
            )
    return {j["id"]: j for j in jobs}


def final_gap(folder, kind, arm, pair, branch, templates, mask):
    # Recompute the published endpoint contrast from saved clean outputs.
    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        n = np.linalg.norm(x)
        require(np.isfinite(n) and n > 0, "Undefined endpoint direction")
        return x / n

    direction = unit(templates["near"][mask]) - unit(templates["far"][mask])
    result = []
    for view in VIEWS:
        plus, minus = (
            load_field(
                folder / (branch + "-" + stem(arm, pair, view, s) + ".clean"), kind
            )
            for s in SIGNS
        )
        result.append(
            float(np.sum(unit((minus.astype(float) - plus)[mask]) * direction))
        )
    return result


def audit_inputs(kind, base, archive, root):
    """Reassemble both unsplit signed samples from disjoint on-disk rows."""
    old = archive / kind / "trace"
    hashes = read(old / "hashes.json")
    data = {m: read(root / m / kind / "centers.json")["pairs"] for m in MODES}
    decoy = (archive / kind / "encode").resolve(strict=True).parents[1] / "decoy"
    shares = {a: [] for a in ARMS}
    checked = 0
    for i, pair in enumerate(PAIRS):
        for arm in ARMS:
            images = [
                cv2.imread(
                    str(
                        (base if arm == "real" else decoy) / (key_for(pair, v) + ".png")
                    )
                )
                for v in VIEWS
            ]
            y, x = np.nonzero(np.any(images[0] != images[1], axis=2))
            tiles = np.unique((y // 16) * 32 + x // 16)
            mask = np.zeros(1024, dtype=bool)
            mask[tiles] = True
            for m in MODES:
                case = data[m][i]
                require(
                    case["pair"] == pair
                    and case["masks"][arm] == tiles.tolist()
                    and not mask[case["rows"]].any(),
                    "Incorrect spatial partition",
                )
            for sign in SIGNS:
                ids = [stem(arm, pair, v, sign) for v in VIEWS]
                split = {}
                for m, active in zip(MODES, (mask, ~mask)):
                    folder = root / m / kind / "trace"
                    a, b = split[m] = [
                        np.fromfile(folder / (t + ".sample"), "<f4").reshape(1024, -1)
                        for t in ids
                    ]
                    require(same_bytes(a[~active], b[~active]), "Changed inactive rows")
                for j, t in enumerate(ids):
                    joined = np.where(
                        mask[:, None], split["support"][j], split["context"][j]
                    )
                    require(
                        hashlib.sha256(joined.tobytes()).hexdigest()
                        == hashes[t]["input"],
                        "Recombined rows differ from matched-center reference",
                    )
                    checked += 1
                if sign == "plus":
                    s, c = (
                        np.sum((a.astype(float) - b) ** 2) for a, b in split.values()
                    )
                    require(
                        s > 0 and c > 0 and np.isfinite(s + c), "Invalid input energy"
                    )
                    shares[arm].append(float(s / (s + c)))
    return dict(reassembled=checked, support_squared_fraction=shares)


def audit(kind, base, previous, root):
    folders = {mode: root / mode / kind for mode in MODES}
    traces, patches, profiles, swaps = {}, {}, {}, {}
    for mode, folder in folders.items():
        profiles[mode] = read(folder / "profiles.json")
        swaps[mode] = read(folder / "swaps.json")
        verified = read(folder / "patch/verified.json")
        sites = profiles[mode]["sites"]
        require(
            set(sites) == set(BRANCHES)
            and sites == verified["sites"] == swaps[mode]["sites"],
            f"Changed sites for {mode}",
        )
        require(
            verified["profiles"] == sha256(folder / "profiles.json")
            and verified["self_swaps"] == 2,
            f"Invalid verification record for {mode}",
        )
        traces[mode] = check_hashes(folder / "trace")
        patches[mode] = check_hashes(folder / "patch")
    require(
        profiles["support"]["sites"] == profiles["context"]["sites"], "Unmatched sites"
    )
    sites = profiles["support"]["sites"]
    expected_traces = {
        stem(a, i, v, s) for a in ARMS for i in PAIRS for v in VIEWS for s in SIGNS
    }
    expected_patches = {b + "-" + t for b in BRANCHES for t in expected_traces}
    for mode in MODES:
        require(
            {k for k, j in traces[mode].items() if "trace" in j} == expected_traces,
            f"Missing trace jobs {mode}",
        )
        require(
            {k for k, j in patches[mode].items() if "trace" in j} == expected_patches,
            f"Missing patch jobs {mode}",
        )
        v = read(folders[mode] / "patch/verified.json")
        require(
            len(v["checks"]) == len(expected_patches)
            and set(v["checks"]) == expected_patches,
            f"Invalid checked jobs {mode}",
        )
        control = folders[mode] / "trace/real-016-near-plus.clean"
        for branch in BRANCHES:
            require(
                (folders[mode] / f"patch/self-{branch}.clean").read_bytes()
                == control.read_bytes(),
                f"Self transplant changed output {mode} {branch}",
            )

    max_error, max_gap_error, checked = 0.0, 0.0, 0
    hashes = read(previous / kind / "fields.json")
    for pair in PAIRS:
        _, _, _, templates, _, mask, _ = fields(
            base, previous / kind, kind, pair, hashes
        )
        for branch in BRANCHES:
            layer = sites[branch]
            require(0 <= layer < LAYERS[kind], "Invalid layer")
            slot = 4 * layer + (1 if branch == "attn" else 3)
            local, rows_by_mode = {}, {}
            for mode in MODES:
                rows = None
                for arm in ARMS:
                    for view in VIEWS:
                        arrays = []
                        for sign in SIGNS:
                            t = stem(arm, pair, view, sign)
                            job = traces[mode][t]
                            if rows is None:
                                rows = job["rows"]
                            require(
                                job["rows"] == rows == center_rows(mask),
                                f"Unmatched rows {mode} {t}",
                            )
                            require(
                                Path(job["trace"]).resolve()
                                == (folders[mode] / "trace" / (t + ".trace")).resolve(),
                                f"Wrong source trace {mode} {t}",
                            )
                            a = trace_at(folders[mode] / "trace", t, kind, rows)
                            arrays.append(a[slot].copy())
                        local[mode, arm, view] = np.stack(arrays)
                rows_by_mode[mode] = rows
            require(
                rows_by_mode["support"] == rows_by_mode["context"],
                "Unmatched split rows",
            )
            target = min(
                float(
                    np.linalg.norm(
                        signed_step(local[m, a, v], local[m, a, VIEWS[1 - j]])
                    )
                )
                for m in MODES
                for a in ARMS
                for j, v in enumerate(VIEWS)
            )
            for mode in MODES:
                folder = folders[mode]
                for arm in ARMS:
                    for j, view in enumerate(VIEWS):
                        recipient = local[mode, arm, view]
                        donor = local[mode, arm, VIEWS[1 - j]]
                        actual = []
                        for sign in SIGNS:
                            t = stem(arm, pair, view, sign)
                            id_ = branch + "-" + t
                            src, job = traces[mode][t], patches[mode][id_]
                            rows = rows_by_mode[mode]
                            require(
                                job["branch"] == branch
                                and job["layer"] == layer
                                and job["rows"] == rows,
                                f"Wrong intervention site {mode} {id_}",
                            )
                            require(
                                Path(job["trace"]).resolve()
                                == (folder / "patch" / (id_ + ".trace")).resolve(),
                                f"Wrong patched trace {mode} {id_}",
                            )
                            require(
                                Path(job["input"]).read_bytes()
                                == Path(src["input"]).read_bytes(),
                                f"Changed input {mode} {id_}",
                            )
                            a = trace_at(folder / "trace", t, kind, rows)
                            b = trace_at(folder / "patch", id_, kind, rows)
                            require(
                                same_bytes(a[:slot], b[:slot]),
                                f"Changed prefix {mode} {id_}",
                            )
                            require(
                                b[slot].tobytes() == Path(job["patch"]).read_bytes(),
                                f"Patch not consumed {mode} {id_}",
                            )
                            require(
                                not same_bytes(a[slot + 1], b[slot + 1]),
                                f"No next-state change {mode} {id_}",
                            )
                            actual.append(b[slot].copy())
                            checked += 1
                        max_error = max(
                            max_error,
                            check_patch(recipient, donor, np.stack(actual), target),
                        )
                    gap = final_gap(
                        folder / "patch", kind, arm, pair, branch, templates, mask
                    )
                    recorded = swaps[mode]["arms"][arm][branch]["gaps"][pair - 16]
                    error = float(np.max(np.abs(np.asarray(gap) - recorded)))
                    require(
                        np.isfinite(error) and error < 1e-10,
                        f"Incorrect endpoint score {mode} {arm} {pair}",
                    )
                    max_gap_error = max(max_gap_error, error)
    return dict(
        kind=kind,
        sites=sites,
        checked_jobs=checked,
        max_relative_norm_error=max_error,
        max_endpoint_error=max_gap_error,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=WIDTH)
    cli.add_argument("base", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument(
        "root", type=Path, help="Directory containing support/ and context/"
    )
    cli.add_argument("archive", type=Path, help="Matched-center reference")
    args = cli.parse_args()
    result = audit(
        args.kind, args.base.resolve(), args.previous.resolve(), args.root.resolve()
    )
    result["inputs"] = audit_inputs(args.kind, args.base, args.archive, args.root)
    print(result)


if __name__ == "__main__":
    main()
