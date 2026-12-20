"""Offline pose proposals on post-SiLU decoder features, before RGB projection.

The archive contains centered crops of one backlit figure. This is a lateral
arm prior, not a general skeleton extractor. No RGB, labels, time or camera
information enters the detector. A graph node covers a 2x2 feature block.
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

MODELS = {"qwen": 144, "ideogram": 128}
MODES = ("feature", "flat", "shuffled", "feature-cut", "flat-cut", "shuffled-cut")
GRID = np.indices((192, 192), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()


def foreground(features):
    # Polarity from the centered-subject prior. Keep the same support in
    # both ablations so they isolate the effect of *edges* within it.
    h, w, c = features.shape
    samples = features[::3, ::3].reshape(-1, c)
    samples = samples - samples.mean(0)
    eig, vec = np.linalg.eigh(samples.T @ samples)
    if eig[-1] <= 1e-6:
        return None
    axis = features @ vec[:, -1]
    if np.median(axis[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]) > np.median(axis):
        axis = -axis
    lo, hi = np.percentile(axis, (3, 93))
    # A bright edge can connect the toy to furniture under the first
    # component alone. Gate the branch against the full subject prototype.
    prototype = features[axis <= np.percentile(axis, 18)].mean(0)
    mismatch = np.linalg.norm(features - prototype, axis=-1)
    mask = (axis < lo + 0.29 * (hi - lo)) & (mismatch < 0.47 * (hi - lo))
    mask = ndi.binary_closing(mask, border_value=0)
    labels, _ = ndi.label(mask)
    y, x = np.indices(mask.shape)
    core = (np.abs(y - h / 2) < 0.2 * h) & (np.abs(x - w / 2) < 0.25 * w)
    hits = np.bincount(labels[core], minlength=2)
    if hits[1:].max() < core.sum() * 0.25:
        return None
    return labels == 1 + hits[1:].argmax()


def network(mask, features):
    """8-neighbour undirected graph with a medial bias and robust edge toll."""
    h, w = mask.shape
    ids = np.arange(mask.size).reshape(mask.shape)
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y, x = np.nonzero(mask)
        valid = (x + dx >= 0) & (x + dx < w) & (y + dy < h)
        y, x = y[valid], x[valid]
        keep = mask[y + dy, x + dx] & mask[y + dy, x] & mask[y, x + dx]
        rows.append(ids[y[keep], x[keep]])
        cols.append(ids[y[keep] + dy, x[keep] + dx])
    a, b = np.concatenate(rows), np.concatenate(cols)
    r = ndi.distance_transform_edt(mask).ravel()
    cost = np.where(b - a == 1, 1.0, np.where(b - a == w, 1.0, np.sqrt(2)))
    cost *= 1 + 3.0 / np.minimum(r[a], r[b])
    if features is not None and len(a):
        f = features.reshape(mask.size, -1)
        delta = np.linalg.norm(f[a] - f[b], axis=1)
        scale = max(1e-6, np.percentile(delta, 70))
        cost *= 1 + 0.85 * np.minimum(4, delta / scale)
    graph = csr_matrix((cost, (a, b)), shape=(mask.size, mask.size))
    return graph + graph.T


def pose(palm, elbow, shoulder, body):
    p, e, s, b = np.asarray([palm, elbow, shoulder, body], float)
    angle = float(-np.sign(p[0] - e[0]) * np.deg2rad(24))
    c, t = np.cos(angle), np.sin(angle)
    target = e + np.array([[c, -t], [t, c]]) @ (p - e)
    return dict(
        palm=p.tolist(),
        elbow=e.tolist(),
        shoulder=s.tolist(),
        body=b.tolist(),
        target=target.tolist(),
        angle=angle,
    )


def inverse_map(rig, mask):
    if rig is None:
        return GRID.copy()
    e, p = np.asarray(rig["elbow"]), np.asarray(rig["palm"])
    v = p - e
    length = np.linalg.norm(v)
    mid = (np.asarray(rig["target"]) - e) + v
    mid /= np.linalg.norm(mid)
    delta = GRID - e
    along = delta @ mid
    across = np.abs(delta @ np.array([-mid[1], mid[0]]))

    def ramp(x):
        u = np.clip(x, 0, 1)
        return u * u * (3 - 2 * u)

    # Use one inverse rotation on the distal patch, tapered at the hinge
    # and surroundings. Both sides of the motion must fit the corridor.
    weight = ramp((along + 5) / 17) * ramp((length + 28 - along) / 12)
    weight *= ramp((29 + length * 0.21 - across) / 15)
    for key, radius in (("shoulder", 24), ("body", 38)):
        weight *= ramp((np.linalg.norm(GRID - rig[key], axis=2) - radius) / 9)
    a = -rig["angle"] * weight
    c, s = np.cos(a), np.sin(a)
    x, y = delta.transpose(2, 0, 1)
    moved = e + np.stack((x * c - y * s, x * s + y * c), axis=-1)
    # A rectangular taper alone bends the window ledge and nearby knee.
    # Limit writes to the connected distal branch and its destination.
    # Vacated cells borrow the inverse-warped context from the same tile.
    support = mask.repeat(2, axis=0).repeat(2, axis=1)
    parts, _ = ndi.label(support & (along > -6) & (across < 23 + length * 0.21))
    label = parts[int(p[1]), int(p[0])]
    if not label:
        raise ValueError("palm disconnected from moving support")
    arm = ndi.binary_dilation(parts == label, iterations=3)
    moved = moved.clip(0, 191)
    x0, y0 = np.rint(moved).astype(int).transpose(2, 0, 1)
    write = (arm | arm[y0, x0]) & (weight > 0)
    return np.where(write[..., None], moved, GRID).astype("<f4")


def weak_section(graph, shape, path, arc):
    """Find a weak cross section inside the central part of an arm branch.

    Sum conductance across planes normal to the palm-to-shoulder chord.
    Consider only local edges near the sleeve. A soft central prior breaks
    ties and suppresses distant cuts through fingers or the torso.
    """
    chord = path[-1] - path[0]
    direction = chord / max(np.linalg.norm(chord), 1e-6)
    edges = graph.tocoo()
    half = edges.row < edges.col
    a, b = edges.row[half], edges.col[half]
    affinity = 1 / edges.data[half]
    y, x = np.indices(shape)
    xy = np.column_stack((x.ravel(), y.ravel()))
    along = xy @ direction
    lo, hi = np.minimum(along[a], along[b]), np.maximum(along[a], along[b])
    across = xy @ np.array([-direction[1], direction[0]])
    station = arc / arc[-1]

    def cost(i):
        node = int(path[i, 1]) * shape[1] + int(path[i, 0])
        cross = (
            (lo <= along[node])
            & (hi > along[node])
            & (np.abs(across[a] - across[node]) <= 13)
            & (np.abs(across[b] - across[node]) <= 13)
        )
        return (
            affinity[cross].sum() * (1 + 4 * (station[i] - 0.48) ** 2)
            if cross.any()
            else np.inf
        )

    options = np.flatnonzero((station >= 0.30) & (station <= 0.70))
    return min(options, key=cost)


def candidates(mask, edges, click=None, cut=False):
    h, w = mask.shape
    y, x = np.indices(mask.shape)
    r = ndi.distance_transform_edt(mask)
    core = r - 0.37 * np.hypot(x - w * 0.5, y - h * 0.51)
    by, bx = np.unravel_index(core.argmax(), core.shape)
    if r[by, bx] < 8:
        return
    root = by * w + bx
    graph = network(mask, edges)
    dist, prev = dijkstra(graph, indices=root, return_predecessors=True)
    dist = dist.reshape(mask.shape)
    # Geodesic extrema include blade, knees and fingers. Reject cropped
    # tips and require a long lateral path through a plausible sleeve.
    dist[~np.isfinite(dist)] = -1
    if click is None:
        tips = (dist == ndi.maximum_filter(dist, size=11)) & (dist > 0)
    else:
        # Snap a pointer to an interior sample within eight source pixels.
        # The only hint is the user's grab, never a hinge or a pin.
        proximity = np.hypot(2 * x + 0.5 - click[0], 2 * y + 0.5 - click[1])
        eligible = (dist > 0) & (proximity <= 8) & (r >= 2)
        if not eligible.any():
            return
        merit = np.where(eligible, proximity - np.minimum(r, 5), np.inf)
        tips = merit == merit.min()
    for ty, tx in zip(*np.nonzero(tips)):
        if click is None and not (
            1 <= tx < w - 1 and 0.36 * h <= ty <= 0.9 * h and abs(tx - bx) >= 24
        ):
            continue
        if click is None and tx in (1, w - 2) and mask[:, tx].sum() > 8:
            continue  # A broad open cross-section is a cropped limb.
        path = []
        node = ty * w + tx
        while node != root:
            path.append((node % w, node // w))
            node = prev[node]
        path = np.array(path + [(bx, by)], float)
        arc = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        radius = r[path[:, 1].astype(int), path[:, 0].astype(int)]
        # A fingertip is often a narrow satellite of a much wider hand.
        # Pick the widest early handle before tracing the sleeve inward.
        palm_i = (
            0
            if click is not None
            else np.argmax(radius - 0.32 * np.abs(arc - 7) - 20 * (arc > 11))
        )
        reach = arc[-1] - arc[palm_i]
        if not 24 <= reach <= 74 or radius[palm_i] < 2:
            continue
        palm = path[palm_i]
        if (
            np.abs(palm - [bx, by])[0] < 19
            or palm[1] < by - 10
            or np.linalg.norm(palm - [bx, by]) < 0.74 * reach
        ):
            continue
        # The shoulder is on the proximal end of the narrow branch,
        # backed by thicker trunk support. A guard keeps it off the neck.
        attached = (radius >= 9) & (arc >= arc[palm_i] + reach * 0.53)
        index = np.flatnonzero(attached)
        if not len(index):
            continue
        si = np.argmin(np.abs(arc - np.clip(arc[index[0]], arc[-1] - 16, arc[-1] - 7)))
        if si <= palm_i + 10:
            continue
        s = path[si]
        arm = arc[si] - arc[palm_i]
        if not 20 <= arm <= 59 or s[1] > 0.61 * h or palm[1] < s[1] - 9:
            continue
        middle = (arc >= arc[palm_i] + 0.2 * arm) & (arc <= arc[si] - 0.12 * arm)
        sleeve = radius[middle]
        if sleeve.min() < 2 or not 3 <= sleeve.mean() <= 9.5:
            continue
        if cut:
            ei = palm_i + weak_section(
                graph,
                mask.shape,
                path[palm_i : si + 1],
                arc[palm_i : si + 1] - arc[palm_i],
            )
        else:
            ei = np.argmin(abs(arc - (arc[palm_i] + 0.48 * arm)))
        e = path[ei]
        if abs(e[0] - palm[0]) < 6:
            continue
        # A hand extends away from the trunk. A branch that starts
        # downwards along the torso and turns out is often a bent knee.
        if abs(e[0] - s[0]) < 0.23 * arm or abs(e[0] - s[0]) < 0.5 * abs(e[1] - s[1]):
            continue
        points = np.stack((palm, e, s, [bx, by])) * 2 + 0.5
        rig = pose(*points)
        if not all(6 <= u <= 185 for u in rig["target"]):
            continue
        # Prefer separated long lateral reaches to short vertical lobes.
        score = (
            np.linalg.norm(palm - [bx, by])
            - 1.3 * abs(sleeve.mean() - 5)
            - 0.4 * max(0, by - palm[1])
        )
        yield score, rig


def detect(features, mask, mode, click=None):
    if mask is None:
        return None
    cut = mode.endswith("-cut")
    mode = mode.removesuffix("-cut")
    if mode == "shuffled":
        rng = np.random.default_rng(724)
        features = features.copy()
        features[mask] = rng.permutation(features[mask])
    elif mode == "flat":
        features = None
    elif mode != "feature":
        raise ValueError("unknown ablation")
    return max(
        candidates(mask, features, click, cut), key=lambda v: v[0], default=(0, None)
    )[1]


def run(root, clicks=None):
    paths = {m: sorted((root / "features" / m).glob("ninja*.f32")) for m in MODELS}
    ids = [p.stem for p in paths["qwen"]]
    if not ids or ids != [p.stem for p in paths["ideogram"]]:
        raise ValueError("unpaired feature sets")
    if clicks is not None:
        if not clicks or not clicks.keys() <= set(ids):
            raise ValueError("unknown pointer set")
        ids = list(clicks)
    result = {i: {} for i in ids}
    for model, width in MODELS.items():
        folders = {
            mode: (root if mode == "feature" else root / mode) / "maps" / model
            for mode in MODES
        }
        for folder in folders.values():
            folder.mkdir(parents=True, exist_ok=True)
        for path in paths[model]:
            if path.stem not in result:
                continue
            click = clicks[path.stem] if clicks is not None else None
            tile = np.fromfile(path, "<f4").reshape(96, 2, 96, 2, width)
            if not np.isfinite(tile).all():
                raise ValueError(f"invalid tile {path}")
            features = tile.mean(axis=(1, 3))
            mask = foreground(features)
            rigs = {mode: detect(features, mask, mode, click) for mode in MODES}
            result[path.stem][model] = rigs
            for mode, folder in folders.items():
                inverse_map(rigs[mode], mask).tofile(folder / path.name)
        print(
            model,
            {
                mode: sum(row[model][mode] is not None for row in result.values())
                for mode in MODES
            },
        )
    (root / "predictions.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


def gallery(root, crops):
    data = json.loads((root / "predictions.json").read_text())
    scores = json.loads((root / "assessment.json").read_text())
    (root / "source").mkdir(exist_ok=True)
    rows = {mode: [] for mode in MODES}
    for name, predictions in data.items():
        shutil.copyfile(crops / (name + ".png"), root / "source" / (name + ".png"))
        for mode in MODES:
            row = dict(id=name)
            for model in MODELS:
                rig = predictions[model][mode]
                test = scores[name][model][mode]
                native = test["native"]
                if not rig:
                    if not native["ok"]:
                        raise ValueError(f"abstention changed {name}")
                    row[model] = None
                    continue
                reason = (
                    native["reason"]
                    if test["clear"]
                    else "ambiguous match"
                    if test["match"]
                    else test["reason"]
                )
                if native["pinned_changes"]:
                    reason = (
                        f"{reason} · {native['pinned_changes']} changed anchor pixels"
                    )
                elif test["ok"]:
                    reason = "Palm tracked · anchors unchanged"
                elif test["match"] and native["ok"]:
                    reason = (
                        "Different arm · motion tracked, anchors unchanged"
                        if test["clear"]
                        else "Ambiguous view · motion tracked, anchors unchanged"
                    )
                row[model] = dict(rig, ok=test["ok"], reason=reason)
            rows[mode].append(row)
    rows["eligible"] = json.loads((root / "score.json").read_text())["qwen"]["feature"][
        "clear_frames"
    ]
    rows["clicked"] = (root / "pointers.json").is_file()
    template = (
        Path(__file__)
        .with_name("qwen_image21_scene_connectivity_gallery.html")
        .read_text()
    )
    (root / "comparison.html").write_text(
        template.replace("/*REPORT*/null", json.dumps(rows).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gallery", type=Path, metavar="SOURCE_CROPS")
    parser.add_argument(
        "--pointers", type=Path, help="optional diagnostic grab coordinates"
    )
    args = parser.parse_args()
    if args.gallery:
        gallery(args.root, args.gallery)
    else:
        run(args.root, json.loads(args.pointers.read_text()) if args.pointers else None)
