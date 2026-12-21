"""Offline directional response scoring on clean latent grids.

Coordinates and flow are in 512px image coordinates. Drag is a displacement.
The projection is a local first-order diagnostic, not decoded object motion.
"""

import numpy as np

SIZE = 512.0
RADIUS = 40.0


def resize_labels(a, h, w):
    y = np.minimum(((np.arange(h) + 0.5) * a.shape[0] / h).astype(int), a.shape[0] - 1)
    x = np.minimum(((np.arange(w) + 0.5) * a.shape[1] / w).astype(int), a.shape[1] - 1)
    return a[y[:, None], x[None, :]]


def cell_maps(
    source, plus, minus, delta, flow, anchor, mobile, neighbor, point, drag, parts=None
):
    """Return per-cell diagnostics; NaN denotes an unidentifiable projection."""
    source, plus, minus, delta = [
        np.asarray(a, dtype=np.float64) for a in (source, plus, minus, delta)
    ]
    if source.ndim != 3 or min(source.shape[:2]) < 2 or source.shape[-1] < 1:
        raise ValueError("Expected HWC latent grids")
    if any(a.shape != source.shape for a in (plus, minus, delta)):
        raise ValueError("Latent shapes differ")
    if not all(np.isfinite(a).all() for a in (source, plus, minus, delta)):
        raise ValueError("Non-finite latents")
    h, w = source.shape[:2]
    flow = np.asarray(flow, dtype=float)
    masks = [np.asarray(a) for a in (anchor, mobile, neighbor)]
    if flow.ndim != 3 or flow.shape[-1] != 2 or not np.isfinite(flow).all():
        raise ValueError("Invalid flow")
    if any(a.shape != flow.shape[:2] or not np.isin(a, [0, 1]).all() for a in masks):
        raise ValueError("Invalid masks")
    point, drag = np.asarray(point, float), np.asarray(drag, float)
    if (
        point.shape != (2,)
        or drag.shape != (2,)
        or not np.isfinite([point, drag]).all()
    ):
        raise ValueError("Invalid gesture")
    if (
        not 0 <= point[0] < SIZE
        or not 0 <= point[1] < SIZE
        or np.linalg.norm(drag) == 0
    ):
        raise ValueError("Invalid gesture position or displacement")
    flow = resize_labels(flow, h, w)
    anchor, mobile, neighbor = [resize_labels(a.astype(bool), h, w) for a in masks]
    if (mobile & neighbor).any():
        raise ValueError("Mobile and neighbor masks overlap")
    y, x = np.indices((h, w))
    distance = np.hypot(
        (x + 0.5) * SIZE / w - 0.5 - point[0], (y + 0.5) * SIZE / h - 0.5 - point[1]
    )
    injected = np.any(delta != 0, axis=-1)
    if not injected.any():
        raise ValueError("Empty injection")
    remote = (distance >= RADIUS) & ~injected
    gy, gx = np.gradient(source, SIZE / h, SIZE / w, axis=(0, 1))
    response = (plus - minus) * 0.5
    magnitude = np.linalg.norm(flow, axis=-1)
    moving = magnitude > 1e-8
    drag_unit = drag / np.linalg.norm(drag)
    drag_cosine = np.zeros((h, w))
    np.divide(flow @ drag_unit, magnitude, out=drag_cosine, where=moving)
    direction = np.broadcast_to(drag_unit, (h, w, 2)).copy()
    direction[moving] = flow[moving] / magnitude[moving, None]
    orth = np.stack((-direction[..., 1], direction[..., 0]), axis=-1)

    def tangent(d):
        return -(gx * d[..., 0, None] + gy * d[..., 1, None])

    t, o = tangent(direction), tangent(orth)
    tt, oo = (t * t).sum(-1), (o * o).sum(-1)
    # Use a relative floor as well as an absolute floor to avoid flat cells.
    floor = max(float(np.max(tt + oo)) * 1e-10, 1e-20)
    valid = tt > floor
    projected = np.full((h, w), np.nan)
    np.divide((response * t).sum(-1), tt, out=projected, where=valid)
    control = np.full((h, w), np.nan)
    np.divide((response * o).sum(-1), oo, out=control, where=oo > floor)
    corr = np.full((h, w), np.nan)
    np.divide(
        (t * o).sum(-1), np.sqrt(tt * oo), out=corr, where=(tt > floor) & (oo > floor)
    )
    # Joint regression separates direction only where the two tangents differ.
    cross = (t * o).sum(-1)
    determinant = tt * oo - cross * cross
    identifiable = np.isfinite(corr) & (np.abs(corr) < 0.95)
    joint = np.full((h, w), np.nan)
    joint_orth = np.full((h, w), np.nan)
    rt, ro = (response * t).sum(-1), (response * o).sum(-1)
    np.divide(rt * oo - ro * cross, determinant, out=joint, where=identifiable)
    np.divide(ro * tt - rt * cross, determinant, out=joint_orth, where=identifiable)
    other_link = np.zeros_like(mobile)
    if parts is not None:
        if parts.shape != masks[0].shape:
            raise ValueError("Parts and labels differ")
        click_id = parts[
            int(point[1] * parts.shape[0] / SIZE), int(point[0] * parts.shape[1] / SIZE)
        ]
        if click_id not in (1, 2):
            raise ValueError("Gesture is not on a moving part")
        other_link = mobile & (resize_labels(parts, h, w) != click_id)
    return dict(
        other_link=other_link,
        distance=distance,
        injected=injected,
        remote=remote,
        anchor=anchor,
        mobile=mobile,
        neighbor=neighbor,
        expected=magnitude,
        flow=flow,
        drag_cosine=drag_cosine,
        tangent_norm_sq=tt,
        tangent_dot=rt,
        orthogonal_norm_sq=oo,
        orthogonal_dot=ro,
        projected=projected,
        orthogonal=control,
        tangent_correlation=corr,
        joint=joint,
        joint_orthogonal=joint_orth,
        response_norm=np.linalg.norm(response, axis=-1),
    )


def summarize(m):
    p, expected = m["projected"], m["expected"]
    remote = m["remote"]
    mobile = remote & m["mobile"] & ~m["anchor"] & (expected > 1e-8)
    static = remote & ~m["mobile"] & ~m["neighbor"] & ~m["anchor"]
    neighbor = remote & m["neighbor"] & ~m["anchor"]

    def stats(mask, field):
        v = field[mask & np.isfinite(field)]
        return dict(
            n=int(v.size),
            mean=float(v.mean()) if v.size else None,
            rms=float(np.sqrt(np.mean(v * v))) if v.size else None,
        )

    valid = mobile & np.isfinite(p)
    v, e = p[valid], expected[valid]
    denom = float(e @ e)
    control_mask = valid & (np.abs(m["tangent_correlation"]) < 0.95)
    ce = expected[control_mask]
    control_denom = float(ce @ ce)

    def gain_for(mask):
        v = mask & valid
        e = expected[v]
        d = float(e @ e)
        iv = v & np.isfinite(m["joint"])
        ie = expected[iv]
        di = float(ie @ ie)
        # A global dot product gives textured cells more weight. Check whether
        # that changes the sign obtained by normalizing each cell separately.
        norm = np.linalg.norm(m["response_norm"][v]) * np.sqrt(
            m["tangent_norm_sq"][v] @ (e * e)
        )
        transverse_norm = np.linalg.norm(m["response_norm"][v]) * np.sqrt(
            m["orthogonal_norm_sq"][v] @ (e * e)
        )
        return dict(
            transverse_cosine=float(m["orthogonal_dot"][v] @ e / transverse_norm)
            if transverse_norm
            else None,
            template_cosine=float(m["tangent_dot"][v] @ e / norm) if norm else None,
            n=int(v.sum()),
            gain=float(p[v] @ e / d) if d else None,
            identifiable_n=int(iv.sum()),
            identifiable_gain=float(m["joint"][iv] @ ie / di) if di else None,
            orthogonal_gain=float(m["joint_orthogonal"][iv] @ ie / di) if di else None,
            signed_agreement=float(np.mean(p[v] > 0)) if v.any() else None,
        )

    # Opposing and transverse motion distinguish a physical prediction from
    # merely following the pointer. Empty subsets remain unscorable.
    opposed = gain_for(mobile & (m["drag_cosine"] < -0.5))
    transverse = gain_for(mobile & (np.abs(m["drag_cosine"]) < 0.5))
    parallel = gain_for(mobile & (m["drag_cosine"] > 0.5))
    far = gain_for(mobile & (m["distance"] >= 150))
    far_opposed = gain_for(mobile & (m["distance"] >= 150) & (m["drag_cosine"] < -0.5))
    # Match static cells to the mobile distance distribution in 16px bins.
    bins = (m["distance"] / 16).astype(int)
    matched, mobile_matched, matched_neighbor = [], [], []
    for b in np.unique(bins[valid]):
        sm = static & (bins == b) & np.isfinite(p)
        mm = valid & (bins == b)
        if sm.any():
            matched.extend([float(np.abs(p[sm]).mean())] * int(mm.sum()))
            mobile_matched.extend(np.abs(p[mm]).tolist())
        nm = neighbor & (bins == b) & np.isfinite(p)
        if nm.any():
            matched_neighbor.extend([float(np.abs(p[nm]).mean())] * int(mm.sum()))
    return dict(
        remote_cells=int(remote.sum()),
        mobile_candidates=int(mobile.sum()),
        mobile=stats(mobile, p),
        static=stats(static, p),
        neighbor=stats(neighbor, p),
        mobile_gain=float(v @ e / denom) if denom else None,
        opposed_to_drag=opposed,
        transverse_to_drag=transverse,
        parallel_to_drag=parallel,
        near_parallel=gain_for(
            mobile & (m["distance"] < 150) & (m["drag_cosine"] > 0.5)
        ),
        far=far,
        far_opposed=far_opposed,
        other_link=gain_for(mobile & m["other_link"]),
        mobile_signed_agreement=float(np.mean(np.sign(v) == 1)) if v.size else None,
        orthogonal_control=stats(control_mask, m["orthogonal"]),
        identifiable_mobile_gain=float(m["joint"][control_mask] @ ce / control_denom)
        if control_denom
        else None,
        orthogonal_gain=float(m["joint_orthogonal"][control_mask] @ ce / control_denom)
        if control_denom
        else None,
        direction_identifiable=int(control_mask.sum()),
        matched_static_abs=float(np.mean(matched)) if matched else None,
        matched_mobile_abs=float(np.mean(mobile_matched)) if matched else None,
        matched_mobile_cells=len(matched),
        matched_neighbor_abs=float(np.mean(matched_neighbor))
        if matched_neighbor
        else None,
        neighbor_matched_mobile_cells=len(matched_neighbor),
        neighbor_response=stats(neighbor, m["response_norm"]),
        mobile_response=stats(mobile, m["response_norm"]),
    )


def score(source, plus, minus, delta, flow, anchor, mobile, neighbor, point, drag):
    return summarize(
        cell_maps(
            source, plus, minus, delta, flow, anchor, mobile, neighbor, point, drag
        )
    )
