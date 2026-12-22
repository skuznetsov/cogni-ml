"""CPU diagnostics for marked box clips. All images are uint8 RGB, 512x288.

Positions use the reference table plane; a box center above that plane is a
proxy. Failed observations remain in the output and are never interpolated.
"""

import cv2
import numpy as np

SIZE = (512, 288)
FRONT = np.array([(198, 115), (297, 120), (295, 207), (201, 201)], np.int32)
TOP = np.array([(198, 115), (218, 80), (308, 85), (297, 120)], np.int32)


def _image(im):
    im = np.asarray(im)
    if im.shape != (288, 512, 3) or im.dtype != np.uint8:
        raise ValueError("Expected a 288x512 uint8 RGB image")
    return im


def _color(im, color):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    if color == "red":
        mask = ((h <= 13) | (h >= 168)) & (s >= 85) & (v >= 45)
    elif color == "blue":
        mask = (h >= 95) & (h <= 135) & (s >= 80) & (v >= 45)
    elif color == "saturated":
        # Sensitivity check for hue changes on the low-saturation table.
        mask = (s >= 80) & (v >= 45)
    else:
        raise ValueError("Expected red, blue or saturated")
    return cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )


def _candidate(im, color):
    mask = _color(im, color)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ids = sorted(
        (i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 35),
        key=lambda i: -stats[i, cv2.CC_STAT_AREA],
    )
    if not ids:
        return None, "missing_color"
    i = ids[0]
    x, y, w, h, area = map(int, stats[i])
    if any(stats[j, cv2.CC_STAT_AREA] >= max(100, 0.22 * area) for j in ids[1:]):
        return None, "multiple_or_fragmented"
    if x <= 1 or y <= 1 or x + w >= 511 or y + h >= 287:
        return None, "clipped"
    points = cv2.findNonZero((labels == i).astype(np.uint8))
    hull = cv2.convexHull(points)
    filled = np.zeros_like(mask)
    cv2.fillConvexPoly(filled, hull, 1)
    # White print removes color but should not dominate the silhouette.
    if area / max(1, int(filled.sum())) < 0.60:
        return None, "fragmented"
    return (x, y, w, h), None


def _region(poly):
    m = np.zeros((288, 512), np.uint8)
    cv2.fillConvexPoly(m, poly, 1)
    return cv2.erode(m, np.ones((7, 7), np.uint8)).astype(bool)


FRONT_MASK = _region(FRONT)
TOP_MASK = _region(TOP)


def _white(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] < 65) & (hsv[..., 2] > 105)


def print_regions(im):
    """Locate symbol-sized white regions even in rejected or merged silhouettes.

    These size limits apply to this fixture at native resolution. This flags
    possible duplicates for inspection without assigning object identities.
    """
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    white = (hsv[..., 1] < 65) & (hsv[..., 2] > 105)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(white.astype(np.uint8))
    result = []
    for j in range(1, n):
        x, y, w, h, area = map(int, stats[j])
        if not (24 <= w <= 88 and 28 <= h <= 78 and 395 <= area <= 3350):
            continue
        if x < 2 or y < 2 or x + w >= 510 or y + h >= 286:
            continue
        crop = np.s_[y - 2 : y + h + 2, x - 2 : x + w + 2]
        inside = labels[crop] == j
        dilated = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8))
        border = (dilated > 0) & ~inside
        if (hsv[crop][..., 1][border] > 90).mean() >= 0.75:
            result.append((centers[j].tolist(), inside[2:-2, 2:-2], im[crop][border]))
    return sorted(result, key=lambda item: item[0])


def enclosed_prints(im):
    return [xy for xy, _, _ in print_regions(im)]


def _canonical(im, box, refbox):
    x, y, w, h = box
    rx, ry, rw, rh = refbox
    # Warp into reference coordinates, retaining the source front and top ROIs.
    matrix = np.array(
        [[rw / w, 0, rx - x * rw / w], [0, rh / h, ry - y * rh / h]], np.float32
    )
    return cv2.warpAffine(im, matrix, SIZE, flags=cv2.INTER_LINEAR)


def _iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def centered_mark(white, refwhite, otherwhite):
    """Separate print shape from its location in a changing silhouette.

    Use the same integer translation for both templates. Do not resize,
    rotate, search over poses, or remove extra white fragments.
    """
    if not white.any() or not refwhite.any():
        return None
    shift = np.argwhere(refwhite).mean(axis=0) - np.argwhere(white).mean(axis=0)
    if np.linalg.norm(shift) > 18:
        return None
    aligned = np.roll(white, np.rint(shift).astype(int), axis=(0, 1))
    score = _iou(aligned, refwhite)
    alt = _iou(aligned, otherwhite) if otherwhite is not None else None
    return dict(
        offset_xy=(-shift[::-1]).tolist(),
        iou=score,
        other_iou=alt,
        match=alt is not None and score >= 0.55 and score >= alt + 0.10,
    )


def _edges(im, color):
    mask = _color(im, color)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = cv2.findNonZero((labels == largest).astype(np.uint8))
    hull = np.zeros_like(mask)
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    edges = []
    for y in (95, 120, 145, 175, 195):
        xs = np.flatnonzero(hull[y])
        edges.append([int(xs[0]), int(xs[-1])] if len(xs) else None)
    return edges


def _near_mask(refbox):
    x, y, w, h = refbox
    outer = np.zeros((288, 512), bool)
    outer[
        max(0, y - 45) : min(288, y + h + 45), max(0, x - 45) : min(512, x + w + 45)
    ] = True
    return outer & _mask_box(refbox, 12).astype(bool)


def _mask_box(box, pad=18):
    m = np.ones((288, 512), np.uint8)
    if box is not None:
        x, y, w, h = box
        m[
            max(0, y - pad) : min(288, y + h + pad),
            max(0, x - pad) : min(512, x + w + pad),
        ] = 0
    m[:3] = m[-3:] = 0
    m[:, :3] = m[:, -3:] = 0
    return m


class TableTracker:
    """Track distributed reference tabletop features independently per frame."""

    def __init__(self, source, refbox):
        self.gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        self.points = cv2.goodFeaturesToTrack(
            self.gray,
            maxCorners=450,
            qualityLevel=0.015,
            minDistance=8,
            mask=_mask_box(refbox),
        )
        if self.points is None or len(self.points) < 20:
            raise ValueError("Insufficient source tabletop features")

    def register(self, frame, box):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        p = self.points
        q, st, _ = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, p, None, winSize=(25, 25), maxLevel=4
        )
        if q is None:
            return None
        back, rev, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.gray, q, None, winSize=(25, 25), maxLevel=4
        )
        if back is None:
            return None
        xy = q[:, 0]
        ix = np.clip(np.rint(xy[:, 0]).astype(int), 0, 511)
        iy = np.clip(np.rint(xy[:, 1]).astype(int), 0, 287)
        good = (st.ravel() != 0) & (rev.ravel() != 0)
        good &= np.linalg.norm(back[:, 0] - p[:, 0], axis=1) < 1.5
        good &= (xy[:, 0] >= 0) & (xy[:, 0] < 512) & (xy[:, 1] >= 0) & (xy[:, 1] < 288)
        good &= _mask_box(box)[iy, ix] != 0
        if good.sum() < 20:
            return None
        a, b = p[good, 0], xy[good]
        mat, inliers = cv2.estimateAffinePartial2D(
            a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if mat is None or inliers is None or not np.isfinite(mat).all():
            return None
        keep = inliers.ravel().astype(bool)
        if keep.sum() < 20 or keep.mean() < 0.55:
            return None
        spread = np.ptp(a[keep], axis=0)
        scale = float(np.linalg.norm(mat[:, 0]))
        if spread[0] < 150 or spread[1] < 65 or not 0.85 <= scale <= 1.18:
            return None
        residual = np.linalg.norm(a[keep] @ mat[:, :2].T + mat[:, 2] - b[keep], axis=1)
        if np.median(residual) > 1.5:
            return None
        return mat


def _registered(im, box, matrix):
    if matrix is None:
        return None, None
    inv = cv2.invertAffineTransform(np.asarray(matrix, np.float64))
    aligned = cv2.warpAffine(im, inv, SIZE)
    support = cv2.warpAffine(_mask_box(box) * 255, inv, SIZE) == 255
    return aligned, support


def measure_clip(source_rgb, frames_rgb, color, mark, other_source_rgb=None):
    """Measure each frame; mark is plus or ring. Other source enables shape discrimination.

    Frame rows include validity/reason, table_xy, width/height, mark scores,
    luminance and table registration. Summary reports coverage and relative x.
    """
    source = _image(source_rgb)
    if mark not in ("plus", "ring"):
        raise ValueError("Expected plus or ring")
    refbox, reason = _candidate(source, color)
    if refbox is None:
        raise ValueError("Invalid source: " + reason)
    refwhite = _white(source) & FRONT_MASK
    center_white = float(refwhite[156:166, 242:252].mean())
    if (mark == "plus" and center_white < 0.7) or (
        mark == "ring" and center_white > 0.3
    ):
        raise ValueError("Source print does not match requested mark")
    refedges = _edges(source, color)
    otherwhite = None
    if other_source_rgb is not None:
        other = _image(other_source_rgb)
        otherwhite = _white(other) & FRONT_MASK
    tracker = TableTracker(source, refbox)
    rows = []
    for index, frame in enumerate(frames_rgb):
        frame = _image(frame)
        box, reason = _candidate(frame, color)
        row = dict(
            frame=index,
            valid=False,
            reason=reason,
            box=box,
            table_xy=None,
            table_matrix=None,
            mark_iou=None,
            other_iou=None,
            mark_status="unmeasured",
            centered_mark=None,
            light=None,
        )
        # Registration is useful even if the expected paint disappears.
        mat = tracker.register(frame, box)
        if mat is not None:
            row["table_matrix"] = mat.tolist()
        if box is None:
            if color != "saturated":
                opposite = "blue" if color == "red" else "red"
                row["opposite_color_present"] = (
                    _candidate(frame, opposite)[0] is not None
                )
            rows.append(row)
            continue
        x, y, w, h = box
        rw, rh = refbox[2:]
        row.update(width_ratio=w / rw, height_ratio=h / rh)
        if not (0.65 <= w / rw <= 1.4 and 0.65 <= h / rh <= 1.4):
            row["reason"] = "size"
            rows.append(row)
            continue
        canon = _canonical(frame, box, refbox)
        edges = _edges(canon, color)
        edge_pairs = [
            (a, b)
            for a, b in zip(edges or [], refedges or [])
            if a is not None and b is not None
        ]
        row["edge_mae_px"] = (
            float(
                np.abs(np.array(edge_pairs)[:, 0] - np.array(edge_pairs)[:, 1]).mean()
            )
            if len(edge_pairs) == 5
            else None
        )
        white = _white(canon) & FRONT_MASK
        row["centered_mark"] = centered_mark(white, refwhite, otherwhite)
        score = _iou(white, refwhite)
        alt = _iou(white, otherwhite) if otherwhite is not None else None
        coverage = float(white.sum() / max(1, refwhite.sum()))
        if coverage < 0.25:
            status = "missing"
        elif alt is not None and alt > score + 0.10 and alt >= 0.45:
            status = "other"
        elif score >= 0.55 and (alt is None or score >= alt + 0.10):
            status = "match" if alt is not None else "similar_unconfirmed"
        else:
            status = "degraded_or_ambiguous"
        gray = cv2.cvtColor(canon, cv2.COLOR_RGB2GRAY).astype(float)
        # Exclude print and its vicinity when sampling front paint.
        exclude = (
            cv2.dilate((white | refwhite).astype(np.uint8), np.ones((5, 5), np.uint8))
            != 0
        )
        front = FRONT_MASK & ~exclude
        top = TOP_MASK
        if front.any():
            pixels = canon[front].astype(np.int16)
            row["red_minus_blue"] = float(np.median(pixels[:, 0] - pixels[:, 2]))
        light = dict(
            top=float(np.median(gray[top])),
            front=float(np.median(gray[front])) if front.any() else None,
        )
        row.update(mark_iou=score, other_iou=alt, mark_status=status, light=light)
        if mat is None:
            row["reason"] = "table_unregistered"
        else:
            inv = cv2.invertAffineTransform(mat)
            center = inv @ np.array([x + w / 2, y + h / 2, 1.0])
            row.update(valid=True, reason=None, table_xy=center.tolist())
            left = inv @ np.array([x, y + h / 2, 1.0])
            right = inv @ np.array([x + w, y + h / 2, 1.0])
            row["table_width_px"] = float(right[0] - left[0])
            aligned, support = _registered(frame, box, mat)
            support &= _mask_box(refbox).astype(bool)
            if support.mean() >= 0.25:
                diff = np.abs(aligned.astype(float) - source.astype(float))[support]
                row["table"] = dict(
                    support=float(support.mean()),
                    mae=float(diff.mean()),
                    fraction_over_10=float((diff.mean(axis=1) > 10).mean()),
                )
                near = support & _near_mask(refbox)
                if near.any():
                    ga = cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY)
                    gs = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
                    row["light"]["near_background"] = float(np.median(ga[near]))
                    row["light"]["near_background_delta"] = float(
                        np.median(ga[near].astype(float) - gs[near].astype(float))
                    )
            else:
                row["table"] = None
        rows.append(row)
    xy = [r["table_xy"] for r in rows if r["valid"]]
    summary = dict(
        frames=len(rows),
        valid=len(xy),
        coverage=len(xy) / len(rows) if rows else 0,
        mark_counts={
            s: sum(r["mark_status"] == s for r in rows)
            for s in (
                "match",
                "similar_unconfirmed",
                "other",
                "missing",
                "degraded_or_ambiguous",
                "unmeasured",
            )
        },
    )
    indexed = [(i, r["table_xy"][0]) for i, r in enumerate(rows) if r["valid"]]
    summary["x_relative"] = (
        [[i, x - indexed[0][1]] for i, x in indexed] if indexed else []
    )
    summary["first_valid_frame"] = indexed[0][0] if indexed else None
    for (i, x), (j, y) in zip(indexed, indexed[1:]):
        if j == i + 1:
            rows[j]["dx_px_frame"] = y - x
    return dict(frames=rows, summary=summary)


def compare_clips(
    source_rgb, recipient_rgb, edit_rgb, recipient_measurement, edit_measurement
):
    """Compare identical frame indices on common registered table support.

    Appearance is aligned to the source bbox independently for each frame.
    Missing observations are omitted and counted; no failed frame aborts a clip.
    """
    source = _image(source_rgb)
    ra, rb = recipient_measurement["frames"], edit_measurement["frames"]
    if not (len(ra) == len(rb) == len(recipient_rgb) == len(edit_rgb)):
        raise ValueError("Frame counts differ")
    refbox = _candidate(source, "red")[0] or _candidate(source, "blue")[0]
    if refbox is None:
        raise ValueError("Invalid source box")
    out = []
    origin = None
    for i, (a, b) in enumerate(zip(ra, rb, strict=True)):
        row = dict(frame=i, paired=False)
        if not a["valid"] or not b["valid"]:
            out.append(row)
            continue
        if origin is None:
            origin = np.array(b["table_xy"]) - a["table_xy"]
        delta = np.array(b["table_xy"]) - a["table_xy"]
        row.update(
            table_center_delta=delta.tolist(),
            relative_motion_delta=(delta - origin).tolist(),
        )
        ia, sa = _registered(_image(recipient_rgb[i]), a["box"], a["table_matrix"])
        ib, sb = _registered(_image(edit_rgb[i]), b["box"], b["table_matrix"])
        keep = sa & sb & _mask_box(refbox).astype(bool)
        if keep.mean() < 0.25:
            out.append(row)
            continue
        ca = _canonical(recipient_rgb[i], a["box"], refbox)
        cb = _canonical(edit_rgb[i], b["box"], refbox)
        diff = np.abs(ia.astype(float) - ib.astype(float))[keep]
        ga, gb = (cv2.cvtColor(c, cv2.COLOR_RGB2GRAY).astype(float) for c in (ca, cb))
        paint = (FRONT_MASK | TOP_MASK) & ~cv2.dilate(
            (_white(ca) | _white(cb)).astype(np.uint8), np.ones((5, 5), np.uint8)
        ).astype(bool)
        light_delta = {}
        for name, region in (("front", FRONT_MASK), ("top", TOP_MASK)):
            m = paint & region
            light_delta[name] = (
                float(np.median(gb[m]) - np.median(ga[m])) if m.any() else None
            )
        near = keep & _near_mask(refbox)
        if near.any():
            g1, g2 = (
                cv2.cvtColor(c, cv2.COLOR_RGB2GRAY).astype(float) for c in (ia, ib)
            )
            light_delta["near_background"] = float(np.median(g2[near] - g1[near]))
        else:
            light_delta["near_background"] = None
        row.update(
            paired=True,
            table_support=float(keep.mean()),
            table_mae=float(diff.mean()),
            table_fraction_over_10=float((diff.mean(axis=1) > 10).mean()),
            paint_rgb_mae=float(
                np.abs(ca.astype(float) - cb.astype(float))[paint].mean()
            )
            if paint.any()
            else None,
            light_delta=light_delta,
        )
        out.append(row)
    return dict(frames=out, paired_frames=sum(r["paired"] for r in out))
