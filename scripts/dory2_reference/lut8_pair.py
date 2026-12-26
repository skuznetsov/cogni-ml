"""Validate and encode joint FFN choices without mutating the base GGUF."""
from hashlib import sha256

import numpy as np

from lut8_down import decode
from lut8_joint import refine
from lut8_select import decision, gate_scores, score_cases


STRIDE = {"Q4_K": 144, "Q6_K": 210}


def down_layout(layout, size):
    return projection_layout(layout, size, "down")


def projection_layout(layout, size, projection):
    if projection not in ("up", "down"):
        raise ValueError("unknown FFN projection")
    expected = sorted({p for p, _ in layout["visits"]})
    tensors = layout[projection]
    if [d["physical"] for d in tensors] != expected:
        raise ValueError(f"missing, duplicate or unexpected FFN {projection} descriptor")
    end = 0
    for d in sorted(tensors, key=lambda t: t["offset"]):
        offset, n = d["offset"], d["bytes"]
        if (type(offset) is not int or type(n) is not int or offset < end
                or (projection == "up" and d["kind"] != "Q4_K")
                or d["kind"] not in STRIDE or n != 3072*48*STRIDE[d["kind"]]
                or offset + n > size):
            raise ValueError(f"invalid native FFN {projection} extent")
        end = offset + n
    return {d["physical"]: d for d in tensors}


def encode_delta(old, new, kind):
    stride = STRIDE[kind]
    if len(old) != len(new) or not old or len(old) % stride:
        raise ValueError("inconsistent native down buffers")
    src, dst = (np.frombuffer(b, dtype="u1") for b in (old, new))
    indices = np.flatnonzero(src != dst)
    within = indices % stride
    if (within < 16 if stride == 144 else within >= 192).any():
        raise ValueError("down update changed native block headers")
    delta = np.empty(len(indices), dtype=[("offset", "<u4"), ("value", "u1")])
    delta["offset"], delta["value"] = indices, dst[indices]
    return delta.tobytes()


def select_pair(seed, joint, expected):
    def accepted(scores):
        return (set(scores) == set(expected["select"] + expected["audit"])
                and all(gate_scores({k: scores[k] for k in keys}, keys)["accepted"]
                        for keys in expected.values()))
    use_seed = accepted(seed)
    if accepted(joint):
        if not use_seed:
            return "joint"
        # A deployable up-only alternative is a second mandatory control.
        versus_seed = {k: dict(base_relative_l2=seed[k]["lut_relative_l2"],
                               lut_relative_l2=v["lut_relative_l2"]) for k, v in joint.items()}
        if accepted(versus_seed):
            return "joint"
    return "up" if use_seed else "native"


def paired_candidate(weights, train, source, cases, expected, up_seed, seed_scores, record, *, pool=False):
    up, base, down, native = weights
    raw, kind = source
    if not np.array_equal(decode(raw, kind, native.shape), native):
        raise ValueError("native GGUF bytes disagree with Crystal reconstruction")
    joint_up, joint_down, evidence = refine(up, down, native, train, up_seed, raw, kind, pool=pool)
    delta = encode_delta(raw, joint_down, kind)
    scores = score_cases(cases, up_bf=up, down_bf=down, up_q4=base, down_q4=native,
                         up_lut=joint_up, down_lut=decode(joint_down, kind, native.shape))
    choice = select_pair(seed_scores, scores, expected) if delta else (
        "up" if record["format"] == "lut8" else "native")
    joint = decision(scores, expected)
    joint.update(fit=evidence, edited_bytes=len(delta)//5, sha256=sha256(joint_up).hexdigest(),
                 down_sha256=sha256(joint_down).hexdigest())
    result = dict(record, choice=choice, kind=kind, joint=joint,
                  seed={k: record[k] for k in ("select", "audit", "format", "sha256")})
    if choice == "joint":
        result.update({k: joint[k] for k in ("select", "audit", "format", "sha256", "down_sha256")})
        return result, (joint_up, STRIDE[kind], delta)
    result["down_sha256"] = sha256(raw).hexdigest()
    return result, (up_seed, 0, b"")
