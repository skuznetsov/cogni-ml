"""Select GDP V Q4 overlays using probe marginals and independent joint scores.

The probe is used only to build a deterministic shortlist. The selection
partition scores every shortlisted full graph. Audit data is deliberately
not accepted. Unlisted physical layers retain their original Q6_K weights.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

VARIANTS = ("plain", "fit")
Q6_BYTES = 23224320
Q4_BYTES = 15925248
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
BEAM = 64
MAX_POLICIES = 12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(obj, expected, label):
    require(isinstance(obj, dict) and set(obj) == set(expected), f"invalid {label} fields")


def integer(value, label):
    require(type(value) is int and value >= 0, f"invalid {label}")
    return value


def digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def read_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            require(key not in obj, f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def invalid(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=invalid)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def metric(value):
    keys(value, ("kl", "top1"), "metric")
    kl, top = value["kl"], value["top1"]
    require(all(type(v) in (int, float) and math.isfinite(v) for v in (kl, top))
            and kl >= 0 and 0 <= top <= 1, "invalid KL or top1")
    return float(kl), float(top)


def partition(value, with_singles):
    fields = ("prompt_sha256", "rows", "six", "native") + (("singles",) if with_singles else ("policies",))
    keys(value, fields, "partition")
    hashes = value["prompt_sha256"]
    require(isinstance(hashes, list) and hashes and all(digest(h) for h in hashes)
            and len(set(hashes)) == len(hashes), "invalid prompt hashes")
    require(integer(value["rows"], "rows") > 0, "empty partition")
    return metric(value["six"]), metric(value["native"])


def validate_input(doc):
    keys(doc, ("version", "layers", "scores"), "input")
    require(type(doc["version"]) is int and doc["version"] == 1, "unsupported input version")
    require(isinstance(doc["layers"], list) and doc["layers"], "empty layers")
    layers, visits = {}, set()
    for layer in doc["layers"]:
        keys(layer, ("physical_id", "visits", "q6_bytes", "q4_bytes"), "layer")
        i = integer(layer["physical_id"], "physical id")
        v = layer["visits"]
        require(i not in layers and isinstance(v, list) and len(v) in (1, 2)
                and all(type(x) is int and x >= 0 for x in v)
                and v == sorted(set(v)) and not visits.intersection(v), "invalid layer visits")
        require(type(layer["q6_bytes"]) is int and layer["q6_bytes"] == Q6_BYTES
                and type(layer["q4_bytes"]) is int and layer["q4_bytes"] == Q4_BYTES,
                "invalid GDP V byte counts")
        visits.update(v)
        layers[i] = layer
    keys(doc["scores"], ("probe",), "scores")
    probe = doc["scores"]["probe"]
    six, native = partition(probe, True)
    singles = probe["singles"]
    require(isinstance(singles, dict) and set(singles) == {str(i) for i in layers},
            "single-layer coverage mismatch")
    for value in singles.values():
        keys(value, VARIANTS, "single-layer variants")
        for v in value.values():
            metric(v)
    return dict(sorted(layers.items())), six, native, singles


def check_manifest(path, layers):
    """Check the complete pack manifest against the selection's physical layout."""
    doc = read_json(path)
    keys(doc, ("schema", "version", "loops", "cache_mode", "visits", "tensors"), "manifest")
    require(doc["schema"] == "dory2-gdp-v-q4k-ac" and doc["version"] == 1
            and doc["loops"] == 2 and doc["cache_mode"] == "per_loop", "wrong manifest")
    require(isinstance(doc["tensors"], list), "invalid tensors")
    seen, expected = set(), []
    for t in doc["tensors"]:
        keys(t, ("physical_id", "name", "shape", "visit_count", "source", "payload"), "tensor")
        i = integer(t["physical_id"], "manifest physical id")
        require(i in layers and i not in seen, "unexpected manifest tensor")
        seen.add(i)
        layer = layers[i]
        require(t["name"] == f"blk.{i}.attn_v.weight" and t["shape"] == [3072, 9216]
                and t["visit_count"] == len(layer["visits"]), "wrong tensor layout")
        keys(t["source"], ("type", "nbytes", "sha256"), "source")
        keys(t["payload"], ("file", "type", "nbytes", "sha256"), "payload")
        require(t["source"]["type"] == "Q6_K" and t["source"]["nbytes"] == layer["q6_bytes"]
                and digest(t["source"]["sha256"])
                and t["payload"]["type"] == "Q4_K" and t["payload"]["nbytes"] == layer["q4_bytes"]
                and t["payload"]["file"] == f"{i}.q4" and digest(t["payload"]["sha256"]),
                "wrong tensor encoding")
        expected.extend([i, v] for v in layer["visits"])
    require(seen == set(layers) and doc["visits"] == sorted(expected, key=lambda p: p[1]),
            "manifest visit coverage mismatch")


def shortlist(doc, limit=8):
    require(type(limit) is int and 1 <= limit <= MAX_POLICIES, "invalid shortlist limit")
    layers, six, native, singles = validate_input(doc)
    ids = list(layers)
    # The full input identity binds policy IDs to the observed probe and layout.
    identity = hashlib.sha256(canonical(doc)).hexdigest()
    kl_scale = max([abs(native[0] - six[0]), 1e-12] +
                   [abs(metric(singles[str(i)][v])[0] - six[0]) for i in ids for v in VARIANTS])
    top_scale = max([abs(native[1] - six[1]), 1e-12] +
                    [abs(metric(singles[str(i)][v])[1] - six[1]) for i in ids for v in VARIANTS])
    # A state holds choices, predicted KL/top1, traffic saved, storage saved,
    # and traffic saved on shared layers. Baselines include all Q6 layers.
    initial = ((), six[0], six[1], 0, 0, 0)

    def extend(s, i, variant):
        choices, kl, top, traffic, storage, shared = s
        if variant is None:
            return s
        vkl, vtop = metric(singles[str(i)][variant])
        l = layers[i]
        saved = l["q6_bytes"] - l["q4_bytes"]
        n = len(l["visits"])
        return (choices + ((i, variant),), kl + (vkl - six[0]), top + (vtop - six[1]),
                traffic + saved * n, storage + saved, shared + (saved * n if n == 2 else 0))

    def violation(s):
        return max(0., (s[1] - native[0]) / kl_scale) + max(0., (native[1] - s[2]) / top_scale)

    def rank(s, mode):
        c, kl, top, traffic, _, shared = s
        v = violation(s)
        gate = (v > 0, v)
        if mode == "quality":
            return (kl, -top, -traffic, c)
        if mode == "top1":
            return (-top, kl, -traffic, c)
        if mode == "shared":
            return (*gate, -shared, -traffic, -top, kl, c)
        if mode == "few":
            return (abs(len(c) - min(2, len(ids))), *gate, kl, -top, -traffic, c)
        if mode == "medium":
            return (abs(len(c) - max(1, len(ids) // 2)), *gate, -traffic, -top, kl, c)
        return (*gate, -traffic, -top, kl, c)

    modes = ("traffic", "quality", "shared", "few", "top1", "fit", "plain", "medium")
    pools = {}
    for mode in modes:
        allowed = (mode,) if mode in VARIANTS else VARIANTS
        beam = [initial]
        for i in ids:
            expanded = [extend(s, i, v) for s in beam for v in (None, *allowed)]
            beam = sorted(expanded, key=lambda s: rank(s, mode))[:BEAM]
        min_layers = min(2, len(ids))
        pools[mode] = sorted((s for s in beam if len(s[0]) >= min_layers),
                             key=lambda s: rank(s, mode))

    # Favor genuinely different choices before allowing near duplicates.
    selected, used = [], set()
    def distance(a, b):
        x, y = dict(a), dict(b)
        return sum(x.get(i) != y.get(i) for i in set(x) | set(y))

    for min_distance in (2, 1):
        for mode in modes:
            if len(selected) >= limit:
                break
            for s in pools[mode]:
                c = s[0]
                if c not in used and all(distance(c, old[0]) >= min_distance for old in selected):
                    selected.append(s)
                    used.add(c)
                    break
        if len(selected) >= limit:
            break
    # Limits above the number of modes can draw further distinct candidates.
    for s in pools["traffic"]:
        if len(selected) >= limit:
            break
        if s[0] not in used:
            selected.append(s)
            used.add(s[0])

    policies = []
    for c, kl, top, traffic, storage, _ in selected:
        choices = [dict(physical_id=i, variant=v, visits=layers[i]["visits"]) for i, v in c]
        pid = "p" + hashlib.sha256(canonical([identity, c])).hexdigest()[:16]
        policies.append(dict(id=pid, choices=choices, saved_visit_bytes=traffic,
                             saved_storage_bytes=storage, predicted=dict(kl=kl, top1=top)))
    require(len({p["id"] for p in policies}) == len(policies), "policy ID collision")
    return dict(version=1, policies=policies)


def select(doc, joint, limit=8, allow_six=False):
    candidates = shortlist(doc, limit)["policies"]
    keys(joint, ("version", "scores"), "joint")
    require(type(joint["version"]) is int and joint["version"] == 1, "unsupported joint version")
    scores = joint["scores"]
    six, native = partition(scores, False)
    probe = doc["scores"]["probe"]
    require(not set(scores["prompt_sha256"]).intersection(probe["prompt_sha256"]),
            "probe and selection prompts overlap")
    policies = scores["policies"]
    require(isinstance(policies, dict) and set(policies) == {p["id"] for p in candidates},
            "joint scores do not exactly cover this shortlist")
    # Strict KL improvement and no top1 regression against native are mandatory.
    def passes(m):
        return m[0] < native[0] and m[1] >= native[1]

    checks, accepted = [], []
    for p in candidates:
        m = metric(policies[p["id"]])
        ok = passes(m)
        checks.append(dict(id=p["id"], scores=policies[p["id"]], accepted=ok))
        if ok:
            accepted.append((p, m))
    if accepted:
        p, m = min(accepted, key=lambda x: (-x[0]["saved_visit_bytes"], -x[1][1], x[1][0], x[0]["id"]))
        result = dict(format="overlay", policy=p, scores=dict(kl=m[0], top1=m[1]))
    elif allow_six and passes(six):
        result = dict(format="six", policy=None, scores=scores["six"])
    else:
        result = dict(format="native", policy=None, scores=scores["native"])
    return dict(version=1, **result, native=scores["native"], six=scores["six"], checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("shortlist", "select"):
        p = sub.add_parser(action)
        p.add_argument("input", type=Path)
        if action == "select":
            p.add_argument("joint", type=Path)
            p.add_argument("--allow-six", action="store_true")
        p.add_argument("--limit", type=int, default=8)
        p.add_argument("--manifest", type=Path, help="validate against the complete plain or fit pack manifest")
    args = parser.parse_args()
    try:
        doc = read_json(args.input)
        if args.manifest:
            layers, *_ = validate_input(doc)
            check_manifest(args.manifest, layers)
        if args.action == "shortlist":
            result = shortlist(doc, args.limit)
        else:
            result = select(doc, read_json(args.joint), args.limit, args.allow_six)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
