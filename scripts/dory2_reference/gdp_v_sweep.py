"""Run isolated GDP V trials after three fresh idle GPU samples.

Run one full-graph configuration per process through run_safe.sh.
The audit runs after selection is frozen.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

import bench_prefill

import gdp_v_mix as mix
import gdp_v_policy as policy
from gdp_v_policy import require


def wait_for_gpu(log):
    start = time.monotonic()
    streak = []
    while time.monotonic() - start < 300:
        pct = bench_prefill.gpu_utilization()
        if pct is None or pct > 10:
            streak.clear()
        else:
            streak.append(pct)
            if len(streak) == 3:
                print("idle samples:", streak, "wait:", round(time.monotonic() - start, 2),
                      file=log, flush=True)
                return
        time.sleep(.15)
    raise ValueError("no fresh idle GPU samples within 300 seconds")


def prompt_digest(path):
    ids = [int(x) for x in re.split(r"[\s,]+", path.read_text().strip())]
    require(1 <= len(ids) <= 448 and all(0 <= x < 131072 for x in ids), "invalid prompt")
    return hashlib.sha256(policy.canonical(ids)).hexdigest()


def reduce_run(text, mode, names, selected, expected_rows=None):
    """Check the measured layout and compare like-for-like BF16 continuations."""
    q4 = ",".join(map(str, sorted(selected)))
    q6 = ",".join(str(i) for i in mix.PHYSICAL if i not in selected)
    expected = f"gdp_v_q4={q4} gdp_v_q6={q6} visits=34 eligible_visits=17"
    lines = text.splitlines()
    require([s for s in lines if s.startswith("gdp_v_q4=")] == [expected], "wrong GDP V layout")
    require((mode == "variant") == bool(selected), "overlay mode mismatch")
    rows, hits, weighted = [], 0, []
    for line in lines:
        if not line.startswith("mode="):
            continue
        parts = line.split()
        row = dict(p.split("=", 1) for p in parts)
        policy.keys(row, ("mode", "prompt", "rows", "retained", "mean_kl", "rms"), "score")
        require(len(parts) == len(row) and len(rows) < len(names) and
                row["mode"] == mode and row["prompt"] == names[len(rows)], "wrong prompt or mode")
        n, r = int(row["rows"]), int(row["retained"])
        kl, rms = float(row["mean_kl"]), float(row["rms"])
        require(0 <= r <= n <= 64 and n > 0 and
                all(math.isfinite(x) and x >= 0 for x in (kl, rms)), "invalid score")
        rows.append(n)
        hits += r
        weighted.append(n * kl)
    require(rows and len(rows) == len(names) and (expected_rows is None or rows == expected_rows),
            "missing prompts or different row counts")
    return rows, dict(kl=math.fsum(weighted) / sum(rows), top1=hits / sum(rows))


def audit_result(selection, scores):
    # No second choice after the audit. Keep the native policy on any tie.
    pid = selection["policy"]["id"] if selection["policy"] else selection["format"]
    candidate = scores[pid]
    native = scores["native"]
    improved = candidate["kl"] < native["kl"] and candidate["top1"] > native["top1"]
    return dict(version=1, evaluated=pid, quality_pass=improved,
                quality_choice=pid if improved else "native", scores=scores)


def search(args):
    root = args.output
    banks = [("plain", args.plain), ("fit", args.fit)]
    splits = [args.probe, args.choice, args.audit]
    paths = sum(splits, [])
    hashes = [prompt_digest(p) for p in paths]
    require(len(set(hashes)) == len(paths), "duplicate probe, selection or audit prompt")
    require(len({p.name for p in paths}) == len(paths) and
            all(not re.search(r"[\s=]", p.name) for p in paths), "ambiguous prompt basename")
    for p, digest in zip(paths, hashes):
        with (args.refs / (p.name + ".bfrows")).open("rb") as f:
            require(f.readline(66) == (digest + "\n").encode(), "wrong BF16 reference")
    layers = [dict(physical_id=i, visits=[v for j, v in mix.VISITS if j == i],
                   q6_bytes=mix.Q6_BYTES, q4_bytes=mix.Q4_BYTES) for i in mix.PHYSICAL]

    def identities():
        return {label: hashlib.sha256((bank / "manifest.json").read_bytes()).hexdigest()
                for label, bank in banks}

    bank_ids = identities()
    for _, bank in banks:
        policy.check_manifest(bank / "manifest.json", {l["physical_id"]: l for l in layers})
    root.mkdir(mode=0o700)
    for d in ("singles", "joint"):
        (root / d).mkdir()

    def save(name, data):
        with (root / name).open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")

    save("banks.json", bank_ids)

    def measure(batch, prompts, trials):
        keys = [p.name for p in prompts]
        counts = None
        scores = {"prompt_sha256": [prompt_digest(p) for p in prompts]}
        for label, choices in [("base", {}), ("six", {}), *trials]:
            mode = "variant" if choices else label
            cmd = [bench_prefill.ROOT / "scripts/run_safe.sh", args.screen, "1200", "16384",
                   mode, args.refs, str(args.rows)]
            if mode != "base":
                cmd.append(args.six)
            if choices:
                out = root / ("singles" if batch == "probe" else "joint") / label
                groups = [(v, [i for i in choices if choices[i] == v]) for v in sorted(set(choices.values()))]
                if batch != "audit":
                    mix.materialize(banks, groups, out)
                cmd.append(out)
            log = root / f"{batch}-{label}.log"
            with log.open("x") as f:
                wait_for_gpu(f)
                subprocess.run([*cmd, *prompts], stdout=f, stderr=subprocess.STDOUT, check=True)
            counts, score = reduce_run(log.read_text(), mode, keys, choices, counts)
            require(max(counts) <= args.rows, "row limit exceeded")
            scores["native" if label == "base" else label] = score
        require(identities() == bank_ids and [prompt_digest(p) for p in paths] == hashes,
                "bank manifests or prompts changed during search")
        scores["rows"] = sum(counts)
        return scores

    singles = [(f"{v}-{i}", {i: v}) for i in mix.PHYSICAL for v in policy.VARIANTS]
    probe = measure("probe", args.probe, singles)
    probe["singles"] = {str(i): {v: probe.pop(f"{v}-{i}") for v in policy.VARIANTS} for i in mix.PHYSICAL}
    doc = dict(version=1, layers=layers, scores=dict(probe=probe))
    save("input.json", doc)
    shortlist = policy.shortlist(doc)
    save("shortlist.json", shortlist)
    trials = [(p["id"], {c["physical_id"]: c["variant"] for c in p["choices"]})
              for p in shortlist["policies"]]
    joint = measure("choice", args.choice, trials)
    joint["policies"] = {pid: joint.pop(pid) for pid, _ in trials}
    measured = dict(version=1, scores=joint)
    save("joint.json", measured)
    selection = policy.select(doc, measured, allow_six=True)
    save("selection.json", selection)
    frozen = selection["policy"]
    trial = [(pid, c) for pid, c in trials if frozen and pid == frozen["id"]]
    audit = audit_result(selection, measure("audit", args.audit, trial))
    save("audit.json", audit)
    print("evaluated", audit["evaluated"], "quality choice", audit["quality_choice"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("screen", "refs", "six", "plain", "fit", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    for flag in ("probe", "choice", "audit"):
        parser.add_argument("--" + flag, nargs="+", required=True, type=Path)
    parser.add_argument("--rows", type=int, choices=range(1, 65), default=64)
    try:
        search(parser.parse_args())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
