"""Replay the unsplit, center-matched attached Qwen control at the split dose."""

import argparse
from pathlib import Path

import numpy as np

from scene_pivot_intervention import contrast
from scene_pivot_layers import project, propagation, response, swap_metrics
from scene_pivot_restore import KIND, LAYER, SLOT, score
from scene_pivot_split_audit import check_patch, same_bytes
from scene_pivot_trace import (
    PAIRS,
    SIGNS,
    SUPPORTS,
    activations,
    balanced_transplant,
    center_rows,
    fields,
    forward,
    job,
    name,
    read,
    save,
)


def run(base, previous, archive, root):
    baseline = score(base, previous, archive)
    q = archive / KIND
    old = read(q / "trace/hashes.json")
    cases = read(q / "profiles.json")["arms"]["real"]
    targets = read(root / "qwen-targets.json")["targets"]["attn"]
    work = root / "dose"
    ref, moved = work / "trace", work / "patch"
    ref.mkdir(parents=True)
    moved.mkdir()
    runner = root / "qwen-probe"
    first = q / "trace/real-016-near-plus.sample"
    originals = [job(ref, "warmup", first)]
    patches = [job(moved, "warmup", first)]
    hashes = read(previous / KIND / "fields.json")
    stimuli = {}
    for i in PAIRS:
        _, _, _, templates, _, mask, _ = fields(base, previous / KIND, KIND, i, hashes)
        rows = center_rows(mask)
        stimuli[i] = templates, mask, rows
        for v in SUPPORTS:
            for s in SIGNS:
                stem = name("real", i, v, s)
                originals.append(
                    job(
                        ref,
                        stem,
                        q / "trace" / (stem + ".sample"),
                        rows=rows,
                        trace=str(ref / (stem + ".trace")),
                    )
                )
    forward(base, ref, KIND, runner, originals)
    fresh = read(ref / "hashes.json")
    if any(fresh[j["id"]] != old[j["id"]] for j in originals[1:]):
        raise ValueError("Changed original input, output or branch trace")

    def branch(i, v):
        return np.stack(
            [
                activations(
                    ref / (name("real", i, v, s) + ".trace"), KIND, stimuli[i][2]
                )[SLOT]
                for s in SIGNS
            ]
        )

    for i in PAIRS:
        for v, other in zip(SUPPORTS, reversed(SUPPORTS)):
            transplant = balanced_transplant(
                branch(i, v), branch(i, other), targets[str(i)]
            )
            for s, values in zip(SIGNS, transplant):
                original = name("real", i, v, s)
                stem = "attn-" + original
                path = moved / (stem + ".patch")
                values.tofile(path)
                patches.append(
                    job(
                        moved,
                        stem,
                        ref / (original + ".sample"),
                        branch="attn",
                        layer=LAYER,
                        rows=stimuli[i][2],
                        patch=str(path),
                        trace=str(moved / (stem + ".trace")),
                    )
                )
    forward(base, moved, KIND, runner, patches)
    expected_ids = ["attn-" + j["id"] for j in originals[1:]]
    project(moved, KIND, root / "qwen-lens", expected_ids=expected_ids)
    before, after, finals, errors, norm_errors = [], [], [], [], []
    idx = 2 * LAYER + 1
    for i, case in zip(PAIRS, cases, strict=True):
        templates, mask, rows = stimuli[i]
        if case["pair"] != i:
            raise ValueError("Mismatched reference")
        before.append([v["gaps"][idx] for v in case["views"]])
        immediate = []
        for v, other in zip(SUPPORTS, reversed(SUPPORTS)):
            inserted = []
            for s in SIGNS:
                original = name("real", i, v, s)
                stem = "attn-" + original
                a = activations(ref / (original + ".trace"), KIND, rows)
                b = activations(moved / (stem + ".trace"), KIND, rows)
                if (
                    not same_bytes(a[:SLOT], b[:SLOT])
                    or b[SLOT].tobytes() != (moved / (stem + ".patch")).read_bytes()
                    or same_bytes(a[SLOT + 1], b[SLOT + 1])
                ):
                    raise ValueError("Dose control changed outside its intended site")
                inserted.append(b[SLOT].copy())
            norm_errors.append(
                check_patch(
                    branch(i, v), branch(i, other), np.stack(inserted), targets[str(i)]
                )
            )
            trajectory, error = propagation(
                moved,
                KIND,
                "attn",
                "real",
                i,
                mask,
                templates,
                v,
                response(ref, KIND, "real", i, v),
            )
            immediate.append(trajectory[idx])
            errors.append(error)
        after.append(immediate)
        finals.append(
            contrast(
                [response(moved, KIND, "real", i, v, "attn-") for v in SUPPORTS],
                templates,
                mask,
            )
        )
    report = dict(
        baseline=baseline,
        targets=targets,
        max_norm_error=max(norm_errors),
        max_projection_error=max(errors),
        replayed=len(expected_ids),
        pre=before,
        post=after,
        final_gaps=finals,
        immediate=swap_metrics(before, after),
        final=swap_metrics([c["final"] for c in cases], finals),
    )
    save(work / "scores.json", report)
    print("Qwen A21 unsplit at matched dose", report["immediate"], report["final"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "previous", "archive", "root"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(*(p.resolve() for p in (args.base, args.previous, args.archive, args.root)))
