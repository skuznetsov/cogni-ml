"""Cross-color transfer of a paired direction contrast after visual block 39.

Fit the uncentered channel basis only on other seeds of the unmarked scene.
At inference keep every time and space index, the target's T0 cache and text.
The opposite red command is a diagnostic only, never an input to the edits.
"""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import hy_box_i2v as model
from hy_box_motion_trace import baseline, save_state
from hy_box_motion_transfer import projection, suffix

BLOCK = 39
RANK = 128
CHANNELS = 2048
SHAPE = (1, int(np.prod(model.GRID)), CHANNELS)
RECIPIENT = {9017: "left", 35161: "right", 52489: "right"}
EDITS = ("full39", "delta", "projected")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def read_state(folder, expected, step=1):
    words = np.load(folder / f"s{step}-b{BLOCK}.npy", allow_pickle=False)
    if (
        words.dtype != np.int16
        or words.shape != SHAPE
        or model.digest(words.tobytes()) != expected
    ):
        raise ValueError(f"Wrong block 39 state in {folder}")
    result = torch.from_numpy(words).view(torch.bfloat16).float().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite state")
    return result


def train_gram(original, traces, seed):
    dest = traces / f"seed{seed}"
    run = read(dest / "run.json")
    if seed != run["seed"]:
        raise ValueError("Trace seed mismatch")
    previous = baseline(original, run)
    states, hashes = {}, {}
    for arm in ("left", "right"):
        folder = dest / arm
        with np.load(folder / "step1.npz", allow_pickle=False) as trace:
            sha = str(trace["sha256"])
            hashes[arm] = json.loads(str(trace["states"]))[str(BLOCK)]
        if not all(
            r["arms"][arm]["steps"][0]["sha256"] == sha for r in (previous, run)
        ):
            raise ValueError("Unpaired first step")
        states[arm] = read_state(folder, hashes[arm])[0]
    delta = states["right"] - states["left"]
    return delta.T @ delta, hashes


def split(seed):
    if seed not in model.SEEDS:
        raise ValueError("Unknown evaluation seed")
    return tuple(x for x in model.SEEDS if x != seed)


def fit(gram, rank):
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or not 0 < rank < len(gram):
        raise ValueError("Invalid Gram or rank")
    if not np.isfinite(gram).all() or not np.allclose(gram, gram.T, atol=1e-5):
        raise ValueError("Expected a finite symmetric Gram")
    values, vectors = np.linalg.eigh(gram)
    if values[-rank] <= 0 or values[0] < -1e-5 * values[-1]:
        raise ValueError("Insufficient or invalid contrast")
    return np.ascontiguousarray(vectors[:, -rank:][:, ::-1]), float(
        values[-rank:].sum() / values.sum()
    )


def prepare_bases(root, original, traces):
    folder = root / "bases"
    folder.mkdir()
    grams = {s: train_gram(original, traces, s) for s in model.SEEDS}
    for seed in model.SEEDS:
        train = split(seed)
        u, retained = fit(sum(grams[s][0] for s in train), RANK)
        evaluation = grams[seed][0]
        metrics = dict(
            seed=seed,
            training={s: grams[s][1] for s in train},
            block=BLOCK,
            train_retained=retained,
            rank=RANK,
            sha256=model.digest(u.tobytes()),
            held_out_retained=float(
                ((evaluation @ u) * u).sum() / np.trace(evaluation)
            ),
        )
        np.save(folder / f"{seed}.npy", u, allow_pickle=False)
        write(folder / f"{seed}.json", metrics)
        print("basis", metrics, flush=True)


def load_basis(root, seed):
    record = read(root / f"bases/{seed}.json")
    u = np.load(root / f"bases/{seed}.npy", allow_pickle=False)
    if (
        record["seed"] != seed
        or record["block"] != BLOCK
        or record["rank"] != RANK
        or set(record["training"]) != {str(s) for s in split(seed)}
        or u.shape != (CHANNELS, RANK)
        or u.dtype != np.float32
        or model.digest(u.tobytes()) != record["sha256"]
        or not np.allclose(u.T @ u, np.eye(RANK), atol=1e-5)
    ):
        raise ValueError("Invalid or contaminated basis")
    return u, record


def energy(x):
    return float(np.square(x).sum(dtype=np.float64))


def subspace(delta, basis):
    if delta.shape[-1] != basis.shape[0] or basis.ndim != 2:
        raise ValueError("Wrong channel count")
    return (delta @ basis) @ basis.T


def controls(delta, u):
    """A random control with the same rank and pre-rounding global norm."""
    random = np.random.default_rng(3901).standard_normal(u.shape, dtype=np.float32)
    v = np.linalg.qr(random, mode="reduced")[0]
    selected = subspace(delta, u)
    other = subspace(delta, v)
    if not 0 < min(energy(selected), energy(other)) or not np.isfinite(delta).all():
        raise ValueError("Degenerate contrast")
    return selected, other * np.float32(np.sqrt(energy(selected) / energy(other)))


def directions(seed):
    target = RECIPIENT[seed]
    return target, "right" if target == "left" else "left"


def match(blue, red):
    for key in (
        "seed",
        "noise",
        "sigmas",
        "cache_sigma",
        "torch",
        "first_action",
        "changed_token",
        "full_segment_attention",
    ):
        if blue[key] != red[key]:
            raise ValueError(f"Mismatched pair: {key}")
    if blue["history"] == red["history"] or blue["source"] == red["source"]:
        raise ValueError("Expected two different input images")


class Transfer:
    def __init__(self, root, color):
        self.root, self.color = root, color

    def start(self, seed, dest, receipt):
        self.dest, self.seed = dest, seed
        self.target, self.opposite = directions(seed)
        self.states, self.velocities, self.patched = {}, {}, {}
        self.stats = {}
        if self.color == "blue":
            return {"donor": self.opposite}
        blue = self.root / "blue" / f"seed{seed}"
        run = read(blue / "run.json")
        match(run, receipt)
        meta = read(blue / "probe.json")
        if meta["captions"] != {"anchor": self.target, "donor": self.opposite}:
            raise ValueError("Donor contrast direction changed")

        def load(arm):
            return read_state(blue / arm, meta["states"][arm])

        self.donor = load("donor")
        self.anchor = load("anchor")
        self.delta = self.donor - self.anchor
        self.u, record = load_basis(self.root, seed)
        self.selected, self.random = controls(self.delta, self.u)
        self.stats = dict(
            basis=record, blue_retained=energy(self.selected) / energy(self.delta)
        )
        return dict.fromkeys(("recipient", *EDITS), self.target)

    def prepare(self, forward, captions, initial):
        # A second T1 read uses the exact same noise and the same color's T0.
        self.step = 1
        if self.color == "blue":
            self.name = "anchor"
            forward(initial.clone(), captions[self.target], 1.0, False)
        else:
            self.name = "oracle"
            self.velocities["oracle"] = (
                forward(initial.clone(), captions[self.opposite], 1.0, False)
                .cpu()
                .numpy()
            )

    def begin(self, name, step, x, sigma):
        self.name, self.step = name, step

    def before(self, block):
        pass

    def after(self, i, img, vec, head, txt, advance):
        if self.step != 1 or i != BLOCK:
            return img
        if tuple(img.shape) != SHAPE or img.dtype != torch.bfloat16:
            raise ValueError("Unexpected visual representation")
        if self.name in EDITS:
            if model.tensor_hash(img) != self.recipient_hash:
                raise ValueError("Recipient changed before the splice")
            return self.patched[self.name].to(img.device)
        folder = self.dest / self.name
        folder.mkdir()
        self.states[self.name] = save_state(folder, 1, i, img)
        if self.name != "recipient":
            return img
        self.recipient_hash = model.tensor_hash(img)
        r = img.float().cpu().numpy()
        appearance = self.anchor - r
        self.stats["same_command_color_and_mark_retained"] = energy(
            subspace(appearance, self.u)
        ) / energy(appearance)
        for name, value in (
            ("full39", self.donor),
            ("delta", r + self.delta),
            ("projected", r + self.selected),
            ("random", r + self.random),
        ):
            patch = torch.from_numpy(value).to(torch.bfloat16)
            self.patched[name] = patch
            self.stats[name] = dict(
                injected_sha256=model.tensor_hash(patch),
                effective_delta_norm=energy(patch.float().numpy() - r) ** 0.5,
            )
        # The null replay and random basis see the identical live recipient text.
        for name, value in (
            ("null", img),
            ("random", self.patched["random"].to(img.device)),
        ):
            self.velocities[name] = (
                head(suffix(i, value, txt, advance), vec).float().cpu().numpy()
            )
        return img

    def end(self, velocity, digest):
        if self.step == 1:
            self.velocities[self.name] = velocity.cpu().numpy()
        if self.step != 8:
            return
        if self.color == "blue":
            data = dict(
                captions={"anchor": self.target, "donor": self.opposite},
                states=self.states,
            )
        elif self.name == EDITS[-1]:
            r = self.velocities["recipient"]
            if not np.array_equal(r, self.velocities["null"]):
                raise ValueError("Unmodified suffix did not reproduce the first step")
            for name in (*EDITS, "random"):
                self.stats[name]["velocity_vs_red_opposite"] = projection(
                    r, self.velocities["oracle"], self.velocities[name]
                )
            data = dict(
                captions={"recipient": self.target, "oracle": self.opposite},
                states=self.states,
                diagnostic=self.stats,
            )
        else:
            return
        write(self.dest / "probe.json", data)
        print(self.seed, data, flush=True)


def publish(root, seed):
    dest = root / f"seed{seed}"
    dest.mkdir()
    for color in ("blue", "red"):
        path = root / color / dest.name
        publish_run(path, dest, seed, color)


def publish_run(path, dest, seed, color, *, injections=None, third_strengths=None):
    run = read(path / "run.json")
    if run["seed"] != seed:
        raise ValueError("Unexpected seed")
    for op, arm in run["arms"].items():
        source = path / f"{op}.npy"
        if (
            arm["noise"] != run["noise"]
            or len(arm["steps"]) != 8
            or arm["sha256"] != arm["steps"][-1]["sha256"]
            or model.digest(np.load(source, allow_pickle=False).tobytes())
            != arm["sha256"]
        ):
            raise ValueError("Invalid case")
        case = dest / op
        case.mkdir()
        (case / "sample.npy").hardlink_to(source)
        metadata = {}
        command = directions(seed)[color == "blue"]
        if injections is not None:
            commands = model.caption_schedule(arm["commands"], len(arm["steps"]))
            command = commands[0]
            metadata.update(commands=commands, injections=injections[op])
        if third_strengths is not None:
            metadata["third_strength"] = third_strengths[op]
        write(
            case / "case.json",
            dict(
                seed=seed,
                op=op,
                reference=color,
                source=run["source"],
                history=run["history"],
                noise=run["noise"],
                sha256=arm["sha256"],
                command=command,
                **metadata,
            ),
        )


def run(root, seeds):
    prompts = (
        Path(__file__).resolve().parents[1] / "spec/fixtures/hy_box_i2v/marked.json"
    )
    for color in ("blue", "red"):
        if read(root / color / "prompts.json") != read(prompts):
            raise ValueError("Use the same color-neutral prompts in both arms")
    for key in ("reference", "left", "right", "head"):
        if (root / "blue" / f"{key}.text.npy").read_bytes() != (
            root / "red" / f"{key}.text.npy"
        ).read_bytes():
            raise ValueError("Unmatched text conditioning")
    for seed in seeds:
        load_basis(root, seed)
    for color in ("blue", "red"):
        model.run(root / color, seeds, probe=Transfer(root, color))
        gc.collect()
        torch.mps.empty_cache()
    for seed in seeds:
        publish(root, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fit", nargs=2, type=Path, metavar=("UNMARKED", "TRACES"))
    p.add_argument(
        "--seeds", nargs="+", type=int, choices=model.SEEDS, default=model.SEEDS
    )
    args = p.parse_args()
    if args.fit:
        prepare_bases(args.root, *args.fit)
    else:
        run(args.root, args.seeds)
