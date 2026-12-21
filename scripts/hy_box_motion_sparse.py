"""Search within-seed HyNomas image-stream patches on the first Euler step."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace as resize
import json
from pathlib import Path

import numpy as np
import torch

import hy_box_i2v as model
from hy_box_motion_transfer import Transfer, projection, suffix

WINDOW = range(24, 40)
HEADS = 16
TOKENS = int(np.prod(model.GRID))
DISCOVERY = 9017
LIMIT = 0.12


@dataclass(frozen=True)
class Budget:
    heads: int
    ffns: int
    tokens: int

    @property
    def cost(self):
        return (self.heads + HEADS * self.ffns) * self.tokens


def rank(energy):
    values = np.asarray(energy)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid paired contrast")
    return np.argsort(-values.ravel(), kind="stable")


def features(a, b, groups):
    """Squared donor contrast per token and head (or full MLP output)."""
    if a.shape != b.shape or tuple(a.shape) != (1, TOKENS, 2048):
        raise ValueError("Unexpected visual stream")
    return (
        (a.float() - b.float()).view(TOKENS, groups, -1).square().sum(-1).cpu().numpy()
    )


def masks(
    head_order, ffn_order, energy, budget, *, reverse=False, tail=False, fixed=None
):
    """Hold component identities fixed. Re-localize the token support per pair."""
    if not (
        0 <= budget.heads <= len(WINDOW) * HEADS
        and 0 <= budget.ffns <= len(WINDOW)
        and 0 < budget.tokens <= TOKENS
        and budget.cost
    ):
        raise ValueError("Invalid budget")
    active = {}
    importance = np.zeros(TOKENS)
    for kind, order, count, width in (
        ("attn", head_order, budget.heads, HEADS),
        ("ffn", ffn_order, budget.ffns, 1),
    ):
        if sorted(order) != list(range(len(WINDOW) * width)):
            raise ValueError("Invalid rank permutation")
        chosen = (order[::-1] if reverse else order)[:count]
        for index in chosen:
            i, h = divmod(int(index), width)
            key = (WINDOW[i], kind)
            active.setdefault(key, np.zeros(width, dtype=bool))[h] = True
            if fixed is None:
                importance += energy[key][:, h]
    indices = rank(importance) if fixed is None else fixed
    keep = np.zeros(TOKENS, dtype=bool)
    keep[(indices[::-1] if tail else indices)[: budget.tokens]] = True
    return {k: keep[:, None] & v for k, v in active.items()}


def replace(value, donor, mask):
    if (
        value.shape != donor.shape
        or value.shape[0] != 1
        or mask.shape[0] != value.shape[1]
    ):
        raise ValueError("Invalid activation or mask")
    groups = mask.shape[-1]
    return torch.where(
        mask[None, :, :, None],
        donor.unflatten(-1, (groups, -1)),
        value.unflatten(-1, (groups, -1)),
    ).flatten(2)


@contextmanager
def intervene(block, edits):
    """Splice before the attention output projection and before the MLP gate."""
    seen = []

    def transform(kind, x):
        seen.append(kind)
        return replace(x, *edits[kind])

    with ExitStack() as hooks:
        if "attn" in edits:
            hooks.enter_context(
                block.img_attn_proj.register_forward_pre_hook(
                    lambda _, args: (transform("attn", args[0]),)
                )
            )
        if "ffn" in edits:
            hooks.enter_context(
                block.img_mlp.register_forward_hook(
                    lambda _, args, out: transform("ffn", out)
                )
            )
        yield
    if sorted(seen) != sorted(edits):
        raise ValueError("Missing or duplicate patched activation")


def choose(results):
    eligible = [r for r in results if r["distance_to_donor"] <= LIMIT]
    if not eligible:
        raise ValueError("No passing discovery budget")
    return min(
        eligible, key=lambda r: (Budget(**r["budget"]).cost, r["distance_to_donor"])
    )


class Search(Transfer):
    def __init__(self, root, traces):
        super().__init__(root, traces)
        self.selected = None

    def start(self, seed, dest, receipt):
        super().start(seed, dest, receipt)
        self.arm = "left" if seed == DISCOVERY else "right"
        self.other = "right" if self.arm == "left" else "left"
        self.donor, self.energy, self.blocks, self.states = {}, {}, {}, {}
        self.trials = []
        self.targets = {}
        self.wider = None
        return {"sparse": self.arm, "full39": self.arm}

    def prepare(self, forward, captions, initial):
        self.initial = initial.float()
        self.a, self.b = [
            self.records[self.seed, arm][1] for arm in (self.arm, self.other)
        ]
        for arm, expected in [(self.other, self.b), (self.arm, self.a)]:
            self.mode, self.index = arm, 0
            v = forward(initial.clone(), captions[arm], 1.0, False)
            if self.index != 54 or not np.array_equal(self.clean(v), expected):
                raise ValueError("Paired first-step trace mismatch")
        if (
            len(self.donor) != 2 * len(WINDOW)
            or self.donor.keys() != self.energy.keys()
        ):
            raise ValueError("Incomplete component capture")
        self.mode = "live"
        if self.seed == DISCOVERY:
            self.head_order, self.ffn_order = [
                rank(np.stack([self.energy[i, kind].sum(0) for i in WINDOW])).tolist()
                for kind in ("attn", "ffn")
            ]
        self.search()
        self.save()
        self.states.clear()
        self.advance = None

    def clean(self, velocity):
        return (self.initial - velocity.float()).reshape(model.SHAPE).cpu().numpy()

    def capture(self, i, kind, value):
        key = (i, kind)
        if self.mode == self.other:
            self.donor[key] = value.detach().clone()
        else:
            self.energy[key] = features(
                value, self.donor[key], HEADS if kind == "attn" else 1
            )

    def before(self, block):
        i = self.index
        self.index += 1
        if i not in WINDOW:
            return
        self.blocks[i] = block
        if self.mode == "live":
            return
        self.hooks = (
            block.img_attn_proj.register_forward_pre_hook(
                lambda _, args: self.capture(i, "attn", args[0])
            ),
            block.img_mlp.register_forward_hook(
                lambda _, args, out: self.capture(i, "ffn", out)
            ),
        )

    def after(self, i, img, vec, head, txt, advance):
        if self.mode == "live":
            if self.step == 1 and i == 53:
                if not torch.equal(img, self.state(self.seed, self.arm, i, img)):
                    raise ValueError("Divergent first-step recipient")
                return self.targets[self.name]
            return img
        if i in WINDOW:
            for hook in self.hooks:
                hook.remove()
        if self.mode == self.arm and (i in WINDOW or i == 23):
            self.states[i] = (img, txt)
            self.advance, self.head, self.vec = advance, head, vec
        return img

    def begin(self, name, step, x, sigma):
        self.name, self.step, self.index = name, step, 0

    def end(self, velocity, digest):
        if self.step == 1 and not np.array_equal(
            self.clean(velocity), self.expected[self.name]
        ):
            raise ValueError("Patched velocity did not reach the sampler")

    def spec(self, budget, **kwargs):
        return masks(self.head_order, self.ffn_order, self.energy, budget, **kwargs)

    def evaluate(self, name, budget=None, **kwargs):
        if name == "full39":
            img, txt = self.states[39]
            out = suffix(
                39, self.state(self.seed, self.other, 39, img), txt, self.advance
            )
        else:
            edits = {}
            spec = self.spec(budget, **kwargs)
            for (i, kind), mask in spec.items():
                donor = self.donor[i, kind]
                edits.setdefault(i, {})[kind] = (
                    donor,
                    torch.from_numpy(mask).to(donor.device),
                )
            first = min(edits)
            img, txt = self.states[first - 1]
            for i in range(first, 40):
                with intervene(self.blocks[i], edits.get(i, {})):
                    img, txt = self.advance(i, img, txt)
            out = suffix(39, img, txt, self.advance)
        clean = self.clean(self.head(out, self.vec))
        result = dict(name=name, **projection(self.a, self.b, clean))
        if budget is not None:
            result.update(budget=asdict(budget), **kwargs)
        self.trials.append(result)
        print(
            self.seed,
            name,
            budget,
            "distance",
            round(result["distance_to_donor"], 5),
            "projection",
            round(result["projection"], 5),
            flush=True,
        )
        if name in ("full39", "sparse", "wider"):
            self.targets[name] = out
            self.expected[name] = clean
        return result

    def search(self):
        self.expected = {}
        null = suffix(23, *self.states[23], self.advance)
        if not np.array_equal(self.clean(self.head(null, self.vec)), self.a):
            raise ValueError("Null suffix mismatch")
        self.evaluate("full39")
        for h, f in ((256, 16), (256, 0), (0, 16)):
            self.evaluate("screen", Budget(h, f, TOKENS))
        if self.seed == DISCOVERY:
            for h, f in (
                (8, 0),
                (32, 0),
                (64, 0),
                (128, 0),
                (0, 4),
                (0, 8),
                (16, 1),
                (32, 2),
                (64, 4),
                (96, 6),
                (128, 8),
                (192, 12),
            ):
                self.evaluate("screen", Budget(h, f, TOKENS))
            winner = Budget(**choose(self.trials[1:])["budget"])
            for h, f in dict.fromkeys(
                [(winner.heads, winner.ffns), (256, 16), (128, 8)]
            ):
                for n in (270, 540, 1080, 2160, 3240):
                    self.evaluate("screen", Budget(h, f, n))
            self.selected = Budget(**choose(self.trials[1:])["budget"])
        self.evaluate("sparse", self.selected)
        if self.selected.tokens < TOKENS:
            self.evaluate("cold_tokens", self.selected, tail=True)
        if self.selected.heads not in (0, 256) or self.selected.ffns not in (0, 16):
            self.evaluate("cold_components", self.selected, reverse=True)

    def save(self):
        spec = self.spec(self.selected)
        support = np.logical_or.reduce([v.any(axis=1) for v in spec.values()])
        record = dict(
            seed=self.seed,
            recipient=self.arm,
            donor=self.other,
            threshold=LIMIT,
            selected=asdict(self.selected),
            trials=self.trials,
            head_order=self.head_order,
            ffn_order=self.ffn_order,
            tokens=np.flatnonzero(support).tolist(),
        )
        if self.wider is not None:
            record["wider"] = self.wider
        (self.dest / "search.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )


def drop_group(order, size, start, stop, width):
    """Stable partition. No previously dropped component can re-enter."""
    keep = [j for j in order[:size] if not start <= j // width < stop]
    return keep + [j for j in order if j not in keep], len(keep)


class Prune(Search):
    """Greedy group removal at fixed token support, then shrink the support."""

    confirm_wide = False

    def start(self, seed, dest, receipt):
        super().start(seed, dest, receipt)
        self.plan = {"wider" if self.confirm_wide else "sparse": self.arm}
        return self.plan

    def spec(self, budget, **kwargs):
        return masks(
            self.head_order,
            self.ffn_order,
            self.energy,
            budget,
            fixed=self.fixed,
            **kwargs,
        )

    def search(self):
        self.expected = {}
        # Freeze the screen's localization rule for all ablations, even when
        # removing the components that contributed to that rule.
        pilot = Budget(192, 12, 1080)
        if self.seed == DISCOVERY:
            self.localizer = self.head_order.copy(), self.ffn_order.copy()
        h, f = self.localizer
        energy = np.zeros(TOKENS)
        for j in h[: pilot.heads]:
            energy += self.energy[WINDOW[j // HEADS], "attn"][:, j % HEADS]
        for j in f[: pilot.ffns]:
            energy += self.energy[WINDOW[j], "ffn"][:, 0]
        self.fixed = rank(energy)
        if self.confirm_wide:
            # Complete the comparison on the discovery seed after both other
            # pairs independently selected the same expanded component set.
            self.selected = Budget(224, 14, 1620)
            self.evaluate("wider", self.selected)
            return
        if self.seed == DISCOVERY:
            self.selected = pilot
            if self.evaluate("pilot", pilot)["distance_to_donor"] > LIMIT:
                raise ValueError("Pilot did not reproduce")
            for width, field, attr in [
                (1, "ffns", "ffn_order"),
                (HEADS, "heads", "head_order"),
            ]:
                for span in (4, 2):
                    for start in range(0, len(WINDOW), span):
                        order = getattr(self, attr)
                        size = getattr(self.selected, field)
                        changed, n = drop_group(order, size, start, start + span, width)
                        if n == size:
                            continue
                        candidate = resize(self.selected, **{field: n})
                        if not candidate.cost:
                            continue
                        setattr(self, attr, changed)
                        result = self.evaluate(
                            f"drop_{field}_{24 + start}_{23 + start + span}", candidate
                        )
                        if result["distance_to_donor"] <= LIMIT:
                            self.selected = candidate
                        else:
                            setattr(self, attr, order)
            for n in (675, 810, 945, 1013):
                candidate = resize(self.selected, tokens=n)
                if self.evaluate("shrink", candidate)["distance_to_donor"] <= LIMIT:
                    self.selected = candidate
                    break
        self.evaluate("sparse", self.selected)
        self.evaluate("cold_tokens", self.selected, tail=True)
        self.evaluate("cold_components", self.selected, reverse=True)
        if self.seed != DISCOVERY:
            self.expand(pilot)

    def expand(self, pilot):
        # Separate, exploratory per-pair rescue. Never feed these results back
        # into the frozen schedule. The pilot's token ranking stays fixed.
        frozen = self.head_order, self.ffn_order
        self.head_order, self.ffn_order = self.localizer
        try:
            dense = Budget(256, 16, TOKENS)
            full_error = self.evaluate("dense", dense)["distance_to_donor"]
            bound = min(LIMIT, 1.5 * full_error)
            if self.evaluate("pilot", pilot)["distance_to_donor"] <= bound:
                return
            candidates = [
                Budget(h, h // HEADS, n)
                for h in (192, 224, 256)
                for n in (1080, 1620, 2160, 2700, 3240, 3780, 4320)
                if (h, n) != (pilot.heads, pilot.tokens)
            ]
            for budget in sorted(candidates, key=lambda b: b.cost):
                if self.evaluate("expand", budget)["distance_to_donor"] <= bound:
                    self.evaluate("wider", budget)
                    self.plan["wider"] = self.arm
                    self.wider = dict(
                        threshold=bound,
                        budget=asdict(budget),
                        heads=self.head_order[: budget.heads],
                        ffns=self.ffn_order[: budget.ffns],
                        tokens=self.fixed[: budget.tokens].tolist(),
                    )
                    break
        finally:
            self.head_order, self.ffn_order = frozen


def publish(dest):
    run = json.loads((dest / "run.json").read_text())
    report = json.loads((dest / "search.json").read_text())
    for name, arm in run["arms"].items():
        path = dest / (name + ".npy")
        if (
            model.digest(np.load(path).tobytes()) != arm["sha256"]
            or arm["sha256"] != arm["steps"][-1]["sha256"]
        ):
            raise ValueError("Bad sample")
        folder = dest / name
        folder.mkdir()
        (folder / "sample.npy").hardlink_to(path)
        case = dict(
            arm=report["recipient"],
            expected_direction=report["donor"],
            operation=name,
            step=1,
            sha256=arm["sha256"],
            donor_seed=run["seed"],
            **{k: run[k] for k in ("seed", "source", "history", "noise")},
        )
        (folder / "case.json").write_text(json.dumps(case, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--prune", action="store_true", help="Remove groups from the 192/12/1080 pilot"
    )
    mode.add_argument(
        "--confirm-wide", action="store_true", help="Check 224/14/1620 on 9017"
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    probe = (Prune if args.prune or args.confirm_wide else Search)(
        args.baseline, args.traces
    )
    seeds = (DISCOVERY,) if args.confirm_wide else model.SEEDS
    if args.confirm_wide:
        probe.confirm_wide = True
    model.run(args.baseline, seeds, output=args.output, probe=probe)
    for seed in seeds:
        publish(args.output / f"seed{seed}")
