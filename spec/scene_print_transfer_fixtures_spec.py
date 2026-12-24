"""Falsifiers for transfer fixtures without model weights or external assets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scene_pivot_trace import digest, read, save
from scene_print_controls import render
from scene_print_occluded import FULL, PANEL, cover
from scene_print_transfer_fixtures import (
    FAMILIES,
    asymmetric,
    curve_frame,
    fixtures,
    rim_deltas,
)
from scene_print_trio import LAYOUTS, frame, routes


def source_and_prior(root):
    source, prior = root / "source", root / "prior"
    for path in (
        source / "frames",
        source / "masks",
        prior / "frames",
        prior / "clear",
        prior / "opaque",
    ):
        path.mkdir(parents=True)
    images, masks = {}, {}
    prior_info = dict(cases={}, images={}, groups={}, clear={})
    for layout, desc in LAYOUTS.items():
        src = desc["source"]
        rgb, dress, _ = render(np.ones((512, 512), dtype=bool), int(src[-1]))
        photo = source / "frames" / (src + "-source.png")
        silhouette = source / "masks" / (src + ".png")
        Image.fromarray(rgb).save(photo)
        Image.fromarray(dress).save(silhouette)
        images[photo.stem], masks[src] = digest(photo), digest(silhouette)
        for j, truth in enumerate(routes(desc)):
            key = f"{layout.lower()}{j:02d}"
            clear = frame(rgb, dress, desc, truth)
            np.testing.assert_array_equal(curve_frame(rgb, dress, desc, truth, strength=0), clear)
            np.testing.assert_array_equal(
                cover(curve_frame(rgb, dress, desc, truth), FULL), cover(clear, FULL)
            )
            observed = prior / "frames" / (key + ".png")
            clear_path = prior / "clear" / (key + ".png")
            opaque = prior / "opaque" / (key + ".png")
            Image.fromarray(cover(clear, PANEL)).save(observed)
            Image.fromarray(clear).save(clear_path)
            Image.fromarray(cover(clear, FULL)).save(opaque)
            group = next(
                (k for k in prior_info["groups"] if prior_info["images"][k] == digest(opaque)),
                f"blind{len(prior_info['groups'])}",
            )
            if group not in prior_info["groups"]:
                (prior / "frames" / (group + ".png")).write_bytes(opaque.read_bytes())
                prior_info["images"][group] = digest(opaque)
                prior_info["groups"][group] = []
            prior_info["groups"][group].append(key)
            prior_info["images"][key] = digest(observed)
            prior_info["clear"][key] = digest(clear_path)
            prior_info["cases"][key] = dict(
                frame="frames/" + observed.name,
                clear="clear/" + clear_path.name,
                opaque="opaque/" + opaque.name,
                layout=layout,
                truth=list(truth),
                tops=[[x, desc["y"]] for x in desc["top"]],
                skirts=[[x, desc["bottom"]] for x in desc["hem"]],
                group=group,
            )
    blank = prior / "frames/blank.png"
    Image.fromarray(cover(np.full((512, 512, 3), [214, 209, 205], dtype=np.uint8), PANEL)).save(
        blank
    )
    prior_info["images"]["blank"] = digest(blank)
    save(source / "design.json", dict(images=images, masks=masks))
    save(prior / "design.json", prior_info)
    return source, prior


class TransferFixturesSpec(unittest.TestCase):
    def test_asymmetric_panel_keeps_core_and_full_control(self):
        rgb = np.random.default_rng(4).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        a, b = (asymmetric(rgb, layout) for layout in ("A", "B"))
        for x in (a, b):
            core = x[192:320]
            palette = ([63, 89, 112], [118, 145, 163], [29, 54, 71])
            self.assertTrue(
                np.logical_or.reduce([np.all(core == c, axis=2) for c in palette]).all()
            )
            np.testing.assert_array_equal(cover(x, FULL), cover(rgb, FULL))
            np.testing.assert_array_equal(x[:176], rgb[:176])
            np.testing.assert_array_equal(x[336:], rgb[336:])
        self.assertFalse(np.array_equal(a, b))

    def test_families_preserve_controls_and_expose_false_branches(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, prior = source_and_prior(root)
            dest = root / "transfer"
            fixtures(dest, prior, source)
            old, new = read(prior / "design.json"), read(dest / "design.json")
            self.assertEqual(len(new["cases"]), 90)
            self.assertEqual(len(set(new["images"].values())), 95)
            self.assertEqual(set(new["groups"]), set(old["groups"]))
            self.assertEqual(sorted(map(len, new["groups"].values())), [15, 15, 30, 30])
            for group in old["groups"]:
                self.assertEqual(new["images"][group], old["images"][group])
            for key, case in new["cases"].items():
                origin, family = case["origin"], case["family"]
                self.assertIn(family, FAMILIES)
                self.assertEqual(case["truth"], old["cases"][origin]["truth"])
                self.assertEqual(case["group"], old["cases"][origin]["group"])
                observed = np.asarray(Image.open(dest / case["frame"]))
                full = np.asarray(Image.open(dest / case["opaque"]))
                np.testing.assert_array_equal(cover(observed, FULL), full)
                if family == "base":
                    self.assertEqual(new["images"][key], old["images"][origin])
                    self.assertEqual(new["clear"][key], old["clear"][origin])
                if family in ("decoy", "mixed"):
                    ref = "base" if family == "decoy" else "asym"
                    if family == "mixed":
                        clear = np.asarray(Image.open(dest / "clear" / f"curve_{origin}.png"))
                        control = asymmetric(clear, case["layout"])
                    else:
                        control = np.asarray(Image.open(dest / "frames" / f"{ref}_{origin}.png"))
                    self.assertGreaterEqual(min(rim_deltas(observed, control)), 300)


if __name__ == "__main__":
    unittest.main()
