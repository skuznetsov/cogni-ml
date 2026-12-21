"""Safety checks for offline intervention evidence and peak selection."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qwen_image21_scene_influence import (
    HARD,
    TAPS,
    XY,
    cell,
    fixtures,
    load_traces,
    peaks,
    prepare,
)


class InfluenceSpec(unittest.TestCase):
    def test_matched_controls_and_reverse_sources(self):
        subjects, train, test = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "requests"
            prepare(root)
            requests = {p.stem: json.loads(p.read_text()) for p in root.glob("*.json")}
        main = requests["primary"]
        self.assertEqual({r["id"] for r in main}, set(train + test))
        self.assertEqual(requests["hard"], main[:2])
        self.assertEqual([r["id"] for r in main[:2]], list(HARD))
        self.assertEqual(len(set(r["id"] for r in requests["control"])), len(main))
        for row, donor in zip(main, requests["control"], strict=True):
            self.assertNotIn(donor["id"], train + test)
            self.assertEqual(row, dict(donor, id=row["id"]))
            arms = [a for a in subjects[row["id"]]["arms"] if a["clear"]]
            keys = ("palm", "elbow", "shoulder") if row["id"] in HARD else ("palm",)
            self.assertEqual(row["sources"], [cell(a[k]) for k in keys for a in arms])
        self.assertEqual([len(r["sources"]) for r in requests["second"]], [4] * 14)

    def test_trace_guards(self):
        source = 108
        req = [dict(id="test", sources=[source], noise_number=16)]
        taps = {k: [0.2] * 256 for k in TAPS}
        taps["H3"] = [float(i == source) for i in range(256)]
        sample = dict(
            id="test",
            seed=17,
            noise_number=16,
            epsilon=0.1,
            source=source,
            rms=1.0,
            ms=100,
            zero_checked=True,
            maps=taps,
        )
        with tempfile.TemporaryDirectory() as tmp:

            def read(*rows):
                (Path(tmp) / "run.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
                return load_traces(Path(tmp), "run", req)

            self.assertEqual(read(sample)["test", source], sample)
            for change in [
                dict(noise_number=17),
                dict(zero_checked=False),
                dict(source=110),
                dict(maps={**taps, "H7": [0.0] * 255}),
                dict(seed=29),
            ]:
                with self.assertRaises(ValueError):
                    read(dict(sample, **change))
            with self.assertRaises(ValueError):
                read(sample, sample)
            taps["H3"][source + 1] = 1e-8
            with self.assertRaises(ValueError):
                read(sample)

    def test_blind_peaks_ignore_immediate_neighbors(self):
        self.assertEqual([cell(p) for p in XY], list(range(256)))
        v = np.zeros(256)
        v[[3, 4, 5, 9, 10]] = [100, 80, 4, 8, 7]
        self.assertEqual(peaks(v, XY[3]), [5, 9])
        self.assertEqual(peaks(v), [3, 9])


if __name__ == "__main__":
    unittest.main()
