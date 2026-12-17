import io
import plistlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/image_studio"))
from energy import integrate_gpu
from power import samples


def sample(right, duration=1, energy=1000, idle=0, pressure="Nominal"):
    return {
        "receive_monotonic_s": right,
        "elapsed_ns": duration * 1e9,
        "gpu": {
            "gpu_energy": energy,
            "idle_ns": idle * 1e9,
            "dvfm_states": [{"freq": 1000, "used_ns": (duration - idle) * 1e9}],
        },
        "pmu_tdie_c": 60,
        "thermal_pressure": pressure,
    }


class IntegrateGpuTest(unittest.TestCase):
    def test_plist_stream(self):
        a = plistlib.dumps(sample(1))
        b = plistlib.dumps(sample(2, energy=3333))
        rows = list(samples(io.BytesIO(a + b"\0" + b)))
        self.assertEqual([row["gpu"]["gpu_energy"] for row in rows], [1000, 3333])
        self.assertLessEqual(rows[0]["receive_monotonic_s"], rows[1]["receive_monotonic_s"])
        missing = sample(1)
        del missing["gpu"]["gpu_energy"]
        with self.assertRaises(ValueError):
            list(samples(io.BytesIO(plistlib.dumps(missing))))

    def test_clipped_energy_and_weighted_sensors(self):
        result = integrate_gpu([sample(1), sample(2, energy=3000, idle=.5,
                                                pressure="Heavy")], .5, 1.5)
        self.assertAlmostEqual(result["gpu_joules"], 2)
        self.assertAlmostEqual(result["gpu_mean_w"], 2)
        self.assertAlmostEqual(result["coverage"], 1)
        self.assertAlmostEqual(result["active_mhz"], 1000)
        self.assertAlmostEqual(result["pmu_c"], 60)
        self.assertAlmostEqual(result["busy_fraction"], .75)
        self.assertAlmostEqual(result["heavy_fraction"], .5)

    def test_overlap_is_counted_once(self):
        result = integrate_gpu([sample(1), sample(1.5)], 0, 1.5)
        self.assertAlmostEqual(result["gpu_joules"], 1.5)
        self.assertAlmostEqual(result["coverage"], 1)

    def test_long_sample_can_cover_earlier_gap(self):
        result = integrate_gpu([sample(1, duration=.5), sample(2, duration=2,
                                energy=4000)], 0, 2)
        self.assertAlmostEqual(result["gpu_joules"], 4)
        self.assertAlmostEqual(result["coverage"], 1)

    def test_gap_is_not_extrapolated(self):
        result = integrate_gpu([sample(1), sample(2.01)], 0, 2.01)
        self.assertAlmostEqual(result["gpu_joules"], 2)
        self.assertAlmostEqual(result["gpu_mean_w"], 1)
        self.assertAlmostEqual(result["coverage"], 2 / 2.01)
        with self.assertRaises(ValueError):
            integrate_gpu([sample(1), sample(3)], 0, 3)

    def test_invalid_samples_and_windows(self):
        for rows, start, end in [
            ([sample(1), sample(.5)], 0, 1),
            ([sample(1, energy=-1)], 0, 1),
            ([sample(1, energy=float("nan"))], 0, 1),
            ([sample(1, energy=None)], 0, 1),
            ([sample(1, energy=True)], 0, 1),
            ([sample(1, duration=0)], 0, 1),
            ([sample(float("inf"))], 0, 1),
            ([sample(1)], 1, 1),
            ([], 0, 1),
        ]:
            with self.subTest(rows=rows, start=start, end=end):
                with self.assertRaises(ValueError):
                    integrate_gpu(rows, start, end)

    def test_optional_sensors_absent(self):
        row = sample(1)
        row["gpu"] = {"gpu_energy": 0}
        del row["pmu_tdie_c"]
        del row["thermal_pressure"]
        result = integrate_gpu([row], 0, 1)
        self.assertEqual(result["gpu_joules"], 0)
        for key in ("active_mhz", "pmu_c", "busy_fraction", "heavy_fraction"):
            self.assertIsNone(result[key])


if __name__ == "__main__":
    unittest.main()
