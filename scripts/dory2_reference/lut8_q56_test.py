"""CPU tests for mixed native Q5_K/Q6_K blocks."""
import unittest

import numpy as np

import lut8_q56 as q


class MixedTests(unittest.TestCase):
    def fixture(self):
        up = np.zeros((512, 2), dtype="f4")
        up[:256, 1] = 1
        up[256:, 0] = 1
        q6 = np.zeros((2, 512), dtype="f4")
        q5 = q6.copy()
        q5[:, 0] = 8
        q5[:, 256] = 1
        visits = [np.array([[1, 0]], dtype="f4"), np.array([[0, 1]], dtype="f4")]
        return visits, up, up.copy(), q6.copy(), q6, q5

    def test_second_visit_exposes_sensitive_block(self):
        x, u, nu, t, q6, q5 = self.fixture()
        # A silent block on the first visit is dangerous on the second.
        first = q.rank_blocks(x[:1], u, nu, t, q6, q5)
        both = q.rank_blocks(x, u, nu, t, q6, q5)
        self.assertEqual(first[0, 0], 0)
        self.assertEqual(both[0, 0], 1)
        np.testing.assert_array_equal(both, q.rank_blocks(x, u, nu, t, q6, q5))

    def test_mix_and_pack(self):
        order = np.array([[2, 0, 3, 1], [1, 3, 0, 2]])
        a = np.arange(2*1024, dtype="f4").reshape(2, 1024)
        b = a + 10
        mixed = q.mix(a, b, order, 2).reshape(2, 4, 256)
        for r in range(2):
            for c in range(4):
                np.testing.assert_array_equal(mixed[r, c], (b if c in order[r, :2] else a)[r, c*256:(c+1)*256])
        raw6 = np.arange(2*4*210, dtype=np.uint32).astype("u1").reshape(2, 4, 210)
        raw5 = np.arange(2*4*176, dtype=np.uint32).astype("u1").reshape(2, 4, 176)
        packed = q.pack(raw6, raw5, order, 2)
        expected = b"".join(raw5[r, sorted(order[r, :2])].tobytes() for r in range(2))
        expected += b"".join(raw6[r, sorted(order[r, 2:])].tobytes() for r in range(2))
        expected += bytes([0, 2, 1, 3, 1, 3, 0, 2])
        self.assertEqual(packed, expected)
        for n in (0, 4):
            self.assertEqual(len(q.pack(raw6, raw5, order, n)), 2*(n*176+(4-n)*210+4))

    def test_validation(self):
        x, u, nu, t, q6, q5 = self.fixture()
        for args in (([], u, nu, t, q6, q5), (x, u, nu[:, :1], t, q6, q5),
                     (x, u, nu, t[:, :-1], q6, q5), ([x[0]*np.nan], u, nu, t, q6, q5)):
            with self.assertRaises(ValueError):
                q.rank_blocks(*args)
        for order, n in (([[0, 0]], 1), ([[0, 2]], 1), ([[0., 1.]], 1), ([[0, 1]], 3)):
            with self.assertRaises(ValueError):
                q.mix(q6[:1], q5[:1], order, n)
        with self.assertRaises(ValueError):
            q.pack(b"", b"", np.array([[0, 1]]), 1)

    def test_scalar_score_oracle_with_native_and_teacher(self):
        rng = np.random.default_rng(17)
        x = [rng.normal(size=(n, 3)).astype("f4") for n in (3, 2)]
        u = rng.normal(0, .08, (768, 3)).astype("f4")
        nu = u + rng.normal(0, .02, u.shape).astype("f4")
        t = rng.normal(0, .06, (2, 768)).astype("f4")
        q6 = t + rng.normal(0, .02, t.shape).astype("f4")
        q5 = q6 + rng.normal(0, .035, t.shape).astype("f4")
        scores = []
        for v in x:
            h = np.maximum(v @ nu.T, 0)**2
            hb = np.maximum(v @ u.T, 0)**2
            target = hb @ t.T
            residual = h @ q6.T - target
            den = np.maximum(np.sum(target.astype("f8")**2, axis=0), 1e-30)
            row = []
            for b in range(3):
                sl = slice(b*256, (b+1)*256)
                dw = (q5[:, sl] - q6[:, sl]).astype("f8")
                d = h[:, sl].astype("f8") @ dw.T
                floor = np.mean(h[:, sl].astype("f8")**2)
                score = (2*np.sum(residual*d, axis=0) + 1.25*np.sum(d*d, axis=0)
                         + .05*np.sum(dw*dw, axis=1)*floor*len(v)) / den
                row.append(score)
            scores.append(np.stack(row, axis=1))
        expected = np.argsort(np.max(scores, axis=0), axis=1, kind="stable")
        np.testing.assert_array_equal(q.rank_blocks(x, u, nu, t, q6, q5), expected)


if __name__ == "__main__":
    unittest.main()
