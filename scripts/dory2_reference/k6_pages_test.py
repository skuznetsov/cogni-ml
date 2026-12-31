import unittest

from k6_pages import cold_bytes, interactions, page_transitions
from p6_quality import index_rows, prompt_hash


class PageTest(unittest.TestCase):
    def test_capacity_and_matching_control(self):
        # 512 rows have eight pages in each of eight heads.
        visit = [16] + [6] * 11 + [4] * 52
        for policy in ('k46', 'k46-control', 'k46-q'):
            expected = 9 * (64 * 4 + 32768 + 11 * 13824 + 52 * 9728)
            self.assertEqual(cold_bytes(policy, 512, 1600, [visit] * 9), expected)
            for bad in ([visit] * 8, [visit[:-1]] * 9, [[4] * 64] * 9,
                        [[16.0] + visit[1:]] * 9, [visit] * 8 + [[6] * 64]):
                with self.assertRaises(ValueError):
                    cold_bytes(policy, 512, 1600, bad)
        with self.assertRaises(ValueError):
            cold_bytes('k46', 512, 262144, [visit] * 9)

    def test_full_capacity_and_real_decoder_metadata(self):
        from compare_p8_decoders import check_candidate
        modes = [[16] * 510 + [6] * 5927 + [4] * 26203] * 9
        total = 9 * 1024 * 4096 + cold_bytes('k46', 261120, 262144, modes)
        self.assertEqual(total, 3_220_867_584)
        info = dict(mode='k46', cold=261120, prefix=262128, context=262144,
                    kv_bytes=total, wide_pages=[], page_modes=modes)
        check_candidate(info)
        for bad in (dict(page_modes=None), dict(kv_bytes=total - 1), dict(kv_bytes=9 << 30),
                    dict(page_modes=[modes[0][:-1] + [16]] * 9)):
            with self.assertRaises(ValueError):
                check_candidate(dict(info, **bad))

    def test_bf16_is_crossed_with_kv(self):
        sample = dict(id='sample', ids=[1001] * 1536, max_new=65, eos=True, holdout=1)
        modes = [[16] + [6] * 11 + [4] * 52] * 9
        row = dict(sample, arm='bf16-k46', ids=[42, 11], prompt_tokens=1536, cold_rows=512,
                   packed_cold_bytes=cold_bytes('k46', 512, 1600, modes), page_modes=modes,
                   prompt_sha256=prompt_hash(sample['ids']))
        self.assertEqual(index_rows([sample], [row], 'bf16-k46')['sample'], row)
        for change in (dict(arm='k46'), dict(page_modes=[]), dict(packed_cold_bytes=1)):
            with self.assertRaises(ValueError):
                index_rows([sample], [dict(row, **change)], 'bf16-k46')

    def test_cross_weight_alignment_keeps_direction_and_visit(self):
        left, right = [[4, 16], [6, 4]], [[6, 4], [16, 4]]
        self.assertEqual(page_transitions(left, right),
                         {'4->6': 1, '16->4': 1, '6->16': 1, '4->4': 1})
        for wrong in (right[:1], [right[0], [16]]):
            with self.assertRaises(ValueError):
                page_transitions(left, wrong)

    def test_interactions_expose_cancellation_and_sign(self):
        def case(key, a, b, c, d):
            outcomes = {'bf16': a, 'bf16-k6': b, 'fp16': c, 'k6': d, 'bf16-k46': a, 'k46': c}
            return dict(id=key, outputs={k: dict(correct=v) for k, v in outcomes.items()})
        result = interactions([case('lost', True, True, True, False),
                               case('fixed', False, False, False, True)])
        self.assertEqual(result['k6']['interaction_sum'], 0)
        self.assertEqual(result['k6']['nonzero'], {'lost': -1, 'fixed': 1})
        self.assertFalse(result['k46']['nonzero'])


if __name__ == '__main__':
    unittest.main()
