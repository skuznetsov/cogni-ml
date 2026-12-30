import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from score_p8_pages import page_policy, read_logits


class PagePolicyTest(unittest.TestCase):
    def test_legacy_and_query_free_controls(self):
        self.assertEqual(page_policy('pages0', dict(query_rows=8)), 0)
        self.assertEqual(page_policy('uniform10', dict(query_rows=8)), 10)
        self.assertEqual(page_policy('pages0', dict(query_rows=0, reconstruction_percent=0)), 0)
        pure = dict(query_rows=0, reconstruction_percent=100, stratified=False)
        self.assertEqual(page_policy('hybrid10x100', pure), 10)
        with self.assertRaisesRegex(ValueError, 'calibration'):
            page_policy('hybrid10x100', dict(pure, query_rows=8))

    def test_share_and_spatial_policy_are_bound_to_mode(self):
        info = dict(query_rows=8, reconstruction_percent=50, stratified=True)
        self.assertEqual(page_policy('spread10x50', info), 10)
        for invalid in ('hybrid10x50', 'spread10x51', 'spread101x50', 'spread10x0',
                        'spread10x101', 'spread10', 'pages10', 'spread10x50junk'):
            with self.subTest(mode=invalid), self.assertRaises(ValueError):
                page_policy(invalid, info)

    def test_alternate_replay_is_bound_to_its_own_ids_and_payload(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            primary, alternate = b'first', b'second'
            (root/'logits.f32').write_bytes(primary)
            (root/'other.f32').write_bytes(alternate)
            info = dict(ids_sha256='main', logits_sha256=hashlib.sha256(primary).hexdigest(),
                        alternate_logits={'other': hashlib.sha256(alternate).hexdigest()})
            self.assertEqual(read_logits(root, info), primary)
            self.assertEqual(read_logits(root, info, 'other'), alternate)
            for invalid in ('main', 'absent'):
                with self.assertRaisesRegex(ValueError, 'alternate suffix'):
                    read_logits(root, info, invalid)
            (root/'other.f32').write_bytes(primary)
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                read_logits(root, info, 'other')


if __name__ == '__main__':
    unittest.main()
