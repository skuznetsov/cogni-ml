import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/image_studio"))
import report


class StudioReportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_throughput_counts_gaps_and_weights_by_time(self):
        # Two blocks with a long restart between them and different speeds.
        frames = [dict(start_monotonic_s=a, end_monotonic_s=b, seconds_per_frame=b-a,
                       block=group, gpu_joules_per_frame=2*(b-a), coverage=1,
                       conditioning_s=1, denoise_s=2, vae_decode_s=1,
                       peak_gib=None, gpu_mean_w=2, active_mhz=None, pmu_c=None)
                  for group, a, b in [('01', 10, 20), ('01', 21, 31),
                                      ('23', 100, 120), ('23', 123, 143)]]
        result = report.aggregate(frames)
        self.assertEqual(result['seconds_per_frame'], 15)
        self.assertEqual(result['gpu_joules_per_frame'], 30)
        self.assertEqual(result['sustained_frames_per_hour'], 4*3600/64)
        self.assertEqual(result['gpu_mean_w'], 2)

    def test_bad_start_or_cache_hit_fails(self):
        warm = dict(studio_pid=1, conditioning_pid=2, generation_pid=3,
                    start_monotonic_s=10, end_monotonic_s=20, wall_s=10, warmup=True,
                    model='qwen-image21', arm='A', case='warmup', prompt_id='scene',
                    vae_cache_hit=False, job_id='first')
        one = dict(warm, start_monotonic_s=21, end_monotonic_s=31, case='type',
                   prompt_id='type', warmup=False, vae_cache_hit=True, job_id='second')
        two = dict(one, start_monotonic_s=32, end_monotonic_s=42, case='layout',
                   prompt_id='layout', job_id='third')
        block = dict(model=warm['model'], arm='A', warmup=warm, results=[one, two])
        report.validate_block('q-A01', block)
        for change in [dict(warmup=True), dict(vae_cache_hit=False),
                       dict(start_monotonic_s=19, end_monotonic_s=29),
                       dict(end_monotonic_s=32), dict(generation_pid=8),
                       dict(conditioning_pid=7), dict(studio_pid=22),
                       dict(job_id='first'), dict(arm='B'), dict(prompt_id='scene')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.validate_block('q-A01', dict(block, results=[dict(one, **change), two]))
        with self.assertRaises(ValueError):
            report.validate_block('q-A01', dict(block, warmup=None))

    def test_prompt_and_geometry_are_pinned(self):
        case = report.CASES['scene']
        request = dict(model='ideogram46', seed=case['seed'], prompt=case['prompt'],
                       width=1024, height=1024, steps=12)
        for change in [dict(seed=0), dict(width=512), dict(steps=11), dict(prompt='new')]:
            (self.root/'request.json').write_text(json.dumps(dict(request, **change)))
            with self.assertRaises(ValueError):
                report.validate_request(self.root, 'ideogram46', 'scene')

    def test_artifact_comparison_reads_bytes(self):
        a, b = self.root/'A', self.root/'B'
        for d in a, b:
            d.mkdir()
            (d/'file').write_bytes(b'old')
        report.equal(a/'file', b/'file')
        for contents in (b'new', b''):
            (b/'file').write_bytes(contents)
            with self.assertRaises(ValueError):
                report.equal(a/'file', b/'file')
        (a/'file').write_bytes(b'')
        with self.assertRaises(ValueError):
            report.equal(a/'file', b/'file')
        (a/'file').write_bytes(b'old')
        (b/'file').unlink()
        with self.assertRaises(FileNotFoundError):
            report.equal(a/'file', b/'file')

    def test_incomplete_panel_never_produces_a_result(self):
        (self.root/'runs/q-A01').mkdir(parents=True)
        with self.assertRaises(ValueError):
            report.analyze(self.root)

    def test_switch_requires_actual_route_evidence(self):
        rows = [dict(model='qwen-image21')]*3
        log = self.root / 'qwen-worker-metal.log'
        line = ('qwen_image21_attention_dispatch kernel=qi21_block_causal_attention_direct '
                'head_dim=128 total_tokens=4216 query_tokens=4096 dispatches=384\n')
        log.write_text(line*3)
        report.validate_route(self.root, rows, True)
        with self.assertRaises(ValueError):
            report.validate_route(self.root, rows, False)
        log.write_text(line*2)
        with self.assertRaises(ValueError):
            report.validate_route(self.root, rows, True)
        (self.root/'job').mkdir()
        (self.root/'job/native.log').write_text(json.dumps(dict(
            function='ideogram46_attention_querypair16_f32', stage='pipeline', success=True)))
        rows = [dict(model='ideogram46', job_id='job')]
        report.validate_route(self.root, rows, False)
        with self.assertRaises(ValueError):
            report.validate_route(self.root, rows, True)


if __name__ == '__main__':
    unittest.main()
