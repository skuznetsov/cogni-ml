import json
import tempfile
import unittest
from pathlib import Path

from k6_pages import (EARLY_ARMS, OUTPUT_ARMS, PAGE_ARMS, SIGNED_ARMS, SPREAD_ARMS, TIE_ARMS, cold_bytes,
                      interactions, page_transitions, validate_logit_choice,
                      validate_logit_selection, validate_signed_choice,
                      validate_signed_choice_fields, signed_swap_recipe, apply_signed_mask,
                      validate_tie_transitions)
from p6_quality import collect, index_rows, manifest, prompt_hash, score, selected_arms


class PageTest(unittest.TestCase):
    def test_early_logit_arms_keep_fixed_causal_metadata_and_physical_budget(self):
        self.assertEqual(EARLY_ARMS, ('bf16', 'fp16', 'bf16-k46-out', 'k46-out',
                                      'bf16-k46-early', 'k46-early',
                                      'bf16-k46-logit', 'k46-logit'))
        args = type('Args', (), dict(early_kv=True, split_kv=False, joint_kv=False,
                                     tie_kv=False, spread_kv=False, output_kv=False,
                                     page_kv=False, native_kv=False, tails=False))()
        self.assertEqual(selected_arms(args), EARLY_ARMS)

        modes = [[16] + [6] * 11 + [4] * 52] * 9
        out_bytes = cold_bytes('k46-out', 512, 1537, modes)
        for policy in ('k46-early', 'k46-logit'):
            with self.subTest(policy=policy):
                self.assertEqual(cold_bytes(policy, 512, 1537, modes), out_bytes)
                for bad in ([modes[0]] * 8, [[4] * 64] * 9):
                    with self.assertRaises(ValueError):
                        cold_bytes(policy, 512, 1537, bad)

    def test_logit_choice_is_finite_in_range_and_uses_margin_closest_to_dense(self):
        choice = dict(winner='k46-early', token=25, top=41, runner=12,
                      dense_margin=0.75, early_margin=0.70, late_margin=1.2)
        self.assertEqual(validate_logit_choice(choice, expected_token=25), 'k46-early')
        tied = dict(choice, winner='k46-out', early_margin=0.5, late_margin=1.0)
        self.assertEqual(validate_logit_choice(tied, expected_token=25), 'k46-out')

        bad_choices = (
            dict(choice, winner='k46-early', early_margin=1.2, late_margin=0.70),
            dict(choice, dense_margin=float('nan')),
            dict(choice, late_margin=float('inf')),
            dict(choice, token=True),
            dict(choice, token=131072),
            dict(choice, top=12),
            {key: value for key, value in choice.items() if key != 'runner'},
            dict(choice, extra='not in wire schema'),
        )
        for bad in bad_choices:
            with self.subTest(choice=bad), self.assertRaises(ValueError):
                validate_logit_choice(bad, expected_token=25)
        with self.assertRaisesRegex(ValueError, 'prompt token'):
            validate_logit_choice(choice, expected_token=26)

    def test_logit_winner_binds_both_mask_and_generated_ids(self):
        choice = dict(winner='k46-early', token=25, top=41, runner=12,
                      dense_margin=0.75, early_margin=0.70, late_margin=1.2)
        self.assertEqual(validate_logit_selection(choice, [3, 6], [7, 8],
                                                  [3, 6], [7, 8], [16, 4], [9, 10]),
                         'k46-early')
        for selected_modes, selected_ids in (([16, 4], [7, 8]), ([3, 6], [9, 10])):
            with self.subTest(modes=selected_modes, ids=selected_ids), self.assertRaisesRegex(ValueError, 'winner'):
                validate_logit_selection(choice, selected_modes, selected_ids,
                                         [3, 6], [7, 8], [16, 4], [9, 10])

    def test_signed_recipe_protects_temporal_page_and_round_robins_visits(self):
        early = []
        late = []
        for visit in range(9):
            before = [4] * 14
            after = before.copy()
            before[8:14] = [6, 4, 6, 4, 6, 4]
            after[8:14] = [4, 6, 4, 6, 4, 6]
            early.append(before)
            late.append(after)
        swaps = signed_swap_recipe(early, late)
        self.assertEqual(swaps, [[0, 8, 9], [8, 8, 9], [1, 8, 9], [7, 8, 9]])

        one_visit_early = [[4] * 14 for _ in range(9)]
        one_visit_late = [visit.copy() for visit in one_visit_early]
        one_visit_early[0][8:12] = [6, 4, 6, 4]
        one_visit_late[0][8:12] = [4, 6, 4, 6]
        self.assertEqual(signed_swap_recipe(one_visit_early, one_visit_late),
                         [[0, 8, 9], [0, 10, 11]])

        bad = [visit.copy() for visit in late]
        bad[2][0] = 6
        with self.assertRaisesRegex(ValueError, 'histogram'):
            signed_swap_recipe(early, bad)

    def test_signed_choice_recomputes_additive_proposal_and_measured_winner(self):
        early = [[4] * 64 for _ in range(9)]
        out = [visit.copy() for visit in early]
        early[0][8:12] = [6, 4, 6, 4]
        out[0][8:12] = [4, 6, 4, 6]
        swaps = signed_swap_recipe(early, out)
        self.assertEqual(swaps, [[0, 8, 9], [0, 10, 11]])
        choice = dict(inputs=[17, 40, 41], top=[40, 41, 42], runner=[3, 4, 5],
                      dense=[1.0, 1.0, 1.0], seed=[0.0, 0.0, 0.0],
                      singles=[[0.7, 0.0, 0.0], [0.0, 0.7, 0.0]],
                      combined=[0.0, 0.0, 0.0], swaps=swaps, proposal=3, winner=1)
        winner, modes = validate_signed_choice(choice, early, out, expected_input=17)
        self.assertEqual(winner, 1)
        self.assertEqual(modes, [[(out[v][i] if v == 0 and i in (8, 9) else early[v][i])
                                  for i in range(64)] for v in range(9)])

        bad_choices = (
            dict(choice, proposal=1),
            dict(choice, winner=3),
            dict(choice, combined=[]),
            dict(choice, singles=[[0.7, 0.0, float('nan')], choice['singles'][1]]),
            dict(choice, inputs=[18, 40, 41]),
            dict(choice, top=[40, 40, 42]),
            dict(choice, swaps=[[0, 7, 9], swaps[1]]),
            {key: value for key, value in choice.items() if key != 'runner'},
            dict(choice, unexpected=True),
        )
        for invalid in bad_choices:
            with self.subTest(choice=invalid), self.assertRaises(ValueError):
                validate_signed_choice(invalid, early, out, expected_input=17)

        altered = [visit.copy() for visit in out]
        altered[0][8], altered[0][9] = altered[0][9], altered[0][8]
        with self.assertRaisesRegex(ValueError, 'recipe'):
            validate_signed_choice(choice, early, altered, expected_input=17)

    def test_signed_choice_equal_seed_prefers_mask_zero(self):
        choice = dict(inputs=[5, 8, 9], top=[8, 9, 10], runner=[1, 2, 3],
                      dense=[1.0, 1.0, 1.0], seed=[1.0, 1.0, 1.0],
                      singles=[[0.5, 1.0, 1.0]], combined=[],
                      swaps=[[0, 8, 9]], proposal=0, winner=0)
        self.assertEqual(validate_signed_choice_fields(choice, expected_input=5, page_count=64), 0)

    def test_output_policy_is_opt_in_and_preserves_historical_page_arms(self):
        self.assertEqual(PAGE_ARMS, ('bf16', 'fp16', 'bf16-k6', 'k6', 'bf16-k46', 'bf16-k46-q',
                                     'k46', 'k46-control', 'k6-guard', 'k46-q'))
        self.assertEqual(OUTPUT_ARMS, (*PAGE_ARMS, 'bf16-k46-out', 'k46-out'))
        self.assertEqual(selected_arms(type('Args', (), dict(output_kv=False, page_kv=True,
                                                             native_kv=False, tails=False, spread_kv=False))()), PAGE_ARMS)
        self.assertEqual(selected_arms(type('Args', (), dict(output_kv=True, page_kv=False,
                                                             native_kv=False, tails=False, spread_kv=False))()), OUTPUT_ARMS)
        self.assertEqual(SPREAD_ARMS, ('bf16', 'fp16', 'bf16-k46-out', 'k46-out',
                                      'bf16-k46-first', 'k46-first', 'bf16-k46-spread', 'k46-spread',
                                      'bf16-k46-first-spread', 'k46-first-spread'))
        self.assertEqual(selected_arms(type('Args', (), dict(output_kv=False, page_kv=False,
                                                             native_kv=False, tails=False, spread_kv=True))()), SPREAD_ARMS)
        self.assertEqual(selected_arms(type('Args', (), dict(tie_kv=True))()), TIE_ARMS)

    def test_joint_choices_preserve_each_head_and_use_only_the_last_eight_queries(self):
        from k6_pages import JOINT_ARMS, validate_joint_transitions

        self.assertEqual(selected_arms(type('Args', (), dict(joint_kv=True))()), JOINT_ARMS)
        seed = [16] + [6] * 11 + [4] * 52
        swapped = seed.copy()
        swapped[0], swapped[16] = swapped[16], swapped[0]
        self.assertEqual(validate_joint_transitions([seed] * 9, [swapped] * 9)['4->16'], 9)
        wrong_head = seed.copy()
        wrong_head[0], wrong_head[15] = wrong_head[15], wrong_head[0]
        # Same visit-wide byte count, wrong head quota.
        with self.assertRaisesRegex(ValueError, 'head quota'):
            validate_joint_transitions([seed] * 9, [swapped] * 8 + [wrong_head])
        ids = [25] * 1536
        sample = dict(id='joint', ids=ids, holdout=1, max_new=2, eos=True)
        for arm in ('k46-joint', 'bf16-k46-joint'):
            size = cold_bytes('k46-joint', 512, 1537, [swapped] * 9)
            row = dict(sample, arm=arm, ids=[11], prompt_tokens=len(ids), cold_rows=512,
                       packed_cold_bytes=size, page_modes=[swapped] * 9,
                       prompt_sha256=prompt_hash(ids), query_span=8)
            self.assertEqual(index_rows([sample], [row], arm)['joint'], row)
            with self.assertRaisesRegex(ValueError, 'no decode step'):
                index_rows([dict(sample, holdout=0)], [dict(row, holdout=0)], arm)
            for change in (dict(query_span=16), dict(early_query_span=1015),
                           dict(packed_cold_bytes=size + 1)):
                with self.subTest(arm=arm, change=change), self.assertRaises(ValueError):
                    index_rows([sample], [dict(row, **change)], arm)

    def test_split_arms_bind_two_contiguous_query_blocks(self):
        from k6_pages import SPLIT_ARMS

        self.assertEqual(selected_arms(type('Args', (), dict(split_kv=True))()), SPLIT_ARMS)
        self.assertEqual(SPLIT_ARMS, ('bf16', 'fp16', 'bf16-k46-out', 'k46-out',
                                      'bf16-k46-split', 'k46-split'))
        modes = [[16] + [6] * 11 + [4] * 52] * 9
        sample = dict(id='split', ids=[20] * 1536, holdout=1, max_new=2, eos=True)
        for arm in SPLIT_ARMS[-2:]:
            row = dict(sample, arm=arm, ids=[11], prompt_tokens=1536, cold_rows=512,
                       packed_cold_bytes=cold_bytes('k46-split', 512, 1537, modes), page_modes=modes,
                       prompt_sha256=prompt_hash(sample['ids']), query_span=8, early_query_rows=8,
                       early_query_span=8)
            self.assertEqual(index_rows([sample], [row], arm)['split'], row)
            for key in ('query_span', 'early_query_rows', 'early_query_span'):
                for value in (None, 7, 8.0, 1015):
                    stale = dict(row)
                    if value is None:
                        del stale[key]
                    else:
                        stale[key] = value
                    with self.subTest(arm=arm, key=key, value=value), self.assertRaises(ValueError):
                        index_rows([sample], [stale], arm)

    def test_early_logit_collection_binds_choice_token_top_map_and_frozen_generation(self):
        class Tokens:
            def decode(self, ids, skip_special_tokens):
                return ','.join(map(str, ids))

        ids = [1001] * 1536
        sample = dict(id='early_logit', ids=ids, max_new=2, eos=True, holdout=1)
        task = dict(id='early_logit', family='objective', expected=[42], kind='list',
                    language='en', prompt='test')
        out = [16] + [6] * 11 + [4] * 52
        early = [6, 16] + [6] * 10 + [4] * 52
        choices = {
            'bf16-k46-logit': dict(winner='k46-early', token=ids[-1], top=42, runner=17,
                                   dense_margin=1.0, early_margin=0.9, late_margin=1.2),
            'k46-logit': dict(winner='k46-out', token=ids[-1], top=43, runner=18,
                              dense_margin=1.0, early_margin=1.2, late_margin=0.95),
        }
        generations = {
            'bf16': [42, 11], 'fp16': [43, 11],
            'bf16-k46-out': [13, 11], 'k46-out': [15, 11],
            'bf16-k46-early': [14, 11], 'k46-early': [16, 11],
            'bf16-k46-logit': [14, 11], 'k46-logit': [15, 11],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'runs'
            root.mkdir()
            tokenizer_path = Path(tmp) / 'tokenizer.json'
            tokenizer_path.write_text('fixture')
            for name, rows in (('inputs', [sample]), ('keys', [task])):
                (root / f'{name}.jsonl').write_text(json.dumps(rows[0]) + '\n')
            (root / 'manifest.json').write_text(json.dumps(manifest(root, tokenizer_path)))
            for arm in EARLY_ARMS:
                policy = arm.removeprefix('bf16-')
                row = dict(id=sample['id'], arm=arm, ids=generations[arm],
                           prompt_tokens=len(ids), cold_rows=0 if arm in ('bf16', 'fp16') else 512,
                           packed_cold_bytes=0, prompt_sha256=prompt_hash(ids),
                           holdout=1, max_new=2, eos=True)
                if arm not in ('bf16', 'fp16'):
                    modes = early if policy == 'k46-early' else out
                    if policy == 'k46-logit':
                        modes = early if choices[arm]['winner'] == 'k46-early' else out
                    row.update(page_modes=[modes] * 9,
                               packed_cold_bytes=cold_bytes(policy, 512, 1537, [modes] * 9),
                               query_span=8)
                    if policy in ('k46-early', 'k46-logit'):
                        row.update(early_query_span=8, early_query_rows=8)
                if arm in choices:
                    row['logit_choice'] = choices[arm]
                (root / f'{arm}.jsonl').write_text(json.dumps(row) + '\n')

            results, review = collect(root, Tokens(), tokenizer_path, EARLY_ARMS)
            self.assertEqual(review, [])
            self.assertEqual(results[0]['logit_choice']['bf16']['winner'], 'k46-early')
            self.assertEqual(results[0]['logit_choice']['q4']['winner'], 'k46-out')
            totals = score(results, review, {}, EARLY_ARMS)
            self.assertEqual(totals['all']['n'], 1)
            self.assertIn('k46-logit_vs', totals['all'])

            selected_path = root / 'bf16-k46-logit.jsonl'
            selected = json.loads(selected_path.read_text())
            selected['page_modes'] = [out] * 9
            selected_path.write_text(json.dumps(selected) + '\n')
            with self.assertRaisesRegex(ValueError, 'winner map'):
                collect(root, Tokens(), tokenizer_path, EARLY_ARMS)

            selected['page_modes'] = [early] * 9
            selected['ids'] = generations['bf16-k46-out']
            selected_path.write_text(json.dumps(selected) + '\n')
            with self.assertRaisesRegex(ValueError, 'generated IDs'):
                collect(root, Tokens(), tokenizer_path, EARLY_ARMS)

            selected['ids'] = generations['bf16-k46-early']
            selected['logit_choice']['top'] = 999
            selected_path.write_text(json.dumps(selected) + '\n')
            with self.assertRaisesRegex(ValueError, 'dense top token'):
                collect(root, Tokens(), tokenizer_path, EARLY_ARMS)

            no_holdout = dict(sample, holdout=0)
            with self.assertRaisesRegex(ValueError, 'holdout=1'):
                index_rows([no_holdout], [dict(selected, holdout=0)], 'bf16-k46-logit')

    def test_signed_arms_are_opt_in(self):
        self.assertEqual(SIGNED_ARMS, ('bf16', 'fp16', 'bf16-k46-out', 'k46-out',
                                       'bf16-k46-early', 'k46-early',
                                       'bf16-k46-signed', 'k46-signed'))
        args = type('Args', (), dict(signed_kv=True, early_kv=False, split_kv=False,
                                     joint_kv=False, tie_kv=False, spread_kv=False,
                                     output_kv=False, page_kv=False, native_kv=False,
                                     tails=False))()
        self.assertEqual(selected_arms(args), SIGNED_ARMS)

    def test_signed_collection_binds_recipe_materialized_map_dense_tokens_and_seed_ids(self):
        import json

        class Tokens:
            def decode(self, ids, skip_special_tokens):
                return ','.join(map(str, ids))

        ids = [1001] * 1536
        sample = dict(id='signed', ids=ids, max_new=3, eos=True, holdout=1)
        task = dict(id='signed', family='objective', expected=[42], kind='list',
                    language='en', prompt='test')
        early = [[16] + [6] * 11 + [4] * 52 for _ in range(9)]
        out = [visit.copy() for visit in early]
        out[0][8], out[0][20] = out[0][20], out[0][8]
        out[0][9], out[0][21] = out[0][21], out[0][9]
        swaps = signed_swap_recipe(early, out)
        self.assertEqual(swaps, [[0, 8, 20], [0, 9, 21]])
        selected = apply_signed_mask(early, swaps, 1)
        choices = {
            'bf16-k46-signed': dict(inputs=[ids[-1], 42, 11], top=[42, 11, 45], runner=[17, 18, 19],
                                    dense=[1.0, 1.0, 1.0], seed=[0.0, 0.0, 0.0],
                                    singles=[[0.7, 0.0, 0.0], [0.0, 0.7, 0.0]],
                                    combined=[0.0, 0.0, 0.0], swaps=swaps, proposal=3, winner=1),
            'k46-signed': dict(inputs=[ids[-1], 43, 46], top=[43, 46, 11], runner=[17, 18, 19],
                               dense=[1.0, 1.0, 1.0], seed=[0.0, 0.0, 0.0],
                               singles=[[0.7, 0.0, 0.0], [0.0, 0.7, 0.0]],
                               combined=[0.0, 0.0, 0.0], swaps=swaps, proposal=3, winner=1),
        }
        generations = {
            'bf16': [42, 11], 'fp16': [43, 46, 11],
            'bf16-k46-out': [13, 11], 'k46-out': [15, 11],
            'bf16-k46-early': [14, 11], 'k46-early': [16, 11],
            'bf16-k46-signed': [19, 11], 'k46-signed': [20, 11],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'runs'
            root.mkdir()
            tokenizer_path = Path(tmp) / 'tokenizer.json'
            tokenizer_path.write_text('fixture')
            for name, rows in (('inputs', [sample]), ('keys', [task])):
                (root / f'{name}.jsonl').write_text(json.dumps(rows[0]) + '\n')
            (root / 'manifest.json').write_text(json.dumps(manifest(root, tokenizer_path)))
            for arm in SIGNED_ARMS:
                policy = arm.removeprefix('bf16-')
                row = dict(id=sample['id'], arm=arm, ids=generations[arm],
                           prompt_tokens=len(ids), cold_rows=0 if arm in ('bf16', 'fp16') else 512,
                           packed_cold_bytes=0, prompt_sha256=prompt_hash(ids),
                           holdout=1, max_new=3, eos=True)
                if arm not in ('bf16', 'fp16'):
                    modes = early if policy == 'k46-early' else out
                    if policy == 'k46-signed':
                        modes = selected
                    row.update(page_modes=modes,
                               packed_cold_bytes=cold_bytes(policy, 512, 1537, modes),
                               query_rows=8, query_span=8)
                    if policy in ('k46-early', 'k46-signed'):
                        row.update(early_query_span=8, early_query_rows=8)
                if arm in choices:
                    row['signed_choice'] = choices[arm]
                (root / f'{arm}.jsonl').write_text(json.dumps(row) + '\n')

            results, review = collect(root, Tokens(), tokenizer_path, SIGNED_ARMS)
            self.assertEqual(review, [])
            self.assertEqual(results[0]['signed_choice']['bf16']['winner'], 1)
            totals = score(results, review, {}, SIGNED_ARMS)
            self.assertIn('k46-signed_vs', totals['all'])

            with self.assertRaisesRegex(ValueError, 'max_new>=3'):
                index_rows([dict(sample, max_new=2)],
                           [json.loads((root / 'bf16-k46-signed.jsonl').read_text())],
                           'bf16-k46-signed')

            bf16_signed_path = root / 'bf16-k46-signed.jsonl'
            bf16_signed_row = json.loads(bf16_signed_path.read_text())
            bf16_seed_choice = dict(bf16_signed_row['signed_choice'], dense=[0.0, 0.0, 0.0],
                                    seed=[0.0, 0.0, 0.0], combined=[],
                                    proposal=0, winner=0)
            bf16_signed_row['signed_choice'] = bf16_seed_choice
            bf16_signed_row['page_modes'] = early
            bf16_signed_path.write_text(json.dumps(bf16_signed_row) + '\n')
            with self.assertRaisesRegex(ValueError, 'equal-seed tokens'):
                collect(root, Tokens(), tokenizer_path, SIGNED_ARMS)
            bf16_signed_row['signed_choice'] = choices['bf16-k46-signed']
            bf16_signed_row['page_modes'] = apply_signed_mask(early, swaps, 1)
            bf16_signed_path.write_text(json.dumps(bf16_signed_row) + '\n')

            signed_path = root / 'k46-signed.jsonl'
            signed_row = json.loads(signed_path.read_text())
            signed_row['page_modes'] = out
            signed_path.write_text(json.dumps(signed_row) + '\n')
            with self.assertRaisesRegex(ValueError, 'materialized winner map'):
                collect(root, Tokens(), tokenizer_path, SIGNED_ARMS)

            signed_row['page_modes'] = selected
            signed_row['signed_choice']['swaps'] = [[0, 8, 21], [0, 9, 20]]
            signed_path.write_text(json.dumps(signed_row) + '\n')
            with self.assertRaisesRegex(ValueError, 'deterministic recipe'):
                collect(root, Tokens(), tokenizer_path, SIGNED_ARMS)

            signed_row['signed_choice']['swaps'] = swaps
            signed_path.write_text(json.dumps(signed_row) + '\n')
            dense_path = root / 'fp16.jsonl'
            dense_row = json.loads(dense_path.read_text())
            dense_row['ids'] = [43, 46, 12]
            dense_path.write_text(json.dumps(dense_row) + '\n')
            with self.assertRaisesRegex(ValueError, 'dense top tokens'):
                collect(root, Tokens(), tokenizer_path, SIGNED_ARMS)

    def test_capacity_and_matching_control(self):
        # 512 rows have eight pages in each of eight heads.
        visit = [16] + [6] * 11 + [4] * 52
        for policy in ('k46', 'k46-control', 'k46-q', 'k46-out', 'k46-tie', 'k46-joint', 'k46-split', 'k46-first',
                       'k46-spread', 'k46-first-spread'):
            expected = 9 * (64 * 4 + 32768 + 11 * 13824 + 52 * 9728)
            self.assertEqual(cold_bytes(policy, 512, 1600, [visit] * 9), expected)
            for bad in ([visit] * 8, [visit[:-1]] * 9, [[4] * 64] * 9,
                        [[16.0] + visit[1:]] * 9, [visit] * 8 + [[6] * 64]):
                with self.assertRaises(ValueError):
                    cold_bytes(policy, 512, 1600, bad)
        with self.assertRaises(ValueError):
            cold_bytes('k46', 512, 262144, [visit] * 9)

    def test_first_page_priority_is_counted_without_fixing_head_identity(self):
        normal = [16] + [6] * 11 + [4] * 52
        moved_exact = [6] * 8 + [16] + [6] * 3 + [4] * 52
        moved_six = [16] + [6] * 6 + [4] + [6] * 5 + [4] * 51
        alternate_heads = [6, 16] + [6] * 10 + [4] * 52
        self.assertEqual(cold_bytes('k46-first', 512, 1600, [normal] * 9),
                         cold_bytes('k46-spread', 512, 1600, [normal] * 9))
        cold_bytes('k46-first', 512, 1600, [alternate_heads] * 9)
        for bad in (moved_exact, moved_six):
            with self.subTest(first_page=bad[:8]), self.assertRaisesRegex(ValueError, 'first-page'):
                cold_bytes('k46-first', 512, 1600, [bad] * 9)
            # Spread alone retains the same quota but does not prioritize page one.
            cold_bytes('k46-spread', 512, 1600, [bad] * 9)
            # Tie-only refinement also leaves the original page order eligible.
            cold_bytes('k46-tie', 512, 1600, [bad] * 9)

    def test_full_capacity_and_real_decoder_metadata(self):
        from compare_p8_decoders import check_candidate
        modes = [[16] * 510 + [6] * 5927 + [4] * 26203] * 9
        total = 9 * 1024 * 4096 + cold_bytes('k46', 261120, 262144, modes)
        self.assertEqual(total, 3_220_867_584)
        info = dict(mode='k46', cold=261120, prefix=262128, context=262144,
                    query_rows=0,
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

        out_row = dict(row, arm='bf16-k46-out')
        self.assertEqual(index_rows([sample], [out_row], 'bf16-k46-out')['sample'], out_row)

    def test_output_policy_rejects_a_prefill_only_prediction(self):
        sample = dict(id='no_decode', ids=[1001] * 1536, max_new=1, eos=True, holdout=0)
        modes = [[16] + [6] * 11 + [4] * 52] * 9
        for arm in ('k46-out', 'bf16-k46-out'):
            row = dict(sample, arm=arm, ids=[11], prompt_tokens=1536, cold_rows=512,
                       packed_cold_bytes=cold_bytes('k46-out', 512, 1536, modes), page_modes=modes,
                       prompt_sha256=prompt_hash(sample['ids']))
            # An immediate stop also bypasses the cache when the limit is larger.
            for limit in (1, 65):
                with self.assertRaisesRegex(ValueError, 'no decode step'):
                    index_rows([dict(sample, max_new=limit)], [dict(row, max_new=limit)], arm)

    def test_cross_weight_alignment_keeps_direction_and_visit(self):
        left, right = [[4, 16], [6, 4]], [[6, 4], [16, 4]]
        self.assertEqual(page_transitions(left, right),
                         {'4->6': 1, '16->4': 1, '6->16': 1, '4->4': 1})
        for wrong in (right[:1], [right[0], [16]]):
            with self.assertRaises(ValueError):
                page_transitions(left, wrong)

    def test_tie_refinement_rejects_direct_four_to_sixteen_jump(self):
        output = [16] + [6] * 11 + [4] * 52
        tied = [6, 16] + [6] * 10 + [4] * 52
        self.assertEqual(validate_tie_transitions([output] * 9, [tied] * 9),
                         {'16->6': 9, '6->16': 9, '6->6': 90, '4->4': 468})
        direct_jump = [4] * 52 + [6] * 11 + [16]
        with self.assertRaisesRegex(ValueError, 'cannot jump directly'):
            validate_tie_transitions([output] * 9, [direct_jump] * 9)

    def test_interactions_expose_cancellation_and_sign(self):
        def case(key, a, b, c, d):
            outcomes = {'bf16': a, 'bf16-k6': b, 'fp16': c, 'k6': d, 'bf16-k46': a, 'k46': c}
            return dict(id=key, outputs={k: dict(correct=v) for k, v in outcomes.items()})
        result = interactions([case('lost', True, True, True, False),
                               case('fixed', False, False, False, True)])
        self.assertEqual(result['k6']['interaction_sum'], 0)
        self.assertEqual(result['k6']['nonzero'], {'lost': -1, 'fixed': 1})
        self.assertFalse(result['k46']['nonzero'])

    def test_output_policy_has_same_quota_and_interaction_accounting(self):
        visit = [16] + [6] * 11 + [4] * 52
        self.assertEqual(cold_bytes('k46-out', 512, 1600, [visit] * 9),
                         cold_bytes('k46-q', 512, 1600, [visit] * 9))
        row = dict(id='out', outputs={
            'bf16': dict(correct=True), 'bf16-k46-out': dict(correct=True),
            'fp16': dict(correct=False), 'k46-out': dict(correct=True),
        })
        self.assertEqual(interactions([row], ('k46-out',))['k46-out']['arms'],
                         ('bf16', 'bf16-k46-out', 'fp16', 'k46-out'))

    def test_output_quality_collection_reports_summary_and_transitions(self):
        class Tokens:
            def decode(self, ids, skip_special_tokens):
                return ','.join(map(str, ids))

        ids = [1001] * 1536
        sample = dict(id='out_sample', ids=ids, max_new=2, eos=True, holdout=1)
        task = dict(id='out_sample', family='objective', expected=[], kind='list',
                    language='en', prompt='test')
        maps = {
            'normal': [16] + [6] * 11 + [4] * 52,
            'moved': [4] * 52 + [6] * 11 + [16],
            'guard': [16] + [6] * 63,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'runs'
            root.mkdir()
            tokenizer_path = Path(tmp) / 'tokenizer.json'
            tokenizer_path.write_text('fixture')
            for name, rows in (('inputs', [sample]), ('keys', [task])):
                (root / f'{name}.jsonl').write_text(json.dumps(rows[0]) + '\n')
            (root / 'manifest.json').write_text(json.dumps(manifest(root, tokenizer_path)))
            for arm in OUTPUT_ARMS:
                policy = arm.removeprefix('bf16-')
                cold = 0 if arm in ('bf16', 'fp16') else len(ids) - 1024
                modes = [maps['normal']] * 9
                if policy == 'k6-guard':
                    modes = [maps['guard']] * 9
                elif policy == 'k46-out':
                    modes = [maps['moved']] * 9
                if policy in ('k46', 'k46-control', 'k46-q', 'k46-out', 'k6-guard'):
                    packed = cold_bytes(policy, cold, len(ids) + 1, modes)
                elif policy == 'k6':
                    packed = ((cold + 63) // 64) * 9 * 8 * 13824
                else:
                    packed = cold * 9 * 16 * 104
                row = dict(id=sample['id'], arm=arm, ids=[11], prompt_tokens=len(ids),
                           cold_rows=cold, packed_cold_bytes=packed, page_modes=modes,
                           prompt_sha256=prompt_hash(ids), holdout=1, max_new=2, eos=True)
                (root / f'{arm}.jsonl').write_text(json.dumps(row) + '\n')

            results, review = collect(root, Tokens(), tokenizer_path, OUTPUT_ARMS)
            self.assertEqual(review, [])
            self.assertEqual(set(results[0]['pages_bf16_to_q4']), {'k46', 'k46-q', 'k46-out'})
            totals = score(results, review, {}, OUTPUT_ARMS)
            self.assertEqual(totals['all']['n'], 1)
            self.assertIn('k46-out_vs', totals['all'])

    def test_spread_quality_group_requires_new_query_span_and_reports_routes(self):
        class Tokens:
            def decode(self, ids, skip_special_tokens):
                return ','.join(map(str, ids))

        ids = [1001] * 1536
        sample = dict(id='spread_sample', ids=ids, max_new=2, eos=True, holdout=1)
        task = dict(id='spread_sample', family='objective', expected=[], kind='list',
                    language='en', prompt='test')
        normal = [16] + [6] * 11 + [4] * 52
        moved = [4] * 52 + [6] * 11 + [16]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'runs'
            root.mkdir()
            tokenizer_path = Path(tmp) / 'tokenizer.json'
            tokenizer_path.write_text('fixture')
            for name, rows in (('inputs', [sample]), ('keys', [task])):
                (root / f'{name}.jsonl').write_text(json.dumps(rows[0]) + '\n')
            (root / 'manifest.json').write_text(json.dumps(manifest(root, tokenizer_path)))
            for arm in SPREAD_ARMS:
                policy = arm.removeprefix('bf16-')
                cold = 0 if arm in ('bf16', 'fp16') else len(ids) - 1024
                visit = normal if policy in ('k46-first', 'k46-first-spread') else moved
                modes = [visit] * 9
                if policy in ('k46-out', 'k46-first', 'k46-spread', 'k46-first-spread'):
                    packed = cold_bytes(policy, cold, len(ids) + 1, modes)
                else:
                    packed = cold * 9 * 16 * 104 if cold else 0
                row = dict(id=sample['id'], arm=arm, ids=[11], prompt_tokens=len(ids),
                           cold_rows=cold, packed_cold_bytes=packed, page_modes=modes,
                           prompt_sha256=prompt_hash(ids), holdout=1, max_new=2, eos=True)
                if policy in ('k46-first', 'k46-first-spread'):
                    row['query_span'] = 8 if policy == 'k46-first' else 1023
                elif policy == 'k46-spread':
                    row['query_span'] = 1023
                (root / f'{arm}.jsonl').write_text(json.dumps(row) + '\n')

            results, review = collect(root, Tokens(), tokenizer_path, SPREAD_ARMS)
            self.assertEqual(review, [])
            self.assertEqual(set(results[0]['pages_bf16_to_q4']),
                             {'k46-out', 'k46-first', 'k46-spread', 'k46-first-spread'})
            totals = score(results, review, {}, SPREAD_ARMS)
            self.assertIn('k46-first_vs', totals['all'])
            for policy in ('k46-first', 'k46-spread', 'k46-first-spread'):
                path = root / f'{policy}.jsonl'
                recorded = json.loads(path.read_text())
                path.write_text(json.dumps({k: v for k, v in recorded.items() if k != 'query_span'}) + '\n')
                with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, 'mismatched run'):
                    index_rows([sample], [json.loads(path.read_text())], policy)
                recorded['query_span'] = 9 if policy == 'k46-first' else 1022
                with self.subTest(policy=policy, wrong_span=recorded['query_span']), self.assertRaisesRegex(ValueError, 'mismatched run'):
                    index_rows([sample], [recorded], policy)

    def test_tie_group_validates_early_query_metadata_and_reports_transitions(self):
        class Tokens:
            def decode(self, ids, skip_special_tokens):
                return ','.join(map(str, ids))

        ids = [1001] * 1536
        sample = dict(id='tie_sample', ids=ids, max_new=2, eos=True, holdout=1)
        task = dict(id='tie_sample', family='objective', expected=[], kind='list',
                    language='en', prompt='test')
        output = [16] + [6] * 11 + [4] * 52
        tied = [6, 16] + [6] * 10 + [4] * 52
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'runs'
            root.mkdir()
            tokenizer_path = Path(tmp) / 'tokenizer.json'
            tokenizer_path.write_text('fixture')
            for name, rows in (('inputs', [sample]), ('keys', [task])):
                (root / f'{name}.jsonl').write_text(json.dumps(rows[0]) + '\n')
            (root / 'manifest.json').write_text(json.dumps(manifest(root, tokenizer_path)))
            for arm in TIE_ARMS:
                policy = arm.removeprefix('bf16-')
                cold = 0 if arm in ('bf16', 'fp16') else len(ids) - 1024
                visit = tied if policy == 'k46-tie' else output
                modes = [visit] * 9
                packed = cold_bytes(policy, cold, len(ids) + 1, modes) if cold else 0
                row = dict(id=sample['id'], arm=arm, ids=[11], prompt_tokens=len(ids),
                           cold_rows=cold, packed_cold_bytes=packed, page_modes=modes,
                           prompt_sha256=prompt_hash(ids), holdout=1, max_new=2, eos=True)
                if policy == 'k46-tie':
                    row.update(query_span=8, early_query_span=1015, early_query_rows=8)
                (root / f'{arm}.jsonl').write_text(json.dumps(row) + '\n')

            results, review = collect(root, Tokens(), tokenizer_path, TIE_ARMS)
            self.assertEqual(review, [])
            self.assertEqual(set(results[0]['pages_bf16_to_q4']), {'k46-out', 'k46-tie'})
            self.assertEqual(results[0]['pages_bf16_k46_out_to_tie'],
                             validate_tie_transitions([output] * 9, [tied] * 9))
            self.assertEqual(results[0]['pages_k46_out_to_tie'],
                             validate_tie_transitions([output] * 9, [tied] * 9))
            totals = score(results, review, {}, TIE_ARMS)
            self.assertIn('k46-tie_vs', totals['all'])
            self.assertEqual(interactions(results, ('k46-out', 'k46-tie'))['k46-tie']['arms'],
                             ('bf16', 'bf16-k46-tie', 'fp16', 'k46-tie'))

            recorded = json.loads((root / 'k46-tie.jsonl').read_text())
            for change in (dict(query_span=9), dict(early_query_span=1014),
                           dict(early_query_rows=7)):
                bad = dict(recorded, **change)
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'mismatched run'):
                    index_rows([sample], [bad], 'k46-tie')
            stale = dict(recorded)
            stale.pop('early_query_rows')
            with self.assertRaisesRegex(ValueError, 'mismatched run'):
                index_rows([sample], [stale], 'k46-tie')

            direct_jump = [4] * 52 + [6] * 11 + [16]
            bf16_path = root / 'bf16-k46-tie.jsonl'
            bf16_row = json.loads(bf16_path.read_text())
            bf16_row['page_modes'] = [direct_jump] * 9
            bf16_path.write_text(json.dumps(bf16_row) + '\n')
            with self.assertRaisesRegex(ValueError, 'cannot jump directly'):
                collect(root, Tokens(), tokenizer_path, TIE_ARMS)


if __name__ == '__main__':
    unittest.main()
