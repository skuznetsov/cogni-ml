"""Freeze matched Dory2 chat inputs and score independent greedy continuations."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from k6_pages import (EARLY_ARMS, JOINT_ARMS, OUTPUT_ARMS, PAGE_ARMS, POLICIES, QUERY_SPAN_POLICIES,
                      SIGNED_ARMS, SPAN_POLICIES_WITH_METADATA, SPLIT_ARMS, SPREAD_ARMS, SPREAD_POLICIES,
                      TIE_ARMS, TWO_BLOCK_POLICIES, early_query_span,
                      cold_bytes, interactions, page_transitions, validate_joint_transitions,
                      validate_logit_choice, validate_logit_selection, validate_signed_choice,
                      validate_signed_choice_fields, validate_tie_transitions)

ARMS = ('bf16', 'fp16', 'p6')
TAIL_ARMS = (*ARMS, 'tail', 'sink')
NATIVE_ARMS = ('bf16', 'fp16', 'p8-tail', 'k6')
STOP = (2, 11)
HOT = 1024
PACKED_ARMS = frozenset((*NATIVE_ARMS[2:], *OUTPUT_ARMS[2:], *SPREAD_ARMS[2:],
                         *TIE_ARMS[2:], *JOINT_ARMS[2:], *SPLIT_ARMS[2:], *EARLY_ARMS[2:],
                         *SIGNED_ARMS[2:]))
KNOWN_ARMS = PACKED_ARMS.union(TAIL_ARMS)
REFINEMENT_ARMS = (TIE_ARMS, JOINT_ARMS, SPLIT_ARMS)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prompt_hash(ids):
    return digest(','.join(map(str, ids)).encode())


def review_id(case, text):
    return digest((case + '\0' + text).encode())[:20]


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON field')
    return obj


def parse(text):
    return json.loads(text, object_pairs_hook=unique_object)


def answer(kind, expected, text):
    text = text.strip()
    if kind == 'literal':
        return text == expected
    if kind == 'integer':
        return bool(re.fullmatch(r'[+-]?[0-9]+', text)) and int(text) == expected
    if kind == 'list':
        return bool(re.fullmatch(r'[+-]?[0-9]+(?:\s*,\s*[+-]?[0-9]+)*', text)) and (
            list(map(int, text.split(','))) == expected)
    if kind == 'json':
        try:
            return json.dumps(parse(text), sort_keys=True) == json.dumps(expected, sort_keys=True)
        except ValueError:
            return False
    raise ValueError(f'unknown answer kind {kind}')


def classify(old, new):
    if old:
        return 'both_correct' if new else 'introduced'
    return 'fixed' if new else 'both_wrong'


def stopped(row):
    return row['eos'] and row['ids'][-1] in STOP


def decode(tokenizer, row):
    ids = row['ids'][:-1] if stopped(row) else row['ids']
    return tokenizer.decode(ids, skip_special_tokens=False)


def index_rows(samples, rows, arm):
    if arm not in KNOWN_ARMS or not samples or len(samples) != len(rows):
        raise ValueError(f'incomplete or unknown arm {arm}')
    indexed = {}
    for sample, row in zip(samples, rows):
        case = sample['id']
        n = len(sample['ids'])
        sink = int(arm == 'sink')
        cold = n - HOT - sink if arm not in ('bf16', 'fp16') else 0
        heads = cold * 9 * 16  # Nine slots, eight K and eight V heads per row.
        metadata = dict(arm=arm, id=case, prompt_tokens=n, cold_rows=cold,
                        packed_cold_bytes=heads * 104,
                        prompt_sha256=prompt_hash(sample['ids']),
                        **{k: sample[k] for k in ('holdout', 'eos', 'max_new')})
        if arm in ('tail', 'sink'):
            count = row.get('tail_exceptions')
            if type(count) is not int or not 0 <= count <= heads * 128:
                raise ValueError(f'{arm} {case}: invalid exception count')
            # UInt16 count per head and one UInt8 channel + FP16 value per exception.
            metadata.update(sink_rows=sink, packed_cold_bytes=heads * 106 + count * 3)
        elif arm.removeprefix('bf16-') in POLICIES:
            policy = arm.removeprefix('bf16-')
            size = cold_bytes(policy, cold, n + sample['max_new'] - 1, row.get('page_modes'))
            metadata.update(packed_cold_bytes=size)
            if policy in SPAN_POLICIES_WITH_METADATA:
                query_span = 1024 - sample['holdout'] if policy in SPREAD_POLICIES else 8
                metadata.update(query_span=query_span)
                if policy in TWO_BLOCK_POLICIES:
                    metadata.update(early_query_span=early_query_span(policy, HOT - sample['holdout']),
                                    early_query_rows=8)
        elif arm in ('k6', 'bf16-k6'):
            # A partial final page still occupies all eight head records in every slot.
            metadata.update(packed_cold_bytes=((cold + 63) // 64) * 9 * 8 * 13824)
        elif arm == 'p8-tail':
            compact = row.get('compact_slots')
            if type(compact) is not int or not 0 <= compact <= 9:
                raise ValueError(f'{arm} {case}: invalid compact slot count')
            # Cold payload excludes the shared 256-entry Float32 table.
            metadata.update(packed_cold_bytes=cold * (compact * 2304 + (9 - compact) * 2560))
        if arm.removeprefix('bf16-') == 'k46-logit':
            if type(sample['holdout']) is not int or sample['holdout'] != 1:
                raise ValueError(f'{arm} {case}: logit choice requires holdout=1')
            validate_logit_choice(row.get('logit_choice'), expected_token=sample['ids'][-1])
        elif arm.removeprefix('bf16-') == 'k46-signed':
            if (type(sample['holdout']) is not int or sample['holdout'] != 1
                    or type(sample['max_new']) is not int or sample['max_new'] < 3):
                raise ValueError(f'{arm} {case}: signed choice requires holdout=1 and max_new>=3')
            validate_signed_choice_fields(row.get('signed_choice'),
                                          expected_input=sample['ids'][-1],
                                          page_count=len(row['page_modes'][0]))
        elif 'logit_choice' in row:
            raise ValueError(f'{arm} {case}: stale logit choice metadata')
        if arm.removeprefix('bf16-') != 'k46-signed' and 'signed_choice' in row:
            raise ValueError(f'{arm} {case}: stale signed choice metadata')
        if case in indexed or n <= HOT + sink or any(
                type(row.get(k)) is not type(v) or row[k] != v for k, v in metadata.items()):
            raise ValueError(f'{arm} {case}: mismatched run')
        if arm.removeprefix('bf16-') not in TWO_BLOCK_POLICIES and (
                'early_query_span' in row or 'early_query_rows' in row):
            raise ValueError(f'{arm} {case}: stale early query metadata')
        ids = row['ids']
        if (not isinstance(ids, list) or not 0 < len(ids) <= sample['max_new']
                or any(type(i) is not int or not 0 <= i < 131072 for i in ids)
                or (row['eos'] and any(i in STOP for i in ids[:-1]))
                or (len(ids) < sample['max_new'] and not stopped(row))):
            raise ValueError(f'{arm} {case}: invalid or incomplete generation')
        if arm in PACKED_ARMS and sample['holdout'] == 0 and len(ids) == 1:
            raise ValueError(f'{arm} {case}: no decode step after packing')
        indexed[case] = row
    return indexed


def chat(prompt):
    return ('<|im_start|>system\n<|im_end|>\n<|im_start|>user\n' + prompt
            + '<|im_end|>\n<|im_start|>assistant\n<think></think>')


def lines(path):
    return [parse(line) for line in path.read_text().splitlines()]


def dump(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def manifest(root, tokenizer_path):
    return {p.name: digest(p.read_bytes()) for p in
            (root / 'inputs.jsonl', root / 'keys.jsonl', tokenizer_path)}


def write_tasks(root, tokenizer, tokenizer_path, tasks, extended=False):
    samples = []
    for task in tasks:
        text = chat(task['prompt'])
        encoding = tokenizer.encode(text, add_special_tokens=False)
        ids = encoding.ids
        if extended and len(ids) < 8192:
            raise ValueError(f"{task['id']}: short length probe")
        if len(ids) <= HOT or not task['evidence']:
            raise ValueError(f"{task['id']}: missing cold evidence")
        boundary = encoding.offsets[len(ids) - HOT][0]
        for fact in task['evidence']:
            if not fact or text.count(fact) != 1 or text.index(fact) + len(fact) > boundary:
                raise ValueError(f"{task['id']}: ambiguous or hot evidence {fact!r}")
        samples.append(dict(id=task['id'], ids=ids, max_new=task['max_new'], holdout=1, eos=True))
    root.mkdir()
    for name, rows in [('inputs', samples), ('keys', tasks)]:
        with (root / f'{name}.jsonl').open('x') as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
    dump(root / 'manifest.json', manifest(root, tokenizer_path))
    print(f"{len(samples)} prompts, {sum(len(s['ids']) for s in samples)} input tokens per arm")


def prepare(root, tokenizer, tokenizer_path, extended=False, fresh=False):
    if fresh:
        import p6_fresh
        import p6_fresh_prose

        tasks = p6_fresh.tasks(tokenizer) + p6_fresh_prose.tasks(tokenizer)
        expected_size = 24
    else:
        import p6_tasks
        import p6_prose

        tasks = p6_tasks.tasks(tokenizer, extended=extended)
        if not extended:
            tasks.extend(p6_prose.tasks(tokenizer))
        expected_size = 6 if extended else 38
    if (len(tasks) != expected_size
            or sum(t['kind'] == 'rubric' for t in tasks) != (0 if extended else 8)
            or any(len({t[k] for t in tasks}) != len(tasks) for k in ('id', 'prompt'))):
        raise ValueError('unexpected task inventory')
    write_tasks(root, tokenizer, tokenizer_path, tasks, extended=extended)


def collect(root, tokenizer, tokenizer_path, arms=ARMS):
    from p6_prose import CHECKS

    if manifest(root, tokenizer_path) != parse((root / 'manifest.json').read_text()):
        raise ValueError('changed tokenizer or frozen inputs')
    samples = lines(root / 'inputs.jsonl')
    keys = lines(root / 'keys.jsonl')
    if [s['id'] for s in samples] != [k['id'] for k in keys]:
        raise ValueError('keys do not match prompts')
    runs = {arm: index_rows(samples, lines(root / f'{arm}.jsonl'), arm) for arm in arms}
    results, review = [], []
    for task in keys:
        case = task['id']
        outputs, candidates = {}, {}
        for arm in arms:
            row = runs[arm][case]
            text = decode(tokenizer, row)
            info = dict(text=text, stopped=stopped(row))
            if task['kind'] == 'rubric':
                key = review_id(case, text)
                info['key'] = key
                candidates[key] = dict(key=key, text=text)
            else:
                info['correct'] = info['stopped'] and answer(task['kind'], task['expected'], text)
            outputs[arm] = info
        if candidates:
            if case in CHECKS:
                fields = CHECKS[case]
            else:
                from p6_fresh_prose import CHECKS as fresh_checks
                fields = fresh_checks[case]
            review.append(dict(id=case, prompt=task['prompt'], rubric=task['expected'],
                               fields=fields,
                               candidates=[candidates[k] for k in sorted(candidates)]))
        result = dict(id=case, family=task['family'], expected=task['expected'],
                      kind=task['kind'], language=task['language'], outputs=outputs)
        if arms in (PAGE_ARMS, OUTPUT_ARMS, SPREAD_ARMS, *REFINEMENT_ARMS, EARLY_ARMS, SIGNED_ARMS):
            if arms == SPREAD_ARMS:
                policies = ('k46-out', *QUERY_SPAN_POLICIES)
            elif arms == OUTPUT_ARMS:
                policies = ('k46', 'k46-q', 'k46-out')
            elif arms == EARLY_ARMS:
                policies = ('k46-out', 'k46-early', 'k46-logit')
            elif arms == SIGNED_ARMS:
                policies = ('k46-out', 'k46-early', 'k46-signed')
            elif arms in REFINEMENT_ARMS:
                policies = ('k46-out', arms[-1])
            else:
                policies = ('k46', 'k46-q')
            for policy in policies:
                result.setdefault('pages_bf16_to_q4', {})[policy] = page_transitions(
                    runs['bf16-' + policy][case]['page_modes'], runs[policy][case]['page_modes'])
            if arms in REFINEMENT_ARMS:
                # Split uses an earlier seed. Its per-head quota check belongs
                # in the probe audit, not against the late k46-out baseline.
                check = {JOINT_ARMS: validate_joint_transitions, TIE_ARMS: validate_tie_transitions,
                         SPLIT_ARMS: page_transitions}[arms]
                for prefix in ('bf16-', ''):
                    label = 'pages_' + prefix.replace('-', '_') + 'k46_out_to_' + arms[-1].removeprefix('k46-')
                    result[label] = check(runs[prefix + 'k46-out'][case]['page_modes'],
                                          runs[prefix + arms[-1]][case]['page_modes'])
            if arms == EARLY_ARMS:
                for prefix in ('bf16-', ''):
                    selected = runs[prefix + 'k46-logit'][case]
                    validate_logit_selection(
                        selected['logit_choice'], selected['page_modes'], selected['ids'],
                        runs[prefix + 'k46-early'][case]['page_modes'],
                        runs[prefix + 'k46-early'][case]['ids'],
                        runs[prefix + 'k46-out'][case]['page_modes'],
                        runs[prefix + 'k46-out'][case]['ids'])
                    dense_arm = 'bf16' if prefix else 'fp16'
                    if selected['logit_choice']['top'] != runs[dense_arm][case]['ids'][0]:
                        raise ValueError(f"{prefix or 'q4'} k46-logit {case}: dense top token differs from frozen control")
                result['logit_choice'] = {
                    'bf16': runs['bf16-k46-logit'][case]['logit_choice'],
                    'q4': runs['k46-logit'][case]['logit_choice'],
                }
            if arms == SIGNED_ARMS:
                for prefix in ('bf16-', ''):
                    selected = runs[prefix + 'k46-signed'][case]
                    early = runs[prefix + 'k46-early'][case]
                    out = runs[prefix + 'k46-out'][case]
                    winner, expected_modes = validate_signed_choice(
                        selected['signed_choice'], early['page_modes'], out['page_modes'],
                        expected_input=samples[len(results)]['ids'][-1])
                    if selected['page_modes'] != expected_modes:
                        raise ValueError(f"{prefix or 'q4'} k46-signed {case}: materialized winner map differs")
                    dense_arm = 'bf16' if prefix else 'fp16'
                    dense_ids = runs[dense_arm][case]['ids']
                    choice = selected['signed_choice']
                    dense_prefix = dense_ids[:3]
                    if choice['top'][:len(dense_prefix)] != dense_prefix:
                        raise ValueError(f"{prefix or 'q4'} k46-signed {case}: dense top tokens differ from frozen control before EOS")
                    if winner == 0 and selected['ids'] != early['ids']:
                        raise ValueError(f"{prefix or 'q4'} k46-signed {case}: equal-seed tokens differ from early arm")
                result['signed_choice'] = {
                    'bf16': runs['bf16-k46-signed'][case]['signed_choice'],
                    'q4': runs['k46-signed'][case]['signed_choice'],
                }
        results.append(result)
    return results, review


def paired(trials, arms=ARMS):
    def compare(base, candidate):
        cells = Counter(classify(t[base], t[candidate]) for t in trials)
        return {k: cells[k] for k in ('fixed', 'introduced', 'both_correct', 'both_wrong')}

    stats = dict(n=len(trials), correct={a: sum(t[a] for t in trials) for a in arms})
    for i, candidate in enumerate(arms[2:], 2):
        stats[f'{candidate}_vs'] = {base: compare(base, candidate) for base in arms[:i]}
    stats['fp16_vs_bf16'] = compare('bf16', 'fp16')
    return stats


def summarize(rows, arms=ARMS):
    stats = paired([{a: r['outputs'][a]['correct'] for a in arms} for r in rows], arms)
    stats['capped'] = {a: sum(not r['outputs'][a]['stopped'] for r in rows) for a in arms}
    for i, candidate in enumerate(arms[2:], 2):
        stats[f'{candidate}_text_changes'] = {
            a: sum(r['outputs'][a]['text'] != r['outputs'][candidate]['text'] for r in rows)
            for a in arms[:i]}
    return stats


def score(results, review, grades, arms=ARMS):
    required = {c['key']: len(item['fields']) for item in review for c in item['candidates']}
    if not isinstance(grades, dict) or set(grades) != set(required):
        raise ValueError('expected exactly one grade per distinct blinded response')
    for key, grade in grades.items():
        if (not isinstance(grade, dict) or type(grade.get('correct')) is not bool
                or not isinstance(grade.get('fields'), list) or len(grade['fields']) != required[key]
                or any(type(v) is not bool for v in grade['fields'])
                or not isinstance(grade.get('reason'), str) or not grade['reason'].strip()):
            raise ValueError(f'invalid review grade for {key}')
    checks = []
    for row in results:
        if row['kind'] == 'rubric':
            for info in row['outputs'].values():
                info.update({k: grades[info['key']][k] for k in ('correct', 'fields', 'reason')})
            checks.extend(dict(zip(arms, values)) for values in zip(
                *(row['outputs'][a]['fields'] for a in arms), strict=True))
    groups = {'all': results, 'objective': [r for r in results if r['kind'] != 'rubric'],
              'prose': [r for r in results if r['kind'] == 'rubric']}
    for family in sorted({r['family'] for r in groups['objective']}):
        groups[family] = [r for r in groups['objective'] if r['family'] == family]
    for language in sorted({r['language'] for r in results}):
        groups[language] = [r for r in results if r['language'] == language]
    totals = {group: summarize(rows, arms) for group, rows in groups.items()}
    if checks:
        totals['prose_fields'] = paired(checks, arms)
    return totals


def selected_arms(args):
    if getattr(args, 'signed_kv', False):
        return SIGNED_ARMS
    if getattr(args, 'early_kv', False):
        return EARLY_ARMS
    if getattr(args, 'split_kv', False):
        return SPLIT_ARMS
    if getattr(args, 'joint_kv', False):
        return JOINT_ARMS
    if getattr(args, 'tie_kv', False):
        return TIE_ARMS
    if args.spread_kv:
        return SPREAD_ARMS
    if args.output_kv:
        return OUTPUT_ARMS
    if args.page_kv:
        return PAGE_ARMS
    if args.native_kv:
        return NATIVE_ARMS
    if args.tails:
        return TAIL_ARMS
    return ARMS


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'prepare-8k', 'prepare-fresh', 'blind', 'score'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('--verdicts', type=Path, help='map of blinded keys to correct, fields and reason')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--tails', action='store_true', help='also compare P6-Tail and P6-Tail + Sink')
    modes.add_argument('--native-kv', action='store_true', help='compare native P8-Tail and K6/V6 with BF16 and FP16 KV')
    modes.add_argument('--page-kv', action='store_true', help='cross BF16 and Q4_K_M weights with native page policies')
    modes.add_argument('--output-kv', action='store_true', help='also compare output-weight-selected pages with BF16 and Q4_K_M weights')
    modes.add_argument('--spread-kv', action='store_true', help='compare matched output-query and first-page-priority policies')
    modes.add_argument('--split-kv', action='store_true', help='propose on eight earlier queries and validate on the final eight')
    modes.add_argument('--joint-kv', action='store_true', help='compare independent and joint page scoring')
    modes.add_argument('--tie-kv', action='store_true', help='compare output scoring with the early-query tie-break policy')
    modes.add_argument('--early-kv', action='store_true', help='compare early-query page scores and dense-margin logit selection')
    modes.add_argument('--signed-kv', action='store_true', help='compare measured signed-gap swap selection with early and output page maps')
    args = parser.parse_args()
    arms = selected_arms(args)
    root = args.directory
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.action.startswith('prepare'):
        prepare(root, tokenizer, args.tokenizer, extended=args.action == 'prepare-8k',
                fresh=args.action == 'prepare-fresh')
        return
    results, review = collect(root, tokenizer, args.tokenizer, arms)
    if args.action == 'blind':
        dump(root / 'review.json', review)
        return
    if review and (not args.verdicts or parse((root / 'review.json').read_text()) != review):
        parser.error('supply verdicts for the current blinded review')
    totals = score(results, review, parse(args.verdicts.read_text()) if args.verdicts else {}, arms)
    if arms in (PAGE_ARMS, OUTPUT_ARMS, SPREAD_ARMS, *REFINEMENT_ARMS, EARLY_ARMS, SIGNED_ARMS):
        if arms in REFINEMENT_ARMS:
            policies = ('k46-out', arms[-1])
            page_policies = policies
        elif arms == EARLY_ARMS:
            policies = page_policies = ('k46-out', 'k46-early', 'k46-logit')
        elif arms == SIGNED_ARMS:
            policies = page_policies = ('k46-out', 'k46-early', 'k46-signed')
        elif args.spread_kv:
            policies = ('k46-out', *QUERY_SPAN_POLICIES)
            page_policies = policies
        elif args.output_kv:
            policies = ('k6', 'k46', 'k46-q', 'k46-out')
            page_policies = ('k46', 'k46-q', 'k46-out')
        else:
            policies = ('k6', 'k46', 'k46-q')
            page_policies = ('k46', 'k46-q')
        totals['weight_kv'] = interactions(results, policies)
        totals['pages_bf16_to_q4'] = {}
        for policy in page_policies:
            transitions = Counter()
            for row in results:
                transitions.update(row['pages_bf16_to_q4'][policy])
            totals['pages_bf16_to_q4'][policy] = dict(transitions)
        if arms in REFINEMENT_ARMS:
            for prefix in ('pages_bf16_', 'pages_'):
                label = prefix + 'k46_out_to_' + arms[-1].removeprefix('k46-')
                transitions = Counter()
                for row in results:
                    transitions.update(row[label])
                totals[label] = dict(transitions)
        if arms == SIGNED_ARMS:
            totals['signed_winners'] = {
                weight: dict(sorted(Counter(row['signed_choice'][weight]['winner'] for row in results).items()))
                for weight in ('bf16', 'q4')}
        if arms == EARLY_ARMS:
            totals['logit_winners'] = {
                weight: {winner: sum(row['logit_choice'][weight]['winner'] == winner for row in results)
                         for winner in ('k46-early', 'k46-out')}
                for weight in ('bf16', 'q4')}
    dump(root / 'results.json', dict(summary=totals, cases=results))
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
