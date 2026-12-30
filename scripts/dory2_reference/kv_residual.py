"""Score cold Dory2 KV at the attention output, before the output projection.

Each KV head serves a disjoint group of three query heads. Squared output
error is therefore additive over KV heads, even though the softmax itself
is nonlinear. A policy chooses a single encoding for both K and V of a head
over the full cold prefix. The donor always uses independent P8.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

import numpy as np

FIRST = (2, 3, 4)
SECOND = (5, 6, 7)
SLOTS = FIRST + SECOND
ROWS = 4096


def require(condition, why):
    if not condition:
        raise ValueError(why)


def attention(q, kv):
    """Causal FP64 reference for the last len(q) queries of a single visit."""
    steps, rows = len(q), len(kv)
    require(q.shape == (steps, 24, 128) and kv.shape == (rows, 2, 8, 128)
            and 0 < steps <= rows and np.isfinite(q).all() and np.isfinite(kv).all(),
            "Invalid GQA input")
    queries = q.astype('d').reshape(steps, 8, 3, 128).transpose(1, 0, 2, 3)
    keys, values = kv.astype('d').transpose(1, 2, 0, 3)
    scores = (queries.reshape(8, -1, 128) @ keys.transpose(0, 2, 1)) / math.sqrt(128)
    for t in range(steps):
        scores[:, 3*t:3*t+3, rows-steps+t+1:] = -np.inf
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    output = (probs / probs.sum(axis=-1, keepdims=True)) @ values
    return output.reshape(8, steps, 3, 128).transpose(1, 0, 2, 3).reshape(steps, 24, 128)


def head_sse(output, reference):
    diff = np.subtract(output, reference, dtype='d').reshape(-1, 8, 384)
    return np.sum(diff**2, axis=(0, 2)).tolist()


def choose(arms, budget):
    """Minimum cost at or below budget. Keep only the best error at each cost."""
    states = {0: (0., ())}
    for h in range(len(next(iter(arms.values()))[1])):
        following = {}
        for name, (cost, errors) in arms.items():
            for used, (_, path) in states.items():
                error = math.fsum(arms[m][1][j] for j, m in enumerate(path + (name,)))
                if error <= budget and (used + cost not in following or error < following[used + cost][0]):
                    following[used + cost] = error, path + (name,)
        states = following
    require(states, 'No encoding satisfies this budget')
    cost = min(states)
    # Any one-unit difference in the objective costs at least two cold
    # vectors per prompt. At equal payload size avoid storing a selector
    # map if a uniform encoding also meets the bound.
    count = len(next(iter(arms.values()))[1])
    uniform = [(math.fsum(errors), (name,) * count)
               for name, (unit, errors) in arms.items()
               if unit * count == cost and math.fsum(errors) <= budget]
    return cost, *(min(uniform) if uniform else states[cost])


def matched(arms, modes):
    require(len(modes) == len(arms['p8'][1]), 'Incomplete head map')
    cost = sum(arms[m][0] for m in modes)
    error = math.fsum(arms[m][1][i] for i, m in enumerate(modes))
    return cost, error, error <= math.fsum(arms['p8'][1])


def size_per_vector(mode, path, cold):
    """Actual packed record size, including moments and any exception data."""
    size, remainder = divmod(path.stat().st_size, cold * 16)
    require(not remainder, 'Misaligned payload')
    if mode == 'p8':
        require(size in (144, 160), 'Invalid native P8 record')
    else:
        match = re.fullmatch(r'p([234])x(\d+)', mode)
        require(match and int(match[2]) <= 120 and size == 8 + 16*int(match[1]) + 3*int(match[2]),
                'Invalid residual record')
    return size


def score(src, packed, cold, emit=None, *, emit_modes=('p8', 'p2x0', 'p3x0', 'p4x0'), split_p4=False):
    """Score both visits and validate the reference against the captured Metal rows."""
    steps, rem = divmod((src / 'slot2.q').stat().st_size, 24 * 128 * 4)
    require(not rem and steps in (12, 16) and 0 < cold <= ROWS-steps, 'Invalid prefix or query count')
    targets = tuple(i for i in SLOTS if (packed / f'slot{i}.p2x0.packed').exists())
    require(targets in (FIRST, SECOND), 'Unpaired or incomplete residual slots')
    modes = sorted(p.name.split('.')[1] for p in packed.glob(f'slot{targets[0]}.*.packed'))
    require('p8' in modes and all(f'p{i}x0' in modes for i in (2, 3, 4)), 'Incomplete experiment')
    require(not emit or set(emit_modes) <= set(modes), 'Requested replay mode missing')
    metadata = json.loads((src / 'metadata.json').read_text())
    require(metadata['query_steps'] == steps and metadata['context_tokens'] == ROWS
            and metadata['captured_vs_ordinary_logits_bitwise_equal'] is True, 'Invalid capture')
    for i in SLOTS:
        for kind in ('kv', 'q', 'out'):
            filename = f'slot{i}.{kind}'
            require(hashlib.sha256((src / filename).read_bytes()).hexdigest()
                    == metadata['artifacts_sha256'][filename], f'Capture hash mismatch for {filename}')
    rows = {}
    for i in SLOTS:
        prefix = f'slot{i}'
        kv = np.fromfile(src / (prefix+'.kv'), '<f2').reshape(ROWS, 2, 8, 128)
        qpath = src / (prefix+'.q')
        q = np.fromfile(qpath, '<f4').reshape(steps, 24, 128)
        native = np.fromfile(src / (prefix+'.out'), '<f4').reshape(steps, 24, 128)
        reference = attention(q, kv)
        energy = float(np.sum(reference**2))
        oracle = np.linalg.norm(reference-native) / math.sqrt(energy)
        require(oracle < 1e-5, f'CPU oracle diverged from captured slot {i}')
        arms = {'fp16': (256, [0.]*8)}
        digests = {}
        for mode in modes if i in targets else ['p8']:
            stem = prefix + '.' + mode
            payload = packed / (stem+'.packed')
            cost = size_per_vector(mode, payload, cold)
            decoded = packed / (stem+'.f16')
            kv[:cold] = np.fromfile(decoded, '<f2').reshape(cold, 2, 8, 128)
            output = attention(q, kv)
            arms[mode] = (cost, head_sse(output, reference))
            digests[mode] = [hashlib.sha256(f.read_bytes()).hexdigest() for f in (payload, decoded)]
            if emit and i in targets and mode in emit_modes:
                dest = emit / mode
                dest.mkdir(parents=True, exist_ok=True)
                # The replay driver names the three physical layers 2..4.
                replay_slot = FIRST[targets.index(i)]
                kv.tofile(dest / f'slot{replay_slot}.kv')
                shutil.copyfile(qpath, dest / f'slot{replay_slot}.q')
        if split_p4 and i in targets:
            # Keep the other operand at independent P8. The per-vector
            # average cost is exact here because both record widths are even.
            shape = (cold, 2, 8, 128)
            p8 = np.fromfile(packed / f'{prefix}.p8.f16', '<f2').reshape(shape)
            for mode in ('p4x0', 'p4x4', 'p4x16', 'p4x32'):
                if mode not in arms:
                    continue
                alt = np.fromfile(packed / f'{prefix}.{mode}.f16', '<f2').reshape(shape)
                cost = (arms[mode][0] + arms['p8'][0]) // 2
                for channel, label in enumerate(('k', 'v')):
                    kv[:cold] = p8
                    kv[:cold, channel] = alt[:, channel]
                    arms[label + mode[1:]] = (cost, head_sse(attention(q, kv), reference))
        rows[str(i)] = dict(oracle=oracle, energy=energy, arms=arms, hashes=digests)
    return dict(fixture=src.name, targets=targets, ids=metadata['ids_used_sha256'], cold=cold, steps=steps, slots=rows)


def fit(records):
    """Freeze policies on designated prompts only. Never use evaluation rows."""
    require(records and len({r['fixture'] for r in records}) == len(records), 'Duplicate or empty fit')
    require(len({r['ids'] for r in records}) == len(records), 'Duplicate prompt')
    require(len({(r['cold'], r['steps']) for r in records}) == 1, 'Mismatched shape')
    targets = records[0]['targets']
    require(all(r['targets'] == targets for r in records), 'Mixed residual directions')
    result = {}
    for i in targets:
        slots = [r['slots'][str(i)]['arms'] for r in records]
        require(all(s.keys() == slots[0].keys() for s in slots), 'Mismatched modes')
        pooled = {m: (sum(s[m][0] for s in slots),
                      [sum(s[m][1][h] for s in slots) for h in range(8)]) for m in slots[0]}
        result[str(i)] = choose(pooled, math.fsum(pooled['p8'][1]))[2]
    return dict(targets=targets, training=[r['fixture'] for r in records], ids=[r['ids'] for r in records],
                cold=records[0]['cold'], steps=records[0]['steps'], policy=result)


def report(record, policy):
    """Charge both visits and both FP16 suffixes. Mixed slots use 8 selector bytes."""
    cold, slots = record['cold'], record['slots']
    require((record['steps'], cold) == (policy['steps'], policy['cold']), 'Incompatible policy')
    targets = tuple(record['targets'])
    require(targets in (FIRST, SECOND) and targets == tuple(policy['targets']), 'Incompatible residual direction')
    donors = SECOND if targets == FIRST else FIRST
    hot_bytes = (ROWS-cold) * 4096 * 6
    base = sum(slots[str(i)]['arms']['p8'][0] * cold * 16 for i in donors)
    energy = sum(slots[str(i)]['energy'] for i in targets)
    donor_sse = sum(sum(slots[str(i)]['arms']['p8'][1]) for i in donors)
    both_energy = energy + sum(slots[str(i)]['energy'] for i in donors)
    rows = {}
    for label in [*slots[str(targets[0])]['arms'], 'frozen', 'oracle']:
        total = base
        error = 0.
        ratios = []
        passes = []
        selected = {}
        for i in targets:
            arms = slots[str(i)]['arms']
            budget = math.fsum(arms['p8'][1])
            if label == 'frozen':
                modes = policy['policy'][str(i)]
            elif label == 'oracle':
                modes = choose(arms, budget)[2]
            else:
                modes = [label] * 8
            cost, sse, feasible = matched(arms, modes)
            passes.append(feasible)
            total += cost * 2 * cold + (8 if len(set(modes)) > 1 else 0)
            error += sse
            require(budget > 0, 'Zero P8 reference error')
            ratios.append(math.sqrt(sse / budget))
            selected[str(i)] = modes
        rows[label] = dict(cold_bytes=total, total_bytes=total+hot_bytes,
                           relative_l2=math.sqrt(error/energy), paired_l2=math.sqrt((error+donor_sse)/both_energy),
                           vs_p8=ratios, within_budget=all(passes), selection=selected)
    return dict(fixture=record['fixture'], targets=targets, held_out=record['ids'] not in policy['ids'],
                donor_bytes=base, hot_bytes=hot_bytes, results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    scoring = commands.add_parser('score')
    scoring.add_argument('capture', type=Path)
    scoring.add_argument('packed', type=Path)
    scoring.add_argument('cold', type=int)
    scoring.add_argument('--emit', type=Path, help='Write reconstructed FP16 inputs for Metal replay')
    scoring.add_argument('--emit-modes', default='p8,p2x0,p3x0,p4x0', help='Comma-separated replay formats')
    scoring.add_argument('--split-p4', action='store_true', help='Also apply P4 to K or V alone, with its mate in P8')
    fitting = commands.add_parser('fit')
    fitting.add_argument('scores', nargs='+', type=Path)
    reporting = commands.add_parser('report')
    reporting.add_argument('policy', type=Path)
    reporting.add_argument('scores', nargs='+', type=Path)
    args = parser.parse_args()
    if args.action == 'score':
        data = score(args.capture, args.packed, args.cold, args.emit,
                     emit_modes=args.emit_modes.split(','), split_p4=args.split_p4)
    else:
        records = [json.loads(f.read_text()) for f in args.scores]
        if args.action == 'fit':
            data = fit(records)
        else:
            policy = json.loads(args.policy.read_text())
            data = [report(r, policy) for r in records]
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
