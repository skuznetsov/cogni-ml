"""Budgeted P4/P6/P8 cold KV experiment for nine Dory2 attention visits.

Fit on the causal prefix only. Score sealed records on unseen suffix queries.
The CPU planner targets the 4K capture, the byte ceiling describes 256 Ki tokens.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from kv_layer_diff import Capture, SLOTS
from kv_residual import attention, require
from kv_value import COLD, PREFIX, ROWS, checked, digest, probabilities

BITS = (4, 6, 8)
PLANNERS = ('isolated', 'grouped-local', 'grouped', 'joint')
BLOCK = 32
HOT = ROWS - COLD
FULL = 262144 - HOT
CAP = 3 * 2**30
LUT_BYTES = 336 * 4
PAGE = 16384
UNIT = BLOCK * 32
FIXED = len(SLOTS)*HOT*4096 + LUT_BYTES


def layout_bytes(rows, units):
    """One visit. Count the duplicate position-zero record and its exact header."""
    require(0 < rows <= FULL and rows % BLOCK == 0 and 0 <= units <= 2*rows*16//BLOCK,
            'Invalid mixed KV allocation')
    return 4096 + rows*16*76 + (rows*16//BLOCK)*4 + units*UNIT


def budget(rows):
    """Reserve a separate aligned LUT and equal page-rounded buffers per slot."""
    layout_bytes(rows, 0)
    slot_cap = ((CAP - PAGE)//len(SLOTS)//PAGE)*PAGE - HOT*4096
    return ((slot_cap-layout_bytes(FULL, 0))//UNIT)*rows//FULL


def projected_bytes(units=None):
    cold = layout_bytes(FULL, budget(FULL) if units is None else units)
    return PAGE + len(SLOTS)*(HOT*4096 + ((cold+PAGE-1)//PAGE)*PAGE)


def allocate(costs, units):
    """Exact three-choice knapsack with linear storage, including nonconvex gains.

    A concave block has two decreasing marginal gains, so a stable global
    sort preserves precedence. Among increasing-gain blocks at most one
    P6 is needed. Given two such P6 blocks, moving the smaller first gain
    to the other block's second upgrade strictly improves the objective.
    Enumerate counts of P8 pairs and handle the possible singleton by
    prefix/suffix maxima. Non-positive individual upgrades can be omitted.
    """
    require(costs.shape[-1:] == (3,) and costs.size and np.isfinite(costs).all()
            and (costs >= 0).all() and 0 <= units <= 2*costs.size//3, 'Invalid mixed KV costs')
    flat = costs.astype('d', copy=False).reshape(-1, 3)
    gain = flat[:, :-1] - flat[:, 1:]
    concave = gain[:, 0] >= gain[:, 1]
    ids = np.flatnonzero(concave)
    single = gain[ids].ravel()
    order = np.argsort(-single, kind='stable')
    order = order[single[order] > 0]
    singles = np.r_[0., np.cumsum(single[order])]
    # A non-positive pair also has a negative first gain.
    total = flat[:, 0] - flat[:, 2]
    pairs = np.flatnonzero(~concave & (total > 0))
    pairs = pairs[np.argsort(-total[pairs], kind='stable')]
    first = gain[pairs, 0]
    prefix_sum = np.r_[0., np.cumsum(total[pairs])]
    k = np.arange(min(len(pairs), units//2) + 1)
    left = np.minimum(units - 2*k, len(order))
    score = prefix_sum[k] + singles[left]
    best = int(np.argmax(score))
    count, take, extra = best, int(left[best]), None
    # For k pairs plus one P6, use a remaining first gain, or undo the
    # weakest second gain among the best k+1 pairs.
    k = k[(2*k < units) & (k < len(pairs))]
    if len(k):
        unselected = np.maximum.accumulate(first[::-1])[::-1]
        undo = first - total[pairs]
        selected = np.maximum.accumulate(undo)
        left = np.minimum(units - 2*k - 1, len(order))
        outside = prefix_sum[k] + unselected[k]
        inside = prefix_sum[k+1] + selected[k]
        alt = np.maximum(outside, inside) + singles[left]
        idx = int(np.argmax(alt))
        if alt[idx] > score[best]:
            count, take = int(k[idx]), int(left[idx])
            if outside[idx] >= inside[idx]:
                extra = pairs[count + np.argmax(first[count:])]
            else:
                count += 1
                extra = pairs[np.argmax(undo[:count])]
    plan = np.full(len(flat), 4, dtype=np.uint8)
    np.add.at(plan, ids[order[:take]//2], 2)
    plan[pairs[:count]] = 8
    if extra is not None:
        plan[extra] = 6
    require(int(((plan-4)//2).sum()) <= units, 'Allocation overflow')
    return plan.reshape(costs.shape[:-1])


def block_costs(q, kv, decoded, block=BLOCK):
    """Exact attention SSE for one isolated block change, not a linearized logit.

    Changing K multiplies its softmax mass by exp(q*dK/sqrt(128)). Re-normalize
    the full row, including unchanged hot values. V uses the original softmax.
    Only the sum across separate changes ignores interaction terms.
    """
    rows = len(decoded[0])
    require(0 < rows <= len(kv)-len(q) and block in (1, BLOCK) and rows % block == 0 and len(decoded) == 3
            and all(x.shape == kv[:rows].shape for x in decoded), 'Invalid calibration prefix')
    a = probabilities(q, kv[:, 0])
    queries = q.astype('d').reshape(-1, 8, 3, 128).transpose(1, 0, 2, 3).reshape(8, -1, 128)
    result = np.empty((8, rows//block, 2, 3))
    for h in range(8):
        v = kv[:, 1, h].astype('d')
        y = a[h] @ v
        p = a[h, :, :rows]
        if block == 1:
            dist = (v[:rows]**2).sum(1) + (y**2).sum(1)[:, None] - 2*(y @ v[:rows].T)
            dist = np.maximum(dist, 0.)
        # Batch by block so every isolated substitution sees all historical queries.
        def grouped(x):
            return x.reshape(len(p), -1, BLOCK).transpose(1, 0, 2)
        for i, candidate in enumerate(decoded):
            dk, dv = (candidate[:, :, h].astype('d') - kv[:rows, :, h]).transpose(1, 0, 2)
            ds = queries[h] @ dk.T / np.sqrt(128.)
            changed = p*np.expm1(ds)
            if block == 1:
                require((changed > -1).all(), 'Degenerate per-vector denominator')
                result[h, :, 0, i] = (dist*(changed/(1 + changed))**2).sum(0)
                result[h, :, 1, i] = (p*p).sum(0)*(dv*dv).sum(1)
                continue
            diff = grouped(changed)
            mass = diff.sum(2, keepdims=True)
            require((mass > -1).all(), 'Degenerate softmax denominator')
            dy = (diff @ v[:rows].reshape(-1, BLOCK, 128) - mass*y)/(1 + mass)
            result[h, :, 0, i] = (dy**2).sum((1, 2))
            dy = grouped(p) @ dv.reshape(-1, BLOCK, 128)
            result[h, :, 1, i] = (dy**2).sum((1, 2))
    return result


def choose(decoded, plan, block=BLOCK):
    bits = plan.transpose(1, 2, 0).repeat(block, axis=0)
    require(np.isin(bits, BITS).all() and bits.shape == decoded[0].shape[:-1], 'Invalid plan')
    out = np.empty_like(decoded[0])
    for width, x in zip(BITS, decoded):
        out[bits == width] = x[bits == width]
    return out


def reconstruction_costs(kv, decoded):
    def loss(x):
        delta = x.astype('d') - kv[:len(x)]
        return (delta**2).reshape(-1, BLOCK, 2, 8, 128).sum((1, 4)).transpose(2, 0, 1)
    return np.stack([loss(x) for x in decoded], axis=-1)


def prefix(src, slot, steps):
    meta = src.meta
    total = meta['calibration_steps']
    require(0 < steps <= total <= PREFIX-COLD and meta['calibration_start'] == PREFIX-total
            and meta['calibration_dtype'] == 'float32'
            and meta['calibration_query_shape'] == [total, 24, 128], 'Bad calibration span')
    name = f'slot{slot}.cal.q'
    blob = checked(src.path/name, meta['artifacts_sha256'][name])
    q = np.frombuffer(blob, '<f4').reshape(total, 24, 128)[-steps:]
    kv = src.read(slot)[:PREFIX]
    require(np.isfinite(q).all() and np.isfinite(kv).all(), 'Nonfinite calibration input')
    return kv, q, digest(kv.tobytes() + q.tobytes())


def save_plan(folder, slot, name, plan, kv, q, reference, fits, decoded):
    import kv_mix_codec as codec

    blob = codec.encode(kv[:COLD], fits, plan)
    used = int(((plan-4)//2).sum())
    actual = codec.decode(blob, COLD)
    require(len(blob) == layout_bytes(COLD, used)
            and actual.tobytes() == choose(decoded, plan).tobytes(), 'Mixed KV round trip mismatch')
    delta = attention(q, np.concatenate((actual, kv[COLD:])))-reference
    (folder/f'slot{slot}.{name}').write_bytes(blob)
    return dict(sha256=digest(blob), size=len(blob), units=used,
                calibration_sse=float((delta**2).sum()),
                counts={b: (plan == b).sum((0, 1)).tolist() for b in BITS})


def fit_grouped(folder, meta, visits):
    from kv_mix_grouped import group_visits, permute, permute_fits, pooled_bytes

    joint = meta['planner'] == 'joint'
    orders, plans = group_visits(visits, pooled=meta['planner'] != 'grouped-local')
    units = []
    for slot, order, seed, (q, kv, decoded, fits) in zip(SLOTS, orders, plans, visits):
        grouped = permute(kv, order)
        reference = attention(q, kv)
        cold = [permute(x, order) for x in decoded]
        moved = permute_fits(fits, order)
        info = meta['slots'][slot]
        # Offline audit data for ablations. The replay reads only the packed slot.
        (folder/f'slot{slot}.order').write_bytes(order.tobytes())
        info['order_sha256'] = digest(order.tobytes())
        records = info['records']
        plan = seed
        if joint:
            from kv_mix_joint import refine
            records['grouped'] = save_plan(folder, slot, 'grouped', seed, grouped, q,
                                           reference, moved, cold)
            plan = refine(q, grouped, cold, seed, int(((seed-4)//2).sum()))
        records['mix'] = save_plan(folder, slot, 'mix', plan, grouped, q, reference, moved, cold)
        if joint:
            require(records['mix']['calibration_sse'] <= records['grouped']['calibration_sse'] + 1e-12
                    and records['mix']['units'] <= records['grouped']['units'],
                    'Joint search regressed on calibration or exceeded its seed budget')
        units.append(records['mix']['units'])
    meta['projected_bytes'] = pooled_bytes(units)
    meta['pooled_units'] = len(SLOTS)*budget(COLD)
    del meta['units_per_slot']


def fit_prefix(src, folder, steps, planner='isolated'):
    import kv_mix_codec as codec

    require(planner in PLANNERS, 'Unknown mixed KV planner')
    visits = []
    folder.mkdir(parents=True)
    lut = codec.LUT.astype('<f4').tobytes()
    require(len(lut) == LUT_BYTES, 'Unexpected LUT')
    (folder/'mix.lut').write_bytes(lut)
    meta = dict(format='mixed-32-v1', ids=src.ids, steps=steps, lut=digest(lut),
                projected_bytes=projected_bytes(), units_per_slot=budget(COLD), slots={})
    for slot in SLOTS:
        kv, q, stamp = prefix(src, slot, steps)
        cold = kv[:COLD]
        fits = codec.fit(cold)
        decoded = [codec.reconstruct(cold, fits[b], b) for b in BITS]
        require(all(x[0].tobytes() == cold[0].tobytes() for x in decoded), 'Exact row missing at fit')
        losses = block_costs(q, kv, decoded)
        raw = reconstruction_costs(kv, decoded)
        plans = {'mix': allocate(losses, budget(COLD)), 'raw': allocate(raw, budget(COLD))}
        raw[:, :, 1] = 0.
        plans['keys'] = allocate(raw, budget(COLD))
        reference = attention(q, kv)
        plans.update({f'p{b}': np.full_like(plans['mix'], b) for b in BITS})
        if planner != 'isolated':
            visits.append((q, kv, decoded, fits))
            plans['isolated'] = plans.pop('mix')
        records = {name: save_plan(folder, slot, name, plan, kv, q, reference, fits, decoded)
                   for name, plan in plans.items()}
        meta['slots'][slot] = dict(prefix=stamp, records=records)
        if planner == 'isolated':
            print(src.path.name, slot, records['mix']['counts'], flush=True)
    if visits:
        meta['planner'] = planner
        fit_grouped(folder, meta, visits)
        for slot, info in meta['slots'].items():
            print(src.path.name, slot, planner, info['records']['mix']['counts'], flush=True)
    (folder/'fit.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def record_errors(out, errors, base):
    out['sse'] += float(errors.sum())
    out['steps'].append(np.sqrt(errors/base).tolist())
    out['slots'].append(float(np.sqrt(errors.sum()/base.sum())))


def suffix_diagnostic(visits, planner):
    """Refit on the evaluation queries in memory only. Return errors, never plans."""
    from kv_mix_grouped import group_visits, permute
    from kv_mix_joint import refine

    orders, seeds = group_visits(visits, pooled=planner != 'grouped-local')
    scores = {}
    for order, seed, (q, kv, decoded, (ref, base)) in zip(orders, seeds, visits):
        cold = [permute(x, order) for x in decoded]
        plans = {'suffix_grouped': seed}
        if planner == 'joint':
            units = int(((seed-4)//2).sum())
            plans['suffix_joint'] = refine(q, permute(kv, order), cold, seed, units)
        for name, plan in plans.items():
            candidate = np.concatenate((choose(cold, plan), kv[COLD:]))
            errors = ((attention(q, candidate)-ref)**2).sum((1, 2))
            record_errors(scores.setdefault(name, dict(sse=0., steps=[], slots=[])), errors, base)
    return scores


def score(src, folder, pages=None, emit=None, oracle=False):
    """Never use the suffix diagnostic to write a plan or a replay."""
    import kv_mix_codec as codec
    from kv_projection import p8

    meta = json.loads((folder/'fit.json').read_text())
    planner = meta.get('planner', 'isolated')
    require(meta['format'] == 'mixed-32-v1' and planner in PLANNERS
            and checked(folder/'mix.lut', meta['lut']) == codec.LUT.astype('<f4').tobytes(),
            'Stale mixed fit')
    grouped = planner != 'isolated'
    if grouped:
        from kv_mix_grouped import permute, pooled_bytes, validate_order
        units = [meta['slots'][str(i)]['records']['mix']['units'] for i in SLOTS]
        require(meta['pooled_units'] == len(SLOTS)*budget(COLD)
                and meta['projected_bytes'] == pooled_bytes(units), 'Stale pooled budget')
        if planner == 'grouped-local':
            require(max(units) <= budget(COLD), 'Over-budget visit')
        if planner == 'joint':
            seeds = [meta['slots'][str(i)]['records']['grouped']['units'] for i in SLOTS]
            pooled_bytes(seeds)
            require(all(u <= seed for u, seed in zip(units, seeds)), 'Over-budget refinement')
    else:
        require(meta['units_per_slot'] == budget(COLD)
                and meta['projected_bytes'] == projected_bytes() <= CAP, 'Stale mixed budget')
    if pages:
        baseline = json.loads((pages/'result.json').read_text())
        require(baseline['mode'] == 'pages10' and baseline['ids_sha256'] == meta['ids']
                and baseline['prefix'] == PREFIX and baseline['cold'] == COLD
                and len(baseline['decoded_sha256']) == len(SLOTS), 'Incompatible P8 pages')
    else:
        require(src.ids == meta['ids'], 'Independent P8 needs the original capture')
    if emit:
        emit.mkdir(parents=True)
        (emit/'cold').mkdir()
        (emit/'mix.lut').write_bytes(codec.LUT.astype('<f4').tobytes())
    arms = ('baseline', 'mix', 'mix_k_only', 'mix_v_only', 'raw', 'keys', 'p4', 'p6', 'p8')
    if grouped:
        arms += ('isolated',)
        if planner == 'joint':
            arms += ('grouped',)
    if oracle:
        arms += ('suffix_only', 'suffix_per_vector')
    results = {name: dict(sse=0., steps=[], slots=[]) for name in arms}
    resident, energy = FIXED, 0.
    retrospective = []
    for slot in SLOTS:
        info = meta['slots'][str(slot)]
        _, _, stamp = prefix(src, slot, meta['steps'])
        require(info['prefix'] == stamp, 'Prefix KV or calibration changed')
        kv = src.read(slot)
        q, ref, norm, _ = src.reference(slot, kv)
        energy += norm
        if pages:
            data = checked(pages/f'slot{slot}.kv', baseline['decoded_sha256'][slot])
            anchor = np.frombuffer(data, '<f2').reshape(COLD, 2, 8, 128)
            require(anchor[0].tobytes() == kv[0].tobytes(), 'P8 position zero changed')
        else:
            anchor = p8(src, slot).copy()
            anchor[0] = kv[0]
        if grouped:
            table = checked(folder/f'slot{slot}.order', info['order_sha256'])
            order = np.frombuffer(table, '<u2').reshape(8, COLD)
            validate_order(order, COLD)
        candidate = kv.copy()
        uniform = []
        for name, out in results.items():
            if name == 'baseline':
                cold = anchor
            elif name in ('mix_k_only', 'mix_v_only'):
                # Preserve the mixed allocation. Re-fitting one side would
                # confound the contribution of K or V with a different budget.
                side = 0 if name == 'mix_k_only' else 1
                cold = permute(kv[:COLD], order) if grouped else kv[:COLD].copy()
                cold[:, side] = mixed[:, side]
            elif name in ('suffix_only', 'suffix_per_vector'):
                # Post-hoc counterfactual, never a deployable policy or a lower bound.
                # Give per-vector selection its extra addressing metadata for free.
                block = BLOCK if name == 'suffix_only' else 1
                plan = allocate(block_costs(q, kv, uniform, block), budget(COLD)*(BLOCK//block))
                cold = choose(uniform, plan, block)
            else:
                record = info['records'][name]
                blob = checked(folder/f'slot{slot}.{name}', record['sha256'])
                require(len(blob) == record['size'] == layout_bytes(COLD, record['units']),
                        'Stale record size')
                cold = codec.decode(blob, COLD)
                require(cold[0].tobytes() == kv[0].tobytes(), 'Mixed position zero changed')
                if name in ('raw', 'keys', 'isolated') or (name == 'mix' and not grouped):
                    require(record['units'] <= budget(COLD), 'Over-budget plan')
                elif name in ('p4', 'p6', 'p8'):
                    uniform.append(cold)
                if name == 'mix':
                    mixed = cold
                    resident += len(blob)
                    if emit:
                        (emit/f'slot{slot}.mix').write_bytes(blob)
                        cold.tofile(emit/'cold'/f'slot{slot}.kv')
                        q.tofile(emit/f'slot{slot}.q')
                        np.concatenate((cold, kv[COLD:])).tofile(emit/f'slot{slot}.kv')
            candidate[:COLD] = cold
            errors = ((attention(q, candidate)-ref)**2).sum((1, 2))
            if name == 'baseline':
                base = errors
                require((base > 0).all(), 'Zero P8 error makes ratios undefined')
            record_errors(out, errors, base)
        if oracle and grouped:
            retrospective.append((q, kv, uniform, (ref, base)))
    if retrospective:
        results.update(suffix_diagnostic(retrospective, planner))
    for out in results.values():
        out['relative_l2'] = float(np.sqrt(out['sse']/energy))
        out['worst_step_ratio'] = float(np.max(out['steps']))
        out['within_p8'] = out['worst_step_ratio'] <= 1.
    return dict(ids=src.ids, fit_ids=meta['ids'], baseline='pages10' if pages else 'independent_p8_exact0',
                resident_bytes=resident, projected_bytes=meta['projected_bytes'], results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'score'))
    parser.add_argument('capture', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--planner', choices=PLANNERS,
                        help='Fit only. Regroup fully visible cold K/V pairs within visits or pool upgrades across visits')
    parser.add_argument('--pages', type=Path, help='Matched pages10 replay for the fitted prefix')
    parser.add_argument('--emit', type=Path, help='Write mixed Metal replay inputs and cold replacements')
    parser.add_argument('--oracle', action='store_true', help='Score a separate suffix-informed diagnostic')
    args = parser.parse_args()
    src = Capture(args.capture)
    if args.action == 'fit':
        require(not (args.pages or args.emit or args.oracle), 'Scoring options cannot enter fit')
        fit_prefix(src, args.folder, args.steps, args.planner or 'isolated')
    else:
        require(args.planner is None, 'The sealed fit selects the planner')
        print(json.dumps(score(src, args.folder, args.pages, args.emit, args.oracle),
                         indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
