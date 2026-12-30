"""Offline Dory2 value compression. Fit on past prefill queries, score later appends.

K stays in independent compact P8. A first-visit V vector can reuse the
second visit through a Gaussian P4 difference, stay in P8 or use FP16.
The two phases communicate through the compressed bytes on disk.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from kv_residual import attention, require
from kv_value_opt import optimize

COLD = 3072
ROWS = 4096
STEPS = 16
PREFIX = ROWS - STEPS
HEADS = 8
WIDTH = 128
VECTORS = COLD * HEADS
P8_BYTES = VECTORS * 144
HOT_BYTES = 6 * (ROWS-COLD) * 2 * HEADS * WIDTH * 2
REFERENCE_BYTES = HOT_BYTES + 12 * P8_BYTES


@dataclass(frozen=True)
class Recipe:
    corrections: int
    delta: int
    exact: int
    sweeps: int
    ridge: int = 0

    @property
    def name(self):
        suffix = f'r{self.ridge}' if self.ridge else ''
        return f'n{self.corrections}d{self.delta}e{self.exact}s{self.sweeps}{suffix}'


def load_recipe(text):
    r = Recipe(*[int(t) for t in text.split(',')]) if text.count(',') in (3, 4) else None
    require(r and 0 <= r.corrections <= 23 and 0 < r.delta <= 100 and
            0 <= r.exact <= 100-r.delta and 0 <= r.sweeps <= 8
            and 0 <= r.ridge <= 1000, 'Invalid correction recipe')
    return r


def load_profile(text):
    recipes = tuple(load_recipe(t) for t in text.split('/'))
    require(len(recipes) in (1, 3), 'Expected one recipe or three layer recipes')
    return recipes * 3 if len(recipes) == 1 else recipes


def profile_name(profile):
    return profile[0].name if len(set(profile)) == 1 else '_'.join(r.name for r in profile)


def probabilities(q, keys):
    """Rows are suffix queries, in time-major order within each GQA group."""
    require(keys.shape == (len(keys), HEADS, WIDTH) and q.shape == (len(q), 24, WIDTH)
            and 0 < len(q) <= len(keys), 'Wrong attention shape')
    queries = q.astype('d').reshape(-1, HEADS, 3, WIDTH).transpose(1, 0, 2, 3)
    scores = queries.reshape(HEADS, -1, WIDTH) @ keys.astype('d').transpose(1, 2, 0)
    scores /= math.sqrt(WIDTH)
    for step in range(len(q)):
        scores[:, 3*step:3*step+3, len(keys)-len(q)+step+1:] = -np.inf
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=-1, keepdims=True)
    return scores


def allocate(exposure, delta_cost, exact_gain, fraction, exact):
    """Spend FP16 on high sensitivity and P4 on low estimated output error.

    The diagonal term ||A[:,i]||² ||dV[i]||² ranks candidates by the SSE
    of one isolated change. The correction optimizer sees the full error.
    """
    require(0 < fraction <= 1 and 0 <= exact and fraction+exact <= 1, 'Invalid allocation')
    count = exposure.size
    modes = np.zeros(count, dtype='u1')
    high = np.argsort(-(exposure*exact_gain).ravel(), kind='stable')
    modes[high[:round(count*exact)]] = 2
    low = np.argsort((exposure*delta_cost).ravel(), kind='stable')
    modes[low[modes[low] == 0][:round(count*fraction)]] = 1
    return modes.reshape(exposure.shape)


def correction_map(a, error, original, p8, p4, recipe):
    """Fit a single physical layer. No evaluation queries enter this function."""
    n = recipe.corrections
    base = original.astype('d')
    residual = (p4.astype('d')-base)**2
    if n:
        largest = np.argpartition(-residual, n-1, axis=-1)[..., :n]
        np.put_along_axis(residual, largest, 0., axis=-1)
    gain = ((p8.astype('d')-base)**2).sum(axis=-1)
    exposure = np.einsum('hqr,hqr->rh', a, a)
    modes = allocate(exposure, residual.sum(axis=-1), gain, recipe.delta/100, recipe.exact/100)
    indices = np.zeros((*modes.shape, n), dtype=np.uint8)
    sse = 0.
    for head in range(HEADS):
        ids, e = optimize(a[head], error[head], original[:, head], p8[:, head],
                          p4[:, head], modes[:, head], n, sweeps=recipe.sweeps, ridge=recipe.ridge)
        indices[:, head] = ids
        sse += float(np.sum(e**2))
    return modes, indices, sse


def measure(q, kv, decoded):
    reference = attention(q, kv)
    output = attention(q, decoded)
    return dict(sse=float(np.sum((reference-output)**2)), energy=float(np.sum(reference**2)))


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def prefix_digest(kv, p8, donor):
    """Reject stale reconstructions even if another run used the same token IDs."""
    state = hashlib.sha256()
    for array in (kv[:PREFIX], p8, donor):
        state.update(np.ascontiguousarray(array))
    return state.hexdigest()


def checked(path, expected):
    blob = path.read_bytes()
    require(digest(blob) == expected, f'Checksum mismatch for {path}')
    return blob


class Input:
    """Bind an existing packed sweep to the exact capture that produced it."""
    def __init__(self, directory, packed, scores):
        self.src = directory
        self.packed = packed
        self.meta = json.loads((directory/'metadata.json').read_text())
        self.source = json.loads(scores.read_text())
        self.targets = self.source['targets']
        self.ids = self.meta['ids_used_sha256']
        self.steps = self.meta['calibration_steps']
        require(self.source['ids'] == self.ids and self.source['cold'] == COLD
                and self.source['steps'] == self.meta['query_steps'] == STEPS
                and self.meta['captured_vs_ordinary_logits_bitwise_equal'] is True
                and self.meta['context_tokens'] == ROWS
                and self.targets in ([2, 3, 4], [5, 6, 7])
                and 0 < self.steps <= PREFIX-COLD
                and self.meta['calibration_start'] == PREFIX-self.steps, 'Incompatible capture')
        require([(e['slot'], e['physical'], e['loop']) for e in self.meta['pair_mapping']]
                == [(2+3*j+i, layer, j) for j in range(2) for i, layer in enumerate((19, 26, 33))],
                'Unexpected slot mapping')

    def captured(self, slot, kind):
        name = f'slot{slot}.{kind}'
        data = checked(self.src/name, self.meta['artifacts_sha256'][name])
        if kind == 'kv':
            return np.frombuffer(data, '<f2').reshape(ROWS, 2, HEADS, WIDTH)
        return np.frombuffer(data, '<f4').reshape(self.steps if kind.startswith('cal.') else STEPS, 24, WIDTH)

    def arm(self, slot, label):
        sha, decoded_sha = self.source['slots'][str(slot)]['hashes'][label]
        stem = f'slot{slot}.{label}'
        raw = checked(self.packed/(stem+'.packed'), sha)
        decoded = checked(self.packed/(stem+'.f16'), decoded_sha)
        width = 144 if label == 'p8' else 72
        return (np.frombuffer(raw, 'u1').reshape(COLD, 2, HEADS, width),
                np.frombuffer(decoded, '<f2').reshape(COLD, 2, HEADS, WIDTH))

    def donor(self, slot):
        buddy = slot+3 if slot <= 4 else slot-3
        return self.arm(buddy, 'p8')[1][:, 1]


def ratio(a, b):
    require(math.isfinite(a) and math.isfinite(b) and a >= 0 and b > 0, 'Invalid error or scale')
    return math.sqrt(a/b)


def error_metrics(candidate, baseline):
    """Return the layer L2 ratio plus every step, including regressions."""
    require(candidate.shape == baseline.shape and candidate.ndim == 1, 'Wrong error shape')
    return ratio(float(candidate.sum()), float(baseline.sum())), [
        ratio(float(a), float(b)) for a, b in zip(candidate, baseline)
    ]


def calibration(data, slot):
    """Build the common, causally truncated P8 control for both V formats."""
    q = data.captured(slot, 'cal.q')
    kv = data.captured(slot, 'kv')[:PREFIX]
    native = data.captured(slot, 'cal.out')
    raw8, cold = data.arm(slot, 'p8')
    raw4, delta = data.arm(slot, 'p4x0')
    donor = data.donor(slot)
    original = kv[:COLD, 1]
    p8 = kv.copy()
    p8[:COLD] = cold
    ref = attention(q, kv)
    drift = ratio(float(np.sum((ref-native)**2)), float(np.sum(ref**2)))
    require(drift < 1e-5, f'Calibration oracle drift {drift}')
    a = probabilities(q, p8[:, 0])
    expected = ref.reshape(-1, HEADS, 3, WIDTH).transpose(1, 0, 2, 3).reshape(HEADS, -1, WIDTH)
    error = a @ p8[:, 1].astype('d').transpose(1, 0, 2) - expected
    a = a[:, :, :COLD].copy()
    base_sse = float(np.sum(error**2))
    layer = dict(oracle=drift, p8_sse=base_sse, methods={},
                 prefix_sha256=prefix_digest(kv, cold, donor))
    return a, error, original, raw8, cold, raw4, delta, donor, layer


def fit(data, out, profiles):
    """Seal the policies before reading any of the final 16 queries."""
    from kv_value_codec import pack, packed_size, unpack

    require(profiles and len(set(profiles)) == len(profiles), 'No recipes or duplicate recipe')
    out.mkdir(parents=True)
    record = dict(ids=data.ids, targets=data.targets, calibration_steps=data.steps, layers={})
    for index, slot in enumerate(data.targets):
        a, error, original, raw8, cold, raw4, delta, donor, layer = calibration(data, slot)
        base_sse = layer['p8_sse']
        for profile in profiles:
            label = profile_name(profile)
            recipe = profile[index]
            modes, indices, predicted = correction_map(a, error, original, cold[:, 1], delta[:, 1], recipe)
            payload = pack(raw8[:, 1], raw4[:, 1], original, modes, indices)
            require(len(payload) == packed_size(modes, recipe.corrections), 'Wrong byte accounting')
            actual = unpack(payload, donor)
            change = actual.astype('d') - cold[:, 1].astype('d')
            sse = float(np.sum((error + a @ change.transpose(1, 0, 2))**2))
            require(math.isclose(sse, predicted, rel_tol=1e-9, abs_tol=1e-13), 'Codec/optimizer mismatch')
            (out/f'slot{slot}.{label}.vpack').write_bytes(payload)
            layer['methods'][label] = dict(sha256=digest(payload), size=len(payload),
                counts=np.bincount(modes.ravel(), minlength=3).tolist(), calibration_ratio=ratio(sse, base_sse))
        record['layers'][str(slot)] = layer
    (out/'fit.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def score(data, directory, replay=None, *, decoder=None):
    """Reconstruct exclusively from the saved V stream and the P8 donor."""
    if decoder is None:
        from kv_value_codec import unpack as decoder

    fitted = json.loads((directory/'fit.json').read_text())
    require((data.ids, data.targets, data.steps) ==
            (fitted['ids'], fitted['targets'], fitted['calibration_steps']), 'Wrong fit')
    names = ['p8', *fitted['layers'][str(data.targets[0])]['methods']]
    require(len(names) > 1 and len(names) == len(set(names)) and all(
        set(fitted['layers'][str(slot)]['methods']) == set(names[1:]) for slot in data.targets
    ), 'Inconsistent layer recipes')
    # Three target K and three complete donor KV slots remain native compact P8.
    common = HOT_BYTES + 9 * P8_BYTES
    results = {name: dict(total_bytes=common, sse=0., energy=0., vs_p8=[], steps_vs_p8=[]) for name in names}
    for index, slot in enumerate(data.targets):
        q = data.captured(slot, 'q')
        kv = data.captured(slot, 'kv')
        p8 = kv.copy()
        p8[:COLD] = data.arm(slot, 'p8')[1]
        donor = data.donor(slot)
        require(prefix_digest(kv, p8[:COLD], donor) == fitted['layers'][str(slot)]['prefix_sha256'],
                'Stale prefix, P8 control or donor')
        ref = attention(q, kv)
        drift = ratio(float(np.sum((ref-data.captured(slot, 'out'))**2)), float(np.sum(ref**2)))
        require(drift < 1e-5, 'Evaluation oracle divergence')
        base = ((attention(q, p8)-ref)**2).sum(axis=(1, 2))
        energy = float(np.sum(ref**2))
        old_sse = math.fsum(data.source['slots'][str(slot)]['arms']['p8'][1])
        require(math.isclose(old_sse, base.sum(), rel_tol=1e-9), 'P8 control drift')
        for name, result in results.items():
            decoded = p8.copy()
            size = P8_BYTES
            if name != 'p8':
                method = fitted['layers'][str(slot)]['methods'][name]
                payload = checked(directory/f'slot{slot}.{name}.vpack', method['sha256'])
                size = len(payload)
                require(size == method['size'], 'V stream size mismatch')
                decoded[:COLD, 1] = decoder(payload, donor)
            errors = base if name == 'p8' else ((attention(q, decoded)-ref)**2).sum(axis=(1, 2))
            layer, steps = error_metrics(errors, base)
            result['vs_p8'].append(layer)
            result['steps_vs_p8'].append(steps)
            result['sse'] += float(errors.sum())
            result['energy'] += energy
            result['total_bytes'] += size
            if replay is not None:
                folder = replay/name
                folder.mkdir(parents=True, exist_ok=True)
                q.tofile(folder/f'slot{index+2}.q')
                decoded.tofile(folder/f'slot{index+2}.kv')
    for r in results.values():
        r['relative_l2'] = ratio(r['sse'], r['energy'])
        r['within_budget'] = max(r['vs_p8']) <= 1.0
    require(results['p8']['total_bytes'] == REFERENCE_BYTES, 'Unexpected reference cost')
    return dict(fixture=data.src.name, ids=data.ids, targets=data.targets, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'score'))
    parser.add_argument('capture', type=Path)
    parser.add_argument('packed', type=Path)
    parser.add_argument('scores', type=Path, help='Frozen P8 and uncorrected P4 sweep with payload digests')
    parser.add_argument('directory', type=Path, help='Compressed V directory')
    parser.add_argument('--recipe', type=load_profile, action='append',
                        help='Corrections,P4-percent,FP16-percent,sweeps[,ridge]. Use / between layers')
    parser.add_argument('--emit', type=Path, help='Emit reconstructed FP16 inputs during scoring')
    args = parser.parse_args()
    data = Input(args.capture, args.packed, args.scores)
    if args.action == 'fit':
        require(not args.emit and args.recipe, 'Fit requires --recipe and forbids --emit')
        fit(data, args.directory, args.recipe)
    else:
        require(not args.recipe, 'Score uses only saved recipes')
        print(json.dumps(score(data, args.directory, args.emit), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
