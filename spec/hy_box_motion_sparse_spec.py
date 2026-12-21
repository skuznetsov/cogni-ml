"""Controls for selecting visual activations and intervening on one forward."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hy_box_motion_sparse import Budget, TOKENS, choose, intervene, masks, rank, replace


def test_mixed_patch_changes_requested_head_and_token_before_projection():
    block = SimpleNamespace(
        img_attn_proj=torch.nn.Linear(4, 2, bias=False), img_mlp=torch.nn.Identity()
    )
    with torch.no_grad():
        block.img_attn_proj.weight.copy_(
            torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
        )
    x = torch.ones(1, 2, 4)
    donor = x * 5
    head = torch.tensor([[False, True], [False, False]])
    mlp = torch.tensor([[False], [True]])
    original = block.img_attn_proj(x)
    with intervene(block, {"attn": (donor, head), "ffn": (donor, mlp)}):
        assert torch.equal(
            block.img_attn_proj(x), torch.tensor([[[38.0, 22.0], [10.0, 10.0]]])
        )
        assert torch.equal(block.img_mlp(x), torch.stack((x[:, 0], donor[:, 1]), 1))
    assert torch.equal(block.img_attn_proj(x), original)
    assert torch.equal(block.img_mlp(x), x)
    assert torch.all(x == 1) and torch.all(donor == 5)


def test_cleanup_on_failure_and_compiled_bypass():
    block = SimpleNamespace(img_mlp=torch.nn.Identity())
    x = torch.ones(1, 2, 4)
    edits = {"ffn": (x * 2, torch.ones(2, 1, dtype=torch.bool))}
    with pytest.raises(ValueError, match="Missing"):
        with intervene(block, edits):
            pass
    with pytest.raises(RuntimeError):
        with intervene(block, edits):
            raise RuntimeError
    assert torch.equal(block.img_mlp(x), x)


def test_bf16_noop_and_bad_dimensions():
    x = torch.randn(1, 2, 4).bfloat16()
    mask = torch.tensor([[True, False], [False, True]])
    assert torch.equal(replace(x, x, mask), x)
    with pytest.raises(ValueError):
        replace(x, x[:, :1], mask)


def test_fixed_components_and_pair_specific_support():
    h, f = list(range(255, -1, -1)), list(range(16))
    energy = {(39, "attn"): np.zeros((TOKENS, 16)), (24, "ffn"): np.zeros((TOKENS, 1))}
    energy[39, "attn"][17, 15] = 100
    energy[39, "attn"][43, 14] = 1e6  # Excluded head cannot choose the token.
    energy[24, "ffn"][18] = 40
    budget = Budget(1, 1, 2)
    mask = masks(h, f, energy, budget)
    assert set(mask) == set(energy)
    assert np.argwhere(mask[39, "attn"]).tolist() == [[17, 15], [18, 15]]
    assert np.argwhere(mask[24, "ffn"]).tolist() == [[17, 0], [18, 0]]
    low = masks(h, f, energy, budget, tail=True)
    assert not (mask[39, "attn"] & low[39, "attn"]).any()
    energy[39, "attn"][19, 15] = 500
    assert np.argwhere(masks(h, f, energy, budget)[24, "ffn"]).tolist() == [
        [17, 0],
        [19, 0],
    ]
    for bad in (Budget(0, 0, 1), Budget(1, 1, 0), Budget(257, 1, 1)):
        with pytest.raises(ValueError):
            masks(h, f, energy, bad)
    with pytest.raises(ValueError, match="permutation"):
        masks([1] * 256, f, energy, budget)
    with pytest.raises(ValueError):
        rank([np.nan])


def test_select_minimum_patched_scalar_count_only_among_admissible_candidates():
    def row(h, f, n, d):
        return dict(budget=dict(heads=h, ffns=f, tokens=n), distance_to_donor=d)

    a, b, c = row(2, 1, 10, 0.11), row(4, 0, 40, 0.12), row(1, 0, 10, 0.15)
    assert choose([a, b, c]) is b
    with pytest.raises(ValueError, match="No passing"):
        choose([c])


def test_removing_an_early_group_cannot_reactivate_discarded_heads():
    from hy_box_motion_sparse import drop_group

    original = list(range(256))
    first, n = drop_group(original, 192, 0, 4, 16)
    assert n == 128 and first[:n] == list(range(64, 192))
    second, m = drop_group(first, n, 8, 12, 16)
    assert m == 64 and second[:m] == list(range(64, 128))
    assert sorted(second) == original


def test_fixed_support_is_invariant_to_component_choice():
    h, f = list(range(256)), list(range(16))
    sites = np.roll(np.arange(TOKENS), 22)
    a = masks(h, f, {}, Budget(8, 0, 4), fixed=sites)
    b = masks(h, f, {}, Budget(1, 1, 4), fixed=sites, reverse=True)
    for row in [*a.values(), *b.values()]:
        assert np.array_equal(np.flatnonzero(row.any(axis=1)), sites[:4])


def test_rescue_selects_lowest_passing_cost_without_changing_frozen_indices():
    from hy_box_motion_sparse import Prune

    probe = Prune(None, None)
    probe.arm = "right"
    probe.plan = {"sparse": "right"}
    probe.head_order, probe.ffn_order = (
        list(range(255, -1, -1)),
        list(range(15, -1, -1)),
    )
    frozen = probe.head_order, probe.ffn_order
    probe.localizer = list(range(256)), list(range(16))
    probe.fixed = np.arange(TOKENS)
    seen = []

    def evaluate(name, budget):
        assert (probe.head_order, probe.ffn_order) == probe.localizer
        seen.append((name, budget.cost))
        return {"distance_to_donor": 0.1 if budget.tokens >= 1620 else 0.25}

    probe.evaluate = evaluate
    probe.expand(Budget(192, 12, 1080))
    assert (probe.head_order, probe.ffn_order) == frozen
    assert probe.plan == {"sparse": "right", "wider": "right"}
    assert probe.wider["budget"] == dict(heads=192, ffns=12, tokens=1620)
    assert seen[0][0] == "dense"
    assert [cost for _, cost in seen[1:]] == sorted(cost for _, cost in seen[1:])
    assert seen[-1][0] == "wider"
