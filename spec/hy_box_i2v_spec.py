"""Cache, action boundaries and shared-noise checks without model weights."""

import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hy_box_i2v as probe


def attention(history, streams, write, **opts):
    args = dict(
        kv_cache=history,
        cache_valid_len=0 if write else 9,
        update_cache=write,
        intra_seg_txt_offsets=None,
        intra_seg_vid_windows=None,
        tokens_per_frame=2,
        cache_txt=True,
        text_mask=None,
        cache_mask=None,
        sparse_context=None,
    )
    args.update(opts)
    out = probe.cache_attention(
        *(x.split([6, x.shape[1] - 6], dim=1) for x in streams), **args
    )
    return torch.cat(out, 1)


def test_cache_matches_dense_attention_and_both_directions_share_history():
    gen = torch.Generator().manual_seed(2)
    hist = torch.randn((3, 1, 9, 2, 8), generator=gen)
    query = torch.randn((3, 1, 10, 2, 8), generator=gen)
    cache = {}
    t0 = attention(cache, hist, True)
    torch.testing.assert_close(
        t0, probe.scene.block_adapter(*(x.split([6, 3], 1) for x in hist))
    )
    assert set(cache) == {"k", "v"}
    q, k, v = query
    keys = torch.cat([hist[1], k], 1)
    values = torch.cat([hist[2], v], 1)
    score = q.transpose(1, 2) @ keys.transpose(1, 2).transpose(2, 3) / (8**0.5)
    expected = (score.softmax(-1) @ values.transpose(1, 2)).transpose(1, 2).flatten(2)
    result = attention(cache, query, False)
    torch.testing.assert_close(result, expected)
    other = query.clone()
    other[2, :, 8:] += 10
    alt = attention(cache, other, False)
    assert not torch.equal(result[:, 6:8], alt[:, 6:8])
    assert not torch.equal(result[:, :6], alt[:, :6])
    assert torch.equal(result, attention(cache, query, False))
    for name, x in zip(("k", "v"), hist[1:], strict=True):
        assert torch.equal(cache[name], x.transpose(1, 2))
    with pytest.raises(ValueError):
        attention(cache, hist, True)
    with pytest.raises(ValueError):
        attention(cache, query, False, intra_seg_vid_windows=[[0, 2, 0]])
    with pytest.raises(ValueError):
        attention({}, query, False)


def test_paired_noise_and_reference_do_not_alias():
    ref = torch.zeros(probe.SHAPE)
    a, b = probe.noise_pair(9017, ref)
    for x, y, z in zip(
        (a, b), probe.noise_pair(9017, ref), probe.noise_pair(35161, ref), strict=True
    ):
        assert x.dtype == torch.bfloat16 and x.shape == (1, 4320, 32)
        assert torch.equal(x, y) and not torch.equal(x, z)
    assert not torch.equal(a, b)
    assert torch.count_nonzero(ref) == 0
    c, d = probe.noise_pair(9017, ref + 1)
    assert not torch.equal(c, a) and torch.equal(d, b)


@pytest.mark.parametrize(
    "filename", ["prompts.json", "motion-first.json", "marked.json"]
)
def test_fixture_is_one_full_action_with_direction_as_only_change(filename):
    captions = json.loads(
        (Path(__file__).parent / "fixtures/hy_box_i2v" / filename).read_text()
    )
    assert not json.loads(captions["reference"])["segments"][0]["contained_actions"]
    assert (
        captions["left"].replace("to the left across", "to the right across")
        == captions["right"]
    )
    for k in ("left", "right"):
        segment = json.loads(captions[k])
        (action,) = segment["segments"][0].pop("contained_actions")
        assert (action["start_time"], action["end_time"]) == ("00:00.000", "00:05.000")
        assert json.dumps(segment) == captions["head"]


def test_motion_first_only_changes_the_description():
    folder = Path(__file__).parent / "fixtures/hy_box_i2v"
    base, variant = (
        json.loads((folder / name).read_text())
        for name in ("prompts.json", "motion-first.json")
    )
    assert variant["reference"] == base["reference"]
    for k in ("left", "right", "head"):
        a, b = [json.loads(d[k])["segments"][0] for d in (base, variant)]
        before, after = a.pop("description_change"), b.pop("description_change")
        assert before != after and after.startswith(
            "Compared to the previous segment, "
        )
        assert a == b
