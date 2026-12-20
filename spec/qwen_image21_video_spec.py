"""Checks for temporal leakage, memory routing and measurement failures."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("mlx.core")
import qwen_image21_video_bank as bank  # noqa: E402
import qwen_image21_video_data as data  # noqa: E402
import qwen_image21_video_memory as mem  # noqa: E402
import qwen_image21_video_score as score  # noqa: E402


@pytest.mark.parametrize("train", [21, 22])
def test_split_and_visibility(train):
    groups = data.training(train)
    assert len(groups) == 4
    for (obj, occluded), seqs in groups.items():
        assert seqs
        for a, b, c in seqs:
            assert a["clip"] == b["clip"] == c["clip"] == train
            assert a["obj"] == b["obj"] == c["obj"] == obj
            assert a["i"] < b["i"] < c["i"]
            assert a["state"] == c["state"] == "clear"
            assert (b["state"] != "clear") == occluded
    for k, (a, b, c) in data.events(43 - train).items():
        assert a["clip"] == b["clip"] == c["clip"] != train
        assert (c["obj"] == "ninja") == (k in score.WINDOWS)
        for bad in [
            dict(c, i=b["i"]),
            dict(c, clip=train),
            dict(c, state="hidden"),
            dict(c, obj="missing"),
        ]:
            with pytest.raises(ValueError):
                data.sequence((a, b, bad))


@pytest.mark.parametrize("channels", [64, 128])
def test_untrained_memory_never_reads_the_target(channels):
    model = mem.Memory(channels)
    mu = np.zeros(channels, "f")
    scale = np.ones(channels, "f")
    for clip in data.CLIPS:
        for rows in data.events(clip).values():
            a, b, _ = rows
            reads = []

            def reader(r):
                assert r in (a, b)
                reads.append(r)
                return np.full((12, 12, channels), r["i"], "f")

            assert np.all(
                mem.run(model, mu, scale, rows, reader)
                == (a if mem.choose_memory(rows) else b)["i"]
            )
            assert reads == [b, a]
            reads.clear()
            assert np.all(mem.run(model, mu, scale, rows, reader, True) == b["i"])
            assert reads == [b]


def test_counterfactual_keeps_skip_and_only_changes_angle():
    events = {**data.events(21), **data.events(22)}
    for k in data.TURNS:
        s = events[k]
        hold = data.hold_angle(s)
        assert mem.choose_memory(s) == mem.choose_memory(hold)
        assert np.flatnonzero(mem.cues(s) != mem.cues(hold)).tolist() == [10, 11]
    assert mem.choose_memory(events["return"])
    a, b, c = events["back"]
    assert mem.choose_memory((dict(a, yaw=178), dict(b, yaw=-160), dict(c, yaw=-179)))


def test_rank_ignores_future_and_ineligible_frames():
    rows = list(data.annotations("box").values())
    params = bank.fit([np.ones(5), np.zeros(5)], [1, 0])
    reads = []

    def reader(r):
        assert r["clip"] == 21 and r["state"] == "clear" and r["i"] <= 53
        reads.append(r["i"])
        return np.ones((12, 12, 1)) * r["i"]

    assert bank.rank(rows, 21, 53, reader, params)["i"] in reads
    assert set(reads) == {40, 41, 42, 43, 44}
    with pytest.raises(ValueError):
        bank.rank(rows, 21, 10, reader, params)


def test_ocr_and_contours_abstain_or_reject_false_positives():
    def line(text, y=0.1):
        return dict(box=[0, y, 1, 0.1], text=text, confidence=1)

    assert score.read_text([line("DRUG FACTS"), line("Uses uses")]) == {
        "heading": True,
        "words": ["uses"],
    }
    assert not score.read_text([line("Drug Fasts"), line("Drug Facts", 0.8)])["heading"]
    a = np.zeros((20, 20), bool)
    r = (0, 0, 20, 20)
    assert score.edge_match(a, a, r) is None
    a[:, 5] = True
    assert score.edge_match(a, np.roll(a, 2, axis=1), r) == 1
    assert score.edge_match(a, np.roll(a, 3, axis=1), r) == 0
    assert score.edge_match(a, np.zeros_like(a), r) == 0
