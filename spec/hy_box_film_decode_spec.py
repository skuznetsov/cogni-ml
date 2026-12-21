"""CPU checks for temporal tiling, conversion and preview publication."""

import shutil
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

import hy_box_film_decode as film


def test_formation_uses_the_first_slot_of_clean_predictions(tmp_path, monkeypatch):
    calls = []

    def fake(model, z):
        assert len(z) == 1
        calls.append(z.flat[0])
        yield np.zeros((4, 8, 16, 3), np.uint8)

    monkeypatch.setattr(film, "decoded_tiles", fake)
    for step in range(1, 5):
        z = np.zeros(film.LATENT_SHAPE, dtype=np.float32)
        z[0] = step
        np.save(tmp_path / f"right.clean{step}.npy", z)
    film.first_slot_panel(None, tmp_path, ["right"])
    assert calls == [1, 2, 3, 4]
    with Image.open(tmp_path / "film" / "formation.png") as f:
        assert f.size == (1280, 202)


def test_input_validation_and_tile_grid(tmp_path):
    z = np.zeros(film.LATENT_SHAPE, dtype=np.float32)
    path = tmp_path / "left.step4.npy"
    np.save(path, z)
    np.testing.assert_array_equal(film.read_latents(path), z)
    z[:, 0, 0, 0] = np.arange(30)
    blocks = list(film.tiles(z))
    assert [len(b) for b in blocks] == [10, 10, 10]
    assert [b[0, 0, 0, 0] for b in blocks] == [0, 10, 20]
    z[0, 0, 0, 0] = np.nan
    np.save(path, z)
    with pytest.raises(ValueError):
        film.read_latents(path)
    np.save(path, np.zeros(film.LATENT_SHAPE, dtype=np.float16))
    with pytest.raises(ValueError):
        film.read_latents(path)


def test_cache_is_shared_within_arm_and_reset_between_arms(monkeypatch):
    monkeypatch.setattr(film, "HEIGHT", 2)
    monkeypatch.setattr(film, "WIDTH", 4)
    z = np.zeros(film.LATENT_SHAPE, dtype=np.float32)
    calls = []

    def decoder(x, cache, key):
        assert x.shape == (1, 32, 10, 9, 16)
        assert key == "decoder."
        calls.append((cache, cache.get("count", 0)))
        cache["count"] = cache.get("count", 0) + 1
        return torch.full((1, 3, 40, 2, 4), float(cache["count"] - 2), dtype=x.dtype)

    for _ in range(2):
        blocks = list(film.decoded_tiles(decoder, z, device="cpu"))
        assert [b.shape for b in blocks] == [(40, 2, 4, 3)] * 3
        assert [int(b[0, 0, 0, 0]) for b in blocks] == [0, 128, 255]
    assert [count for _, count in calls] == [0, 1, 2, 0, 1, 2]
    assert calls[0][0] is calls[2][0]
    assert calls[0][0] is not calls[3][0]


def test_rejects_bad_decoder_output():
    z = np.zeros(film.LATENT_SHAPE, dtype=np.float32)
    with pytest.raises(ValueError, match="Decoder produced"):
        list(film.decoded_tiles(lambda *_: torch.zeros(1), z, device="cpu"))


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="ffmpeg and ffprobe required",
)
def test_streamed_movie_and_contact_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(film, "HEIGHT", 8)
    monkeypatch.setattr(film, "WIDTH", 16)
    monkeypatch.setattr(
        film,
        "decoded_tiles",
        lambda *_: iter([np.zeros((40, 8, 16, 3), dtype=np.uint8)] * 3),
    )
    folder = tmp_path / "film" / "left.step4"
    film.render(None, None, folder, 24)
    assert (folder / "contact.png").is_file()
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(folder / "preview.mp4"),
        ],
        text=True,
    )
    assert result.strip() == "120"
    with pytest.raises(FileExistsError):
        film.render(None, None, folder, 24)
