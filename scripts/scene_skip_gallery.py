#!/usr/bin/env python3
"""Build an offline review gallery for the three HyNomas skipping-stone clips.

Usage: scene_skip_gallery.py ROOT [--output DIRECTORY]
ROOT contains the seed directories and optionally review.json. The default
output is ROOT/gallery. Requires ffprobe and the local OpenCV/Pillow environment.
"""

import argparse
from fractions import Fraction
from html import escape
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote

from scene_throw_hy import (
    SKIP_ACTION,
    SKIP_SEEDS as SEEDS,
    check_input,
    file_sha,
    read_json,
)

DEFAULT_FRAMES = ((0, "Начало"), (30, "30-й кадр"), (60, "60-й кадр"), (119, "Конец"))


def digest(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Invalid SHA-256: {name}")
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_video(path):
    """Check decoded frame count, geometry and timestamps used by frame seeking."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate:"
            "frame=width,height,best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(result.stdout)
    streams, frames = info["streams"], info["frames"]
    require(len(streams) == 1 and len(frames) == 120, f"{path}: expected 120 frames")
    stream = streams[0]
    require((stream["width"], stream["height"]) == (416, 416), f"{path}: wrong size")
    require(
        all(Fraction(stream[k]) == 24 for k in ("avg_frame_rate", "r_frame_rate")),
        f"{path}: expected 24 fps",
    )
    for i, frame in enumerate(frames):
        t = float(frame["best_effort_timestamp_time"])
        require(
            (frame["width"], frame["height"]) == (416, 416)
            and math.isfinite(t)
            and abs(t - i / 24) < 0.00001,
            f"{path}: unexpected geometry or timestamp at frame {i}",
        )


def load_clips(root):
    from PIL import Image

    review_path = root / "review.json"
    reviews = read_json(review_path) if review_path.exists() else {}
    require(
        isinstance(reviews, dict) and set(reviews) <= {str(s) for s in SEEDS},
        "review.json contains an unknown seed",
    )
    clips, common = [], None
    for seed in SEEDS:
        folder = root / str(seed)
        inp = check_input(folder)
        run, decode, prompts = (
            read_json(folder / name)
            for name in ("run.json", "decode.json", "prompts.json")
        )
        require(inp["seed"] == run["seed"] == seed, f"{seed}: seed mismatch")
        require(
            inp["output_pixels"] == [416, 416]
            and inp["frames"] == 120
            and inp["fps"] == 24,
            f"{seed}: unexpected input geometry or timing",
        )
        require(
            (decode["width"], decode["height"], decode["frames"], decode["fps"])
            == (416, 416, 120, 24),
            f"{seed}: unexpected decode geometry or timing",
        )
        with Image.open(folder / "source.png") as image:
            require(
                image.format == "PNG" and image.size == (512, 512),
                f"{seed}: wrong photo size",
            )
            image.verify()
        require(
            isinstance(prompts, dict)
            and set(prompts) == {"reference", "action"}
            and prompts["action"] == SKIP_ACTION
            and prompts["reference"]
            == read_json(folder / "phase-prompts.json")["held"],
            f"{seed}: invalid prompts",
        )
        fixed = (
            inp["source_sha256"],
            inp["prompts_sha256"],
            digest(run["reference_sha256"], "reference_sha256"),
            run["sigmas"],
            run["cache_sigma"],
            digest(decode["decoder_sha256"], "decoder_sha256"),
            digest(decode["inputs_sha256"]["noise"], "PixelUMM noise"),
        )
        if common is None:
            common = fixed
        require(fixed == common, f"{seed}: inconsistent experiment settings")
        noise = digest(run["noise_sha256"], "noise_sha256")
        video = folder / "throw.mp4"
        video_sha = file_sha(video)
        require(
            video_sha == digest(decode["video_sha256"], "video_sha256"),
            f"{seed}: video hash mismatch",
        )
        check_video(video)
        review = reviews.get(str(seed))
        if review is None:
            frames, note = DEFAULT_FRAMES, ""
        else:
            require(
                isinstance(review, dict) and review.get("sha256") == video_sha,
                f"{seed}: review belongs to another video",
            )
            frames, note = review["frames"], review["note"]
            require(
                isinstance(note, str) and isinstance(frames, list) and len(frames) == 4,
                f"{seed}: expected four review frames and a note",
            )
            previous = -1
            for item in frames:
                require(
                    isinstance(item, list) and len(item) == 2,
                    f"{seed}: invalid bookmark",
                )
                n, label = item
                require(
                    type(n) is int
                    and previous < n < 120
                    and isinstance(label, str)
                    and label.strip(),
                    f"{seed}: invalid or unordered bookmark",
                )
                previous = n
        clips.append(
            dict(
                seed=seed,
                video=video,
                sha256=video_sha,
                noise=noise,
                history=digest(run["history_sha256"], "history_sha256"),
                frames=frames,
                note=note,
            )
        )
    for field in ("noise", "history"):
        require(
            len({c[field] for c in clips}) == len(SEEDS),
            f"Repeated {field} across seeds",
        )
    return clips, prompts


def extract_frames(clip, directory):
    """Decode in order from the final MP4; never seek to a keyframe or use previews."""
    import cv2

    wanted = {n for n, _ in clip["frames"]}
    reader = cv2.VideoCapture(str(clip["video"]))
    try:
        for n in range(120):
            ok, frame = reader.read()
            require(
                ok and frame.shape[:2] == (416, 416),
                f"{clip['seed']}: cannot decode frame {n}",
            )
            if n in wanted:
                dest = directory / f"{clip['seed']}-{n:03}.png"
                require(cv2.imwrite(str(dest), frame), f"Cannot write {dest}")
        require(not reader.read()[0], f"{clip['seed']}: extra decoded frames")
    finally:
        reader.release()


def relative_url(path, output):
    return quote(Path(os.path.relpath(path, output)).as_posix(), safe="/")


def strip_html(clip):
    seed = clip["seed"]
    cards = []
    for n, label in clip["frames"]:
        image = f"stills/{seed}-{n:03}.png"
        cards.append(f'''<button class="thumb" type="button" data-seed="{seed}" data-frame="{n}"
          data-image="{image}" data-label="{escape(label, quote=True)}">
          <img src="{image}" alt="" loading="eager"><span class="thumb-text">
          <span class="frame-num">Кадр {n:03}</span><strong>{escape(label)}</strong></span></button>''')
    note = (
        escape(clip["note"])
        if clip["note"]
        else "Для просмотра выбраны кадры по умолчанию."
    )
    return f"""<article class="strip"><div class="strip-head"><div><span class="badge">Сгенерировано в HyNomas</span>
      <h3>Seed {seed}</h3></div><span class="muted">416 × 416 · 120 кадров</span></div>
      <div class="thumbs">{"".join(cards)}</div><p class="note">{note}</p></article>"""


def player_html(clip, output):
    seed = clip["seed"]
    src = escape(relative_url(clip["video"], output), quote=True)
    return f'''<article class="player" id="player-{seed}"><span class="badge">Сгенерировано в HyNomas</span>
      <h3>Seed {seed}</h3><video id="video-{seed}" src="{src}" controls playsinline preload="metadata"
      aria-label="Сгенерированный ролик HyNomas, seed {seed}"></video>
      <div class="controls"><button type="button" data-step="-1" data-seed="{seed}">−1 кадр</button>
      <output id="frame-{seed}" for="range-{seed}">Кадр 000 / 119</output>
      <button type="button" data-step="1" data-seed="{seed}">+1 кадр</button></div>
      <input class="seek" id="range-{seed}" type="range" min="0" max="119" step="1" value="0"
       aria-label="Кадр ролика, seed {seed}"><p class="hash">SHA-256 {clip["sha256"]}</p></article>'''


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Отскоки камня от воды · HyNomas</title>
<style>
:root{color-scheme:light;--bg:#f4f1e9;--paper:#fffefa;--ink:#203139;--muted:#52646b;--line:#cdd5cc;--accent:#185e59;--soft:#e2eee7;--focus:#a64d13}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1150px;margin:auto;padding:clamp(16px,3vw,36px) clamp(14px,3vw,36px) 60px}h1,h2,h3,p{margin:0}h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.12;letter-spacing:-.025em}
h1{font-size:clamp(35px,6vw,62px);margin:10px 0}h2{font-size:clamp(26px,3.6vw,38px)}h3{font-size:20px;line-height:1.25}p,.muted{color:var(--muted)}
a{color:var(--accent)}button,input{font:inherit}button{cursor:pointer;color:inherit;background:var(--paper);border:1px solid var(--line);border-radius:9px;padding:7px 12px}
button:hover{border-color:var(--accent)}button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
.kicker{font-size:12px;letter-spacing:.14em;font-weight:750;text-transform:uppercase;color:var(--accent)}.intro{max-width:740px;font-size:17px}
nav,.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}nav{margin:18px 0}nav a{font-weight:650;text-decoration:none;border-bottom:1px solid var(--accent)}
.ref,.strip,.player{border:1px solid var(--line);border-radius:15px;background:var(--paper);min-width:0}.ref{display:flex;align-items:center;gap:16px;padding:12px;margin-top:20px}
.ref img{width:clamp(78px,15vw,125px);aspect-ratio:1;object-fit:cover;border-radius:9px;flex:none}.ref p{font-size:13px;margin-top:3px}.ref strong{display:block}
section{margin-top:32px}.section-intro{margin:4px 0 14px}.strip{padding:clamp(10px,1.8vw,18px);margin-bottom:12px}
.strip-head{display:flex;justify-content:space-between;align-items:end;gap:10px;flex-wrap:wrap;margin-bottom:10px}.badge{display:inline-block;background:var(--soft);color:var(--accent);font-size:11px;font-weight:750;letter-spacing:.05em;border-radius:99px;padding:3px 9px;margin-bottom:5px}
.muted,.hash{font-size:12px}.thumbs{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.thumb{padding:0;overflow:hidden;text-align:left;display:block;width:100%;background:#f5f5ee}
.thumb img{display:block;width:100%;aspect-ratio:1;object-fit:cover;background:#e4e6df}.thumb-text{display:block;padding:7px 9px;overflow-wrap:anywhere;line-height:1.25}.frame-num{display:block;font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums;margin-bottom:3px}.thumb strong{font-size:14px;font-weight:650}
.note{margin:9px 2px 0;font-size:13px;overflow-wrap:anywhere}.players{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.player{padding:12px;scroll-margin-top:12px}
video{display:block;width:100%;aspect-ratio:1;background:#182426;border-radius:9px;margin:9px 0}.controls{justify-content:space-between;gap:5px}.controls button{padding:6px 9px}.controls output{font-size:12px;font-variant-numeric:tabular-nums}.seek{width:100%;accent-color:var(--accent)}
.hash{overflow-wrap:anywhere;margin-top:6px}.prompt{margin-top:15px;color:var(--muted);overflow-wrap:anywhere}details summary{cursor:pointer;font-weight:650;color:var(--accent)}details p{margin:7px 0}
dialog{border:1px solid var(--line);border-radius:15px;background:var(--paper);color:var(--ink);width:min(92vw,760px);max-width:none;padding:14px;box-shadow:0 15px 55px #17282555}dialog::backdrop{background:#182426ad}
.modal-head{display:flex;align-items:center;justify-content:space-between;gap:10px}.modal-head strong{overflow-wrap:anywhere}.zoom-tools{display:flex;align-items:center;flex-wrap:wrap;gap:9px;margin:10px 0}.zoom-tools input{accent-color:var(--accent);max-width:130px}
.viewport{overflow:auto;max-height:64vh;background:#e6e7df;border-radius:8px}.viewport img{display:block;max-width:none;margin:auto}.modal-foot{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:10px}.modal-foot a{font-size:13px}
@media(max-width:760px){.players{grid-template-columns:1fr}.thumbs{grid-template-columns:repeat(2,minmax(0,1fr))}.strip-head{align-items:start}.ref{align-items:start}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
</style></head><body><main>
<header><div class="kicker">Лаборатория сцен · HyNomas</div><h1>Отскоки камня от воды</h1>
<p class="intro">Три сгенерированных ролика с одной фотографией и одинаковыми промптами. Сравните движение камня по стоп-кадрам и в плеерах.</p>
<nav aria-label="Разделы"><a href="#review-strips">Стоп-кадры</a><a href="#players">Плееры</a></nav></header>
<aside class="ref"><img src="__PHOTO__" alt="Опорная фотография человека у воды"><div>
<span class="kicker">Опорная фотография</span><strong>Кадр исходной съёмки · обрезка</strong>
<p>Это фотография для всех трёх генераций. Исходный ролик здесь не включён.</p>
<p><a href="https://commons.wikimedia.org/wiki/File:Rock_skipping_in_slow_motion2.webm">Rock skipping in slow motion2</a> · TonyRaccoon · <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a></p></div></aside>
<details class="prompt"><summary>Оба промпта для всех трёх роликов</summary>
<p><strong>Описание исходного кадра</strong><br>__REFERENCE__</p>
<p><strong>Действие в видео</strong><br>__PROMPT__</p></details>
<section id="review-strips"><h2>Стоп-кадры из роликов HyNomas</h2>
<p class="section-intro">Кадры извлечены из готовых MP4. Выберите кадр для увеличения и перехода к нему в плеере.</p>
__STRIPS__</section>
<section id="players"><h2>Плееры</h2><p class="section-intro">Шаг по кадрам и ползунок используют нумерацию от 0 до 119 при 24 кадрах/с.</p>
<div class="players">__PLAYERS__</div></section>
</main>
<dialog id="viewer" aria-label="Увеличенный стоп-кадр"><div class="modal-head"><strong id="viewer-title"></strong><button type="button" id="close">Закрыть</button></div>
<div class="zoom-tools"><label for="zoom">Масштаб</label><input id="zoom" type="range" min="1" max="4" step="0.25" value="1"><output id="zoom-value" for="zoom">1×</output></div>
<div class="viewport" id="viewport"><img id="zoom-image" alt=""></div>
<div class="modal-foot"><button type="button" id="to-player">Перейти к плееру</button><a id="full" target="_blank" rel="noopener">PNG в полном размере ↗</a></div></dialog>
<script>
"use strict";
const seeds=[9017,35161,52489], fps=24, last=119, players={};
const $=id=>document.getElementById(id), clamp=n=>Math.max(0,Math.min(last,Math.round(n)));
const pad=n=>String(n).padStart(3,"0");
function show(seed,n){
 const p=players[seed];p.frame=n;$("frame-"+seed).textContent="Кадр "+pad(n)+" / 119";
 $("range-"+seed).value=n;
 for(const b of document.querySelectorAll('[data-step][data-seed="'+seed+'"]'))
  b.disabled=Number(b.dataset.step)<0?n===0:n===last;
}
function seek(seed,n){
 const p=players[seed];n=clamp(n);p.video.pause();show(seed,n);
 if(p.video.readyState>=1){p.pending=null;p.video.currentTime=(n+.25)/fps}
 else p.pending=n;
}
for(const seed of seeds){
 const video=$("video-"+seed),range=$("range-"+seed);players[seed]={video,frame:0,pending:null};show(seed,0);
 video.addEventListener("loadedmetadata",()=>{const p=players[seed];if(p.pending!==null)seek(seed,p.pending)});
 const sync=()=>{const p=players[seed];if(p.pending===null&&!video.seeking)
  show(seed,Math.min(last,Math.max(0,Math.floor(video.currentTime*fps+.0001))))};
 for(const event of ["timeupdate","seeked","ended"])video.addEventListener(event,sync);
 range.addEventListener("input",()=>seek(seed,Number(range.value)));
}
for(const b of document.querySelectorAll("[data-step]"))b.addEventListener("click",()=>{
 const s=Number(b.dataset.seed);seek(s,players[s].frame+Number(b.dataset.step));
});
const dialog=$("viewer"),img=$("zoom-image"),zoom=$("zoom"),view=$("viewport");let active=null;
function resize(){const z=Number(zoom.value),base=Math.min(416,Math.max(100,view.clientWidth));
 img.style.width=Math.round(base*z)+"px";$("zoom-value").textContent=z+"×";
}
for(const b of document.querySelectorAll(".thumb"))b.addEventListener("click",()=>{
 const s=Number(b.dataset.seed),n=Number(b.dataset.frame);active=s;seek(s,n);
 $("viewer-title").textContent="Генерация · seed "+s+" · кадр "+pad(n)+" · "+b.dataset.label;
 img.src=b.dataset.image;img.alt="Кадр "+n+" · "+b.dataset.label;$("full").href=b.dataset.image;
 zoom.value=1;dialog.showModal();resize();view.scrollLeft=0;view.scrollTop=0;
});
zoom.addEventListener("input",resize);window.addEventListener("resize",()=>{if(dialog.open)resize()});
$("close").addEventListener("click",()=>dialog.close());
$("to-player").addEventListener("click",()=>{dialog.close();$("player-"+active).scrollIntoView({block:"start"})});
</script></body></html>"""


def build(root, output=None):
    root = Path(root).resolve()
    output = Path(output).resolve() if output else root / "gallery"
    require(
        output != root
        and all(
            output != root / str(s) and root / str(s) not in output.parents
            for s in SEEDS
        ),
        "Output must not overwrite input directories",
    )
    clips, prompts = load_clips(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".skip-gallery-", dir=output.parent
    ) as temp:
        stage = Path(temp)
        stills = stage / "stills"
        stills.mkdir()
        for clip in clips:
            extract_frames(clip, stills)
        page = (
            PAGE.replace(
                "__PHOTO__",
                escape(
                    relative_url(root / str(SEEDS[0]) / "source.png", output),
                    quote=True,
                ),
            )
            .replace("__REFERENCE__", escape(prompts["reference"]))
            .replace("__PROMPT__", escape(prompts["action"]))
            .replace("__STRIPS__", "\n".join(map(strip_html, clips)))
            .replace("__PLAYERS__", "\n".join(player_html(c, output) for c in clips))
        )
        (stage / "index.html").write_text(page, encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        (output / "stills").mkdir(exist_ok=True)
        for path in stills.iterdir():
            os.replace(path, output / "stills" / path.name)
        os.replace(stage / "index.html", output / "index.html")
    return output / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        print(build(args.root, args.output))
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Gallery: {exc}\n")


if __name__ == "__main__":
    main()
