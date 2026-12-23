"""Build a local, offline click-region inspection report."""

import argparse
import html
import json
import math
from collections import Counter
from pathlib import Path
from urllib.parse import quote

ARMS = (
    ("regions", "Direct", "blind.json"),
    ("parents", "Neighbor parents", "parent-blind.json"),
    ("grid", "Scene grid", "grid-blind.json"),
)


def esc(value):
    return html.escape(str(value), quote=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def asset(root, relative):
    if not (root / relative).is_file():
        raise FileNotFoundError(root / relative)
    return quote(relative, safe="/")


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite coordinate")
    return value


def background_like(record, width, height):
    return (
        record["bbox"] == [0, 0, width, height] and record["area_pixels"] * 5 >= 3 * width * height
    )


def caption_warning(text):
    # Preserve the actual answer for inspection, even when generation loops.
    words = text.lower().split()
    triples = Counter(zip(words, words[1:], words[2:]))
    return any(count >= 3 for count in triples.values())


def mask_view(src, bbox, width, height):
    left, top, right, bottom = map(number, bbox)
    w, h = right - left, bottom - top
    if w <= 0 or h <= 0:
        return '<div class="empty">Empty mask</div>'
    return (
        f'<div class="mask-window" style="aspect-ratio:{w}/{h};width:min(100%,calc(var(--height) * {w/h}))">'
        f'<img alt="Mask within selected bounds" src="{esc(src)}" '
        f'style="width:{100*width/w}%;height:{100*height/h}%;'
        f'left:{-100*left/w}%;top:{-100*top/h}%"></div>'
    )


def build(root):
    root = Path(root)
    source = asset(root, "generation/image.png")
    arms = []
    for key, title, caption_file in ARMS:
        stats = read_json(root / key / "stats.json")
        captions = read_json(root / caption_file)["results"]
        by_index = {entry["index"]: entry for entry in captions}
        records = stats["regions"]
        if not records:
            raise ValueError(f"No regions in {key}")
        width, height = map(number, stats["source_size"])
        if width <= 0 or height <= 0:
            raise ValueError("Invalid source size")
        items = []
        for index, record in enumerate(records):
            ident = str(record["id"])
            if not ident.isascii() or not ident.isdigit():
                raise ValueError(f"Invalid region id in {key}")
            if index not in by_index:
                raise ValueError(f"Missing caption result {index} in {caption_file}")
            mask = asset(root, f"{key}/masks/{ident}.png")
            crop = asset(root, f"{key}/crops/{ident}.png") if record["bbox"] else None
            child = asset(root, f"{key}/children/{ident}.png") if key != "regions" else mask
            items.append((record, by_index[index], mask, crop, child))
        arms.append((key, title, caption_file, width, height, items))

    reference = [str(item[0]["id"]) for item in arms[0][5]]
    for _, _, _, width, height, items in arms:
        if [str(item[0]["id"]) for item in items] != reference:
            raise ValueError("Arm region ids do not match")
        if (width, height) != arms[0][3:5]:
            raise ValueError("Arm source sizes do not match")
        for a, b in zip(arms[0][5], items):
            if a[0]["click"] != b[0]["click"]:
                raise ValueError("Arm click coordinates do not match")

    width, height = arms[0][3:5]
    hotspots = []
    for index, (record, *_) in enumerate(arms[0][5]):
        x, y = map(number, record["click"])
        hotspots.append(
            f'<button class="spot" data-pick="{index}" style="left:{100*x/width}%;'
            f'top:{100*y/height}%" aria-label="Select click {esc(record["id"])}">'
            f'{esc(record["id"])}</button>'
        )

    tabs, panels = [], []
    for arm_index, (key, title, captions, width, height, items) in enumerate(arms):
        tabs.append(f'<button class="tab" data-arm="{arm_index}">{esc(title)}</button>')
        details, rows = [], []
        for index, (record, caption, mask, crop, child) in enumerate(items):
            ident = record["id"]
            area = record["area_pixels"]
            bbox = record["bbox"]
            x, y = record["click"]
            warning = background_like(record, width, height)
            badge = (
                '<span class="warn">Background-like</span>'
                if warning
                else '<span class="neutral">Not background-like</span>'
            )
            caption_text = caption.get("caption")
            if caption_text is None:
                caption_text = f'No caption · {caption.get("status", "unknown status")}'
            if caption_warning(caption_text):
                badge += '<span class="warn">Repeated phrase · inspect caption</span>'
            crop_view = (
                f'<img src="{esc(crop)}" alt="Selected region crop">'
                if crop
                else '<div class="empty">Empty crop</div>'
            )
            child_view = (
                mask_view(child, bbox, width, height)
                if bbox
                else '<div class="empty">Empty mask</div>'
            )
            selection_view = (
                mask_view(mask, bbox, width, height)
                if bbox
                else '<div class="empty">Empty mask</div>'
            )
            parent = record.get("parent", {})
            reason = parent.get("reason", "Direct mask").replace("_", " ").capitalize()
            raw = esc(
                json.dumps(
                    {"region": record, "caption_result": caption}, ensure_ascii=False, indent=2
                )
            )
            details.append(
                f"""
<section class="detail" data-index="{index}" hidden>
  <div class="eyebrow">Click {esc(ident)} · ({esc(x)}, {esc(y)})</div>
  <h2>Region {esc(ident)}</h2>
  <blockquote>{esc(caption_text)}</blockquote>
  <div class="facts"><span>{esc(area)} px</span><span>{100*number(area)/(width*height):.2f}% of frame</span>
  <span>Bounds {esc(bbox)}</span>{badge}<span>{esc(reason)}</span></div>
  <p class="note">Background-like means the mask touches all four frame bounds and covers at least 60% of the frame. It is a geometric heuristic.</p>
  <div class="images">
    <figure><div class="crop">{crop_view}</div><figcaption>Selected crop</figcaption></figure>
    <figure><div class="crop">{selection_view}</div><figcaption>Selected mask · bounds</figcaption></figure>
    <figure><div class="crop">{child_view}</div><figcaption>Child mask · selected bounds</figcaption></figure>
  </div>
  <details><summary>Raw region and caption fields</summary><pre>{raw}</pre></details>
</section>"""
            )
            rows.append(
                f'<button class="row" data-pick="{index}"><b>{esc(ident)}</b>'
                f"<span>{esc(area)} px</span>{badge}</button>"
            )
        panels.append(
            f"""<div class="panel" data-panel="{arm_index}" hidden>
<div class="links"><a href="{key}/stats.json">Region statistics JSON</a>
<a href="{captions}">Blind captions JSON</a></div>
<div class="detail-wrap">{''.join(details)}</div>
<div class="overview"><h3>All clicks</h3>{''.join(rows)}</div></div>"""
        )

    features = (
        '<a href="features.html">See feature swaps</a>'
        if (root / "features.html").is_file()
        else ""
    )
    controls = (
        '<a href="clicks.json">Click controls JSON</a>' if (root / "clicks.json").is_file() else ""
    )
    page = TEMPLATE.replace("<!--SOURCE-->", esc(source)).replace("<!--SPOTS-->", "".join(hotspots))
    page = page.replace("<!--CONTROLS-->", controls + features)
    page = page.replace("<!--TABS-->", "".join(tabs)).replace("<!--PANELS-->", "".join(panels))
    output = root / "clicks.html"
    output.write_text(page, encoding="utf-8")
    return output


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Click region review</title>
<style>
:root{color-scheme:light;--ink:#182736;--muted:#536577;--line:#d7e0e8;--accent:#155b83;--paper:#fff;--bg:#f1f5f8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}
main{max-width:1250px;margin:auto;padding:26px}header{margin-bottom:20px}h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.04em}h2{font-size:25px;letter-spacing:-.025em}header p,.note,figcaption{color:var(--muted)}
.layout{display:grid;grid-template-columns:minmax(260px, .9fr) minmax(0,1.3fr);gap:20px;align-items:start}
.card,.panel{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:16px;box-shadow:0 3px 14px #20344809}
.source{position:relative;line-height:0;margin:12px 0;border-radius:9px;overflow:hidden}.source img{width:100%;display:block}
button{font:inherit;cursor:pointer;color:inherit}button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #e6a329;outline-offset:2px}
.spot{position:absolute;transform:translate(-50%,-50%);border:1px solid white;border-radius:20px;background:#17384c;color:white;font-size:11px;line-height:1;padding:4px 6px;box-shadow:0 1px 4px #0008}
.spot.active{background:#efb848;color:#172533;z-index:2;border-color:#182736}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}.tab{border:1px solid var(--line);background:var(--paper);border-radius:20px;padding:7px 13px}.tab.active{background:var(--accent);color:white;border-color:var(--accent)}
.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);font-weight:650}
blockquote{margin:12px 0;padding:12px 15px;border-left:3px solid var(--accent);background:var(--bg);border-radius:0 8px 8px 0;white-space:pre-wrap;overflow-wrap:anywhere}
.facts,.links{display:flex;flex-wrap:wrap;gap:7px;align-items:center}.facts span,.warn,.neutral{font-size:12px;border-radius:6px;padding:3px 7px;background:#eaf0f5}.facts .warn,.warn{background:#fff0d2;color:#694300}.note{font-size:12px;margin:10px 0}
.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;margin:15px 0}.crop{--height:145px;height:var(--height);display:flex;align-items:center;justify-content:center;background:#e7edf2;border-radius:8px;overflow:hidden}.crop>img{max-width:100%;max-height:100%;image-rendering:auto}.mask-window{position:relative;overflow:hidden;max-width:100%;max-height:100%;width:100%;background:#222}.mask-window img{position:absolute;max-width:none;max-height:none}
figcaption{font-size:12px;padding:4px 0}.links{font-size:12px;margin-bottom:12px}a{color:var(--accent)}details{border-top:1px solid var(--line);padding-top:8px}summary{cursor:pointer;color:var(--muted)}pre{overflow:auto;max-height:320px;font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere}
.overview{border-top:1px solid var(--line);margin-top:18px;padding-top:12px}.row{display:flex;align-items:center;gap:10px;width:100%;text-align:left;border:0;border-bottom:1px solid var(--line);background:transparent;padding:7px 5px;font-size:13px}.row b{min-width:32px}.row span:last-child{margin-left:auto}.row.active{background:#e3eff7}.row .neutral{background:transparent;color:var(--muted)}
[hidden]{display:none!important}@media(max-width:760px){main{padding:12px}.layout{grid-template-columns:1fr}.source{max-width:480px;margin:12px auto}.crop{--height:110px}}
</style></head><body><main>
<header><div class="eyebrow">Scene response · local review</div><h1>Click region review</h1>
<p>Inspect the source, compare mask selection methods, and read the blind captions.</p></header>
<div class="layout"><aside class="card"><h3>Source image</h3>
<div class="source"><img src="<!--SOURCE-->" alt="Source image with numbered click locations"><!--SPOTS--></div>
<p class="note">Select a numbered point to inspect its region.</p><div class="links"><!--CONTROLS--></div></aside>
<div><nav class="tabs" aria-label="Selection method"><!--TABS--></nav><!--PANELS--></div></div>
</main><script>
let arm=2, pick=0;
function update(){
 document.querySelectorAll('[data-arm]').forEach(e=>{let on=+e.dataset.arm===arm;e.classList.toggle('active',on);e.setAttribute('aria-pressed',on)});
 document.querySelectorAll('[data-panel]').forEach(e=>{e.hidden=+e.dataset.panel!==arm});
 document.querySelectorAll('.detail').forEach(e=>{e.hidden=+e.dataset.index!==pick});
 document.querySelectorAll('[data-pick]').forEach(e=>{let on=+e.dataset.pick===pick;e.classList.toggle('active',on);e.setAttribute('aria-pressed',on)});
}
document.querySelectorAll('[data-arm]').forEach(e=>e.addEventListener('click',()=>{arm=+e.dataset.arm;update()}));
document.querySelectorAll('[data-pick]').forEach(e=>e.addEventListener('click',()=>{pick=+e.dataset.pick;update()}));
update();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(build(args.root))


if __name__ == "__main__":
    main()
