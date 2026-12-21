#!/usr/bin/env python3
"""Build a self-contained, offline viewer for scene-token response maps."""

import argparse
import base64
import json
import math
from pathlib import Path


def build(results, frames_dir):
    frames = results["frames"]
    if not frames:
        raise ValueError("No frames")
    seen = set()
    for frame in frames:
        name = frame["id"]
        if (
            not name
            or any(not (c.isalnum() or c in "_-") for c in name)
            or name in seen
        ):
            raise ValueError(f"Invalid or duplicate frame ID: {name}")
        seen.add(name)
        image = (frames_dir / (name + ".png")).read_bytes()
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Not a PNG: {name}")
        frame["image"] = "data:image/png;base64," + base64.b64encode(image).decode(
            "ascii"
        )
        for arm in frame["arms"]:
            for key in ("palm", "elbow", "shoulder"):
                point = arm[key]
                if len(point) != 2 or not all(
                    isinstance(v, (float, int)) and 0 <= v < 192 for v in point
                ):
                    raise ValueError(f"Invalid {key} in {name}")
        for layer, maps in frame["maps"].items():
            if len(maps) != len(frame["arms"]):
                raise ValueError(f"Arm/map count mismatch: {name} {layer}")
            for m in maps:
                if type(m["source"]) is not int or not 0 <= m["source"] < 256:
                    raise ValueError("Invalid source token")
                if len(m["values"]) != 256 or not all(
                    isinstance(v, (float, int)) and math.isfinite(v) and v >= 0
                    for v in m["values"]
                ):
                    raise ValueError("Expected 256 finite nonnegative values")
                for key, point in m.get("predicted", {}).items():
                    if (
                        key not in ("elbow", "shoulder")
                        or len(point) != 2
                        or not all(
                            isinstance(v, (float, int)) and 0 <= v < 192 for v in point
                        )
                    ):
                        raise ValueError("Invalid predicted point")
    data = json.dumps(frames, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return PAGE.replace("__DATA__", data)


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen Image · Scene token response</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10141c;color:#e5eaf2;font:15px/1.5 system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:28px clamp(16px,3vw,48px)}h1{font-size:clamp(26px,3vw,42px);line-height:1.15;margin:5px 0 10px;letter-spacing:-.045em}
.eyebrow{color:#8da9d9;text-transform:uppercase;font-size:11px;letter-spacing:.17em;font-weight:700}
p{margin:0;color:#aab6c9}.controls,.legend,.panel{background:#19212d;border:1px solid #303b4c;border-radius:14px}
.controls{display:flex;gap:18px;align-items:end;flex-wrap:wrap;padding:16px;margin:22px 0 16px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#b4c0d2;font-weight:600}
select{background:#101722;color:#edf2fa;border:1px solid #46546b;border-radius:8px;padding:9px 30px 9px 10px;font:inherit;font-size:14px;max-width:100%}
.check{flex-direction:row;align-items:center;gap:7px;padding-bottom:8px;font-size:14px}input{accent-color:#8eb5ff}
.legend{padding:14px 18px;display:flex;gap:20px;align-items:center;flex-wrap:wrap;margin-bottom:18px}
.scale{min-width:200px;flex:1;max-width:400px}.bar{height:12px;border-radius:4px;background:linear-gradient(90deg,#231c42,#563a83,#b34273,#ec754d,#f5c653,#fff3af)}
.ends{display:flex;justify-content:space-between;color:#b7c3d4;font-size:11px;font-variant-numeric:tabular-nums}
.key{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:#c3cddd;align-items:center}
.symbol{display:inline-block;width:12px;height:12px;vertical-align:-1px;margin-right:4px;border:2px solid white}
.palm{border-color:#50e4e0;border-radius:50%}.elbow{border-color:#8bf0a7;border-radius:50%}.shoulder{border-color:#91b4ff;border-radius:50%}.pred{border-color:#fff;transform:rotate(45deg);width:10px;height:10px}.src{border-color:#fff;border-style:dashed}
.direction{font-size:13px;margin:0 0 12px;color:#c3cddd}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:16px;align-items:start}
.panel{padding:14px;min-width:0}.panel h2{font-size:17px;margin:0 0 2px}.sub{font-size:12px;color:#aab6c9;min-height:36px;margin-bottom:8px}
canvas{display:block;width:100%;aspect-ratio:1;background:#0c1118;border-radius:8px;image-rendering:auto;touch-action:pan-y}
.read{font-size:12px;color:#b9c6d8;font-variant-numeric:tabular-nums;min-height:35px;padding:8px 0 0;overflow-wrap:anywhere}
.metrics{border-top:1px solid #303b4c;margin-top:8px;padding-top:9px;font-size:12px;color:#c2cddd}
.metric{margin:4px 0;font-variant-numeric:tabular-nums}.foot{margin-top:18px;font-size:13px;max-width:900px}
</style>
<main><div class="eyebrow">Scene response / token study</div>
<h1>Scene token response</h1><p>Compare the two arms. H7 alternate changes the perturbation direction at the same strength.</p>
<div class="controls">
<label>Frame<select id="frame"></select></label><label>Map / layer<select id="layer"></select></label>
<label>Color scale<select id="scale"><option value="log">Logarithmic</option><option value="linear">Linear</option></select></label>
<label class="check"><input type="checkbox" id="joints" checked> Manual joints</label>
<label class="check"><input type="checkbox" id="predicted" checked> Predicted points</label>
<label class="check"><input type="checkbox" id="overlay" checked> Show frame under map</label>
</div>
<div class="legend"><div class="scale"><div class="bar"></div><div class="ends"><span>0</span><span id="max"></span></div></div>
<div class="key"><span><i class="symbol palm"></i>Manual palm</span><span><i class="symbol elbow"></i>Manual elbow</span><span><i class="symbol shoulder"></i>Manual shoulder</span><span><i class="symbol pred"></i>Estimate (joint color)</span><span><i class="symbol src"></i>Source token</span></div></div>
<p id="direction" class="direction"></p>
<div id="grid" class="grid"></div>
<p class="foot">Colors share one scale across frames and interventions for the selected layer. The source token is outlined and excluded from the scale maximum. Hover over a map for its raw value, including at the source. In each response panel, bright marks belong to the active arm and muted marks to the other arm. Manual marks are annotations. Diamonds use the palm click, geometry and the selected response map. Ratios compare two known positions and do not enter the estimates. Spatial response alone does not establish a causal connection to a joint.</p>
</main>
<script>
const frames = __DATA__;
const $ = (id) => document.getElementById(id);
const colors = [
  [35, 28, 66],
  [86, 58, 131],
  [179, 66, 115],
  [236, 117, 77],
  [245, 198, 83],
  [255, 243, 175],
];
const images = frames.map((f) => {
  let im = new Image();
  im.src = f.image;
  return im;
});
const fmt = (v) =>
  Number(v)
    .toPrecision(4)
    .replace(/(?:\.0+|(?:(\.\d*?)0+))(?=e|$)/, "$1");
function color(t) {
  let z = Math.max(0, Math.min(1, t)) * (colors.length - 1),
    i = Math.min(colors.length - 2, Math.floor(z)),
    a = z - i;
  return colors[i].map((v, k) => Math.round(v + (colors[i + 1][k] - v) * a));
}
function option(sel, values) {
  sel.replaceChildren(
    ...values.map((v) => {
      let o = document.createElement("option");
      o.value = v;
      o.textContent = v;
      return o;
    }),
  );
}
option(
  $("frame"),
  frames.map((f) => f.id),
);
function layerOptions() {
  let prev = $("layer").value;
  let f = frames[$("frame").selectedIndex];
  option($("layer"), Object.keys(f.maps));
  if ([...$("layer").options].some((o) => o.value === prev)) $("layer").value = prev;
}

function coord(p) {
  return p.map((v) => ((v + 0.5) * 512) / 192);
}
function mark(ctx, p, kind, stroke) {
  let [x, y] = coord(p);
  ctx.beginPath();
  if (kind === "pred") {
    ctx.moveTo(x, y - 8);
    ctx.lineTo(x + 8, y);
    ctx.lineTo(x, y + 8);
    ctx.lineTo(x - 8, y);
    ctx.closePath();
  } else ctx.arc(x, y, 7, 0, Math.PI * 2);
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 3;
  ctx.stroke();
}
function draw(canvas, f, m, armIndex) {
  let ctx = canvas.getContext("2d"),
    idx = frames.indexOf(f),
    im = images[idx];
  ctx.clearRect(0, 0, 512, 512);
  ctx.fillStyle = "#111722";
  ctx.fillRect(0, 0, 512, 512);
  if (im.complete && im.naturalWidth && (!m || $("overlay").checked))
    ctx.drawImage(im, 0, 0, 512, 512);
  if (m) {
    let max = Number(canvas.dataset.max),
      mode = $("scale").value;
    for (let i = 0; i < 256; i++) {
      if (i === m.source) continue;
      let v = m.values[i],
        t = max ? (mode === "log" ? Math.log1p(v / (max / 100)) / Math.log1p(100) : v / max) : 0;
      let c = color(t);
      ctx.fillStyle = "rgba(" + c.join(",") + "," + ($("overlay").checked ? 0.7 : 1) + ")";
      ctx.fillRect((i % 16) * 32, Math.floor(i / 16) * 32, 32, 32);
    }
    let x = (m.source % 16) * 32,
      y = Math.floor(m.source / 16) * 32;
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#111827";
    ctx.lineWidth = 6;
    ctx.strokeRect(x + 2, y + 2, 28, 28);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.strokeRect(x + 2, y + 2, 28, 28);
    ctx.restore();
  }
  if ($("joints").checked)
    for (let [i, a] of f.arms.entries()) {
      ctx.save();
      if (m && i !== armIndex) ctx.globalAlpha = 0.42;
      for (let [k, c] of [
        ["palm", "#50e4e0"],
        ["elbow", "#8bf0a7"],
        ["shoulder", "#91b4ff"],
      ])
        mark(ctx, a[k], k, c);
      ctx.restore();
    }
  if (m && $("predicted").checked && m.predicted)
    for (let [k, p] of Object.entries(m.predicted))
      mark(ctx, p, "pred", k === "elbow" ? "#8bf0a7" : "#91b4ff");
}
function render() {
  let f = frames[$("frame").selectedIndex],
    layer = $("layer").value,
    all = frames.flatMap((r) => r.maps[layer] || []);
  let max = 0;
  for (let m of all)
    for (let i = 0; i < 256; i++) if (i !== m.source) max = Math.max(max, m.values[i]);
  $("max").textContent = fmt(max) + " max · " + $("scale").value;
  let reverse = layer.endsWith("from elbow") || layer.endsWith("from shoulder");
  $("direction").textContent = reverse
    ? "Reverse intervention from a known " +
      (layer.endsWith("from elbow") ? "elbow" : "shoulder") +
      " token. Bright circles mark the active arm."
    : "Palm intervention. Bright circles mark the active arm, and muted circles mark the other arm.";
  let grid = $("grid");
  grid.replaceChildren();
  let entries = [null, ...(f.maps[layer] || [])];
  for (let [j, m] of entries.entries()) {
    let panel = document.createElement("section");
    panel.className = "panel";
    let h = document.createElement("h2");
    h.textContent = m ? "Arm " + j + " · response" : "Original frame";
    panel.append(h);
    let sourceJoint = layer.endsWith("from elbow")
      ? "elbow"
      : layer.endsWith("from shoulder")
        ? "shoulder"
        : "palm";
    let sub = document.createElement("div");
    sub.className = "sub";
    sub.textContent = m
      ? "From " +
        sourceJoint +
        " · token " +
        m.source +
        " (" +
        (m.source % 16) +
        ", " +
        Math.floor(m.source / 16) +
        ")"
      : f.id + " · unmodified";
    panel.append(sub);
    let canvas = document.createElement("canvas");
    canvas.width = canvas.height = 512;
    canvas.dataset.max = max;
    canvas.setAttribute("aria-label", h.textContent);
    panel.append(canvas);
    let read = document.createElement("div");
    read.className = "read";
    read.textContent = m
      ? "Hover to inspect raw token response."
      : "Manual annotations shown when enabled.";
    panel.append(read);
    if (m) {
      canvas.addEventListener("pointermove", (e) => {
        let r = canvas.getBoundingClientRect(),
          x = Math.min(15, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * 16))),
          y = Math.min(15, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * 16))),
          i = y * 16 + x;
        read.textContent =
          "Token " +
          i +
          " (" +
          x +
          ", " +
          y +
          ") · raw " +
          String(m.values[i]) +
          (i === m.source ? " · source" : "");
      });
      let metrics = document.createElement("div");
      metrics.className = "metrics";
      let arm = f.arms[j - 1];
      for (let k of ["elbow", "shoulder"]) {
        let line = document.createElement("div");
        line.className = "metric";
        let pred = m.predicted && m.predicted[k];
        let error = pred ? Math.hypot(pred[0] - arm[k][0], pred[1] - arm[k][1]) : null;
        line.textContent =
          k +
          " · manual (" +
          arm[k].join(", ") +
          ")" +
          (pred
            ? " · estimate (" +
              pred.map((v) => v.toFixed(1)).join(", ") +
              ") · error " +
              error.toFixed(1) +
              " px"
            : " · no estimate");
        metrics.append(line);
      }
      panel.append(metrics);
      if (m.responses) {
        let values = document.createElement("div");
        values.className = "metrics";
        values.textContent = "Response at manual points · own / other arm";
        for (let [k, v] of Object.entries(m.responses)) {
          let line = document.createElement("div");
          line.className = "metric";
          let ratio = v[1] > 0 ? " (" + (v[0] / v[1]).toFixed(2) + "×)" : "";
          line.textContent = k + " · " + fmt(v[0]) + " / " + fmt(v[1]) + ratio;
          values.append(line);
        }
        panel.append(values);
      }
    }
    grid.append(panel);
    draw(canvas, f, m, j - 1);
    if (!images[frames.indexOf(f)].complete)
      images[frames.indexOf(f)].addEventListener("load", () => draw(canvas, f, m, j - 1), {
        once: true,
      });
  }
}
$("frame").onchange = () => {
  layerOptions();
  render();
};
for (let id of ["layer", "scale", "joints", "predicted", "overlay"]) $(id).onchange = render;
layerOptions();
render();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        build(json.loads(args.results.read_text()), args.frames_dir), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
