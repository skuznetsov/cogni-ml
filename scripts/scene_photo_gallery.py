"""Build an offline viewer for real single-photo drag experiments."""

import argparse
import json
import math
from pathlib import Path


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _pair(value, label):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must contain two coordinates")
    return [_number(value[0], label), _number(value[1], label)]


def _asset(root, value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a relative image path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must stay inside the gallery root")
    resolved = (root / path).resolve()
    if root not in resolved.parents or not resolved.is_file():
        raise ValueError(f"Missing or invalid {label}: {value}")
    return path.as_posix()


def _coefficients(value, label):
    if not isinstance(value, list) or len(value) != 5:
        raise ValueError(f"{label} must have five coefficient planes")
    for plane in value:
        if not isinstance(plane, list) or len(plane) != 2:
            raise ValueError(f"{label} must have two output channels per plane")
        for channel in plane:
            if not isinstance(channel, list) or len(channel) != 32:
                raise ValueError(f"{label} must have 32 rows per channel")
            for row in channel:
                if not isinstance(row, list) or len(row) != 32:
                    raise ValueError(f"{label} must have 32 columns per row")
                for coefficient in row:
                    _number(coefficient, label)


def gallery_data(root):
    """Read and validate the payload used by the offline page."""
    root = root.resolve()
    data = json.loads((root / "results.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("results.json needs a non-empty cases list")

    cases = []
    case_ids = set()
    for index, case in enumerate(data["cases"]):
        label = f"case {index}"
        if not isinstance(case, dict):
            raise ValueError(f"{label} must be an object")
        case_id = case.get("id")
        title = case.get("title")
        if not isinstance(case_id, str) or not case_id or case_id in case_ids:
            raise ValueError(f"{label} needs a unique id")
        if not isinstance(title, str) or not title:
            raise ValueError(f"{label} needs a title")
        case_ids.add(case_id)

        points = case.get("points")
        methods = case.get("methods")
        after = case.get("after")
        if not isinstance(points, list) or not isinstance(methods, dict) or not methods:
            raise ValueError(f"{label} needs points and at least one method")
        checked_points = []
        for point_index, point in enumerate(points):
            point_label = f"{label} point {point_index}"
            if not isinstance(point, dict) or not isinstance(point.get("name"), str):
                raise ValueError(f"{point_label} needs a name")
            role = point.get("role")
            if role not in ("mobile", "fixed"):
                raise ValueError(f"{point_label} role must be mobile or fixed")
            checked_points.append(
                {
                    "name": point["name"],
                    "xy": _pair(point.get("xy"), f"{point_label} xy"),
                    "end": _pair(point.get("end"), f"{point_label} end"),
                    "role": role,
                }
            )
        if after is None and checked_points:
            raise ValueError(f"{label} without an after photo cannot have reference points")
        if after is not None:
            after = _asset(root, after, f"{label} after")

        checked_methods = {}
        for method, result in methods.items():
            if not isinstance(method, str) or not method or not isinstance(result, dict):
                raise ValueError(f"{label} has an invalid method")
            _coefficients(result.get("coeff"), f"{label}/{method} coeff")
            checked = {"coeff": result["coeff"]}
            if after is not None:
                checked.update(
                    {
                        "mobile": _number(result.get("mobile"), f"{label}/{method} mobile"),
                        "fixed": _number(result.get("fixed"), f"{label}/{method} fixed"),
                        "grip_error": _number(
                            result.get("grip_error"), f"{label}/{method} grip_error"
                        ),
                    }
                )
            checked_methods[method] = checked

        cases.append(
            {
                "id": case_id,
                "title": title,
                "source": _asset(root, case.get("source"), f"{label} source"),
                "after": after,
                "grip": _pair(case.get("grip"), f"{label} grip"),
                "drag": _pair(case.get("drag"), f"{label} drag"),
                "points": checked_points,
                "methods": checked_methods,
            }
        )

    credits = data.get("credits")
    if not isinstance(credits, list):
        raise ValueError("results.json needs a credits list")
    checked_credits = []
    for index, credit in enumerate(credits):
        label = f"credit {index}"
        if not isinstance(credit, dict):
            raise ValueError(f"{label} must be an object")
        entry = {}
        for field in ("name", "url", "author", "license", "license_url"):
            value = credit.get(field)
            if not isinstance(value, str):
                raise ValueError(f"{label} needs {field}")
            if field in ("url", "license_url") and not value.lower().startswith(
                ("https://", "http://")
            ):
                raise ValueError(f"{label} {field} must be an HTTP(S) URL")
            entry[field] = value
        checked_credits.append(entry)

    descriptions = data.get("descriptions", {})
    if not isinstance(descriptions, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in descriptions.items()
    ):
        raise ValueError("descriptions must map method names to text")
    return {"cases": cases, "credits": checked_credits, "descriptions": descriptions}


def write(root):
    root = root.resolve()
    payload = json.dumps(gallery_data(root), separators=(",", ":"), allow_nan=False)
    html = HTML.replace("__DATA__", payload.replace("<", "\\u003c"))
    (root / "index.html").write_text(html, encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Photo Motion Lab</title>
<style>
:root{color-scheme:light;--ink:#1d312d;--muted:#63736c;--line:#d8dfd9;--paper:#f3f5ef;--card:#fff;--green:#176a57;--orange:#df7047;--blue:#3774a5}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{width:min(1180px,94vw);margin:30px auto 48px}header.top{display:flex;justify-content:space-between;align-items:center;gap:20px;padding:0 0 15px;border-bottom:1px solid #bdc9c0}
.brand,.eyebrow,.label{font-size:11px;font-weight:750;letter-spacing:1.35px;text-transform:uppercase}.brand{color:var(--green)}.offline{color:var(--muted);font-size:12px}
h1{font:normal clamp(36px,5vw,58px)/1.03 Georgia,"Times New Roman",serif;letter-spacing:-1.4px;margin:27px 0 8px}.intro{max-width:720px;color:#54645e;margin:0 0 20px}
.controls{display:grid;grid-template-columns:minmax(220px,1.4fr) minmax(170px,1fr) auto auto;gap:12px;align-items:end;margin:22px 0 14px}
label.control{display:grid;gap:5px;color:var(--muted);font-size:11px;font-weight:750;letter-spacing:1px;text-transform:uppercase}
select,button{min-height:41px;border:1px solid #c5d0c8;border-radius:8px;background:#fff;color:var(--ink);font:inherit;font-size:14px;font-weight:500;padding:9px 12px}
select:focus-visible,button:focus-visible,.grip:focus-visible{outline:3px solid #75ad98;outline-offset:2px}button{cursor:pointer}button:hover{border-color:var(--green)}
.toggle{display:flex;align-items:center;gap:8px;min-height:41px;color:var(--muted);font-size:13px;white-space:nowrap}.toggle input{width:17px;height:17px;accent-color:var(--green)}
.trial{min-height:36px;color:var(--muted);font-size:13px;margin:0 0 12px}.trial strong{color:var(--green)}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:16px}.photo-card,.summary,.credits{border:1px solid var(--line);border-radius:14px;background:var(--card);box-shadow:0 3px 12px #23352a08}
.photo-card{padding:14px}.photo-title{display:flex;justify-content:space-between;align-items:center;gap:12px;margin:0 0 9px}.photo-title h2{font-size:17px;margin:0}.kind{font-size:10px;font-weight:750;letter-spacing:1.2px;text-transform:uppercase;color:var(--muted)}
.frame{position:relative;aspect-ratio:1;background:#e9ede8;border-radius:9px;overflow:hidden}.frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}.frame canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
button.grip{position:absolute;z-index:2;width:25px;height:25px;min-width:0;min-height:0;line-height:0;border:3px solid white;border-radius:50%;background:var(--orange);box-shadow:0 0 0 2px #182520b0,0 2px 6px #0005;transform:translate(-50%,-50%);padding:0;touch-action:none;cursor:grab}button.grip:active{cursor:grabbing}
.caption{font-size:12px;color:var(--muted);margin:9px 1px 1px}.summary{margin-top:16px;padding:17px 18px}.summary-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px}.summary h2,.credits h2{font:normal 22px Georgia,"Times New Roman",serif;margin:0 0 7px}.description{color:#53635d;margin:0 0 8px}.metric-grid{display:grid;grid-template-columns:repeat(3,minmax(120px,1fr));gap:9px}.metric{padding:10px 12px;border:1px solid #e0e5df;border-radius:9px;background:#fafbf8}.metric span{display:block;color:var(--muted);font-size:10px;font-weight:750;letter-spacing:1px;text-transform:uppercase}.metric strong{display:block;font-size:19px;font-variant-numeric:tabular-nums;margin-top:2px}.point-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:7px;margin-top:14px}.point-row{padding:8px 10px;border-left:3px solid var(--green);background:#f6f8f4;border-radius:3px 7px 7px 3px;font-size:12px}.point-row.fixed{border-left-color:var(--blue)}.point-row strong{display:block;font-size:13px}.muted{color:var(--muted)}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;color:var(--muted)}.swatch{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;background:var(--green)}.swatch.fixed{background:var(--blue)}.swatch.grip{background:var(--orange)}
.credits{margin-top:16px;padding:17px 18px}.credits h2{margin-bottom:4px}.credits p{color:var(--muted);font-size:13px;margin:5px 0}.credit-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px;margin-top:10px}.credit{padding:10px;border:1px solid #e1e6df;border-radius:8px;background:#fafbf8;font-size:12px}.credit a{color:#176a57;text-decoration-thickness:1px;text-underline-offset:2px}.empty{color:var(--muted);font-size:13px}
.cards.single{grid-template-columns:minmax(0,620px);justify-content:center}
@media(max-width:760px){main{width:min(620px,94vw);margin-top:18px}.controls{grid-template-columns:1fr 1fr}.cards{grid-template-columns:1fr}.metric-grid{grid-template-columns:1fr 1fr}.summary-head{display:block}}
@media(max-width:760px){.cards.single{grid-template-columns:minmax(0,1fr)}}
@media(max-width:420px){.controls{grid-template-columns:1fr}.metric-grid{grid-template-columns:1fr 1fr}.photo-card{padding:10px}}
</style>
</head>
<body>
<main>
<header class="top"><div class="brand">Field notes · Photo motion</div><div class="offline">Offline experiment viewer · no generated frames</div></header>
<h1>Photo Motion Lab</h1>
<p class="intro">Move the grip on the source photo to inspect predicted motion. When available, the right image is the real after photo with manual observations from the recorded gesture.</p>
<div class="controls">
  <label class="control">Photo case<select id="case-select"></select></label>
  <label class="control">Flow method<select id="method-select"></select></label>
  <label class="toggle"><input id="field-toggle" type="checkbox"> Show point-flow field</label>
  <button id="reset" type="button">Reset trial</button>
</div>
<p class="trial" id="trial-status" aria-live="polite"></p>
<section class="cards" id="photo-cards" aria-label="Source prediction and observed photo">
  <article class="photo-card">
    <div class="photo-title"><h2>Source photo</h2><span class="kind">Predicted motion</span></div>
    <div class="frame" id="source-frame"><img id="source-image" alt="Source photo"><canvas id="source-canvas" width="512" height="512" aria-label="Predicted point endpoints and optional flow field"></canvas><button id="grip" class="grip" type="button" aria-label="Drag grip to change the trial"></button></div>
    <p class="caption" id="source-caption">Drag the orange grip to update the predicted arrows. Numbered markers match the measurements below.</p>
  </article>
  <article class="photo-card" id="after-card">
    <div class="photo-title"><h2>Real after photo</h2><span class="kind">Observed image</span></div>
    <div class="frame"><img id="after-image" alt="Real after photo"><canvas id="after-canvas" width="512" height="512" aria-label="Manual reference points from the observed after photo"></canvas></div>
    <p class="caption" id="after-caption">Numbered markers are manual observations on the real after photo.</p>
  </article>
</section>
<section class="summary" aria-live="polite">
  <div class="summary-head"><h2 id="case-title"></h2><div class="legend"><span><i class="swatch"></i>Predicted mobile</span><span><i class="swatch fixed"></i>Predicted fixed</span><span><i class="swatch grip"></i>Draggable grip</span></div></div>
  <p class="description" id="method-description"></p>
  <p class="muted" id="metric-definition">Recorded gesture only · mobile error averages observed endpoint error on mobile points, excluding the grip · fixed drift averages predicted motion at anchored background points.</p>
  <div id="metrics"></div>
</section>
<section class="credits"><h2>Image credits</h2><p>All images are local. Images were cropped and scaled for this study.</p><div class="credit-list" id="credits"></div></section>
</main>
<script id="gallery-data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("gallery-data").textContent);
const caseSelect = document.getElementById("case-select");
const methodSelect = document.getElementById("method-select");
const photoCards = document.getElementById("photo-cards");
const afterCard = document.getElementById("after-card");
const sourceFrame = document.getElementById("source-frame");
const sourceImage = document.getElementById("source-image");
const afterImage = document.getElementById("after-image");
const sourceCanvas = document.getElementById("source-canvas");
const afterCanvas = document.getElementById("after-canvas");
const grip = document.getElementById("grip");
const fieldToggle = document.getElementById("field-toggle");
const trialStatus = document.getElementById("trial-status");
const metrics = document.getElementById("metrics");
const afterCaption = document.getElementById("after-caption");
const pointLegend = document.querySelector(".legend");
const COLORS = {mobile: "#176a57", fixed: "#3774a5"};
let activeCase = DATA.cases[0];
let activeMethod = Object.keys(activeCase.methods)[0];
let drag = activeCase.drag.slice();
fieldToggle.checked = activeCase.after === null;
let customTrial = false;
let pointerId = null;
let renderedCaseId = null;

function cell(point) {
  const x = Math.max(0, Math.min(31, Math.floor(point[0] / 16)));
  const y = Math.max(0, Math.min(31, Math.floor(point[1] / 16)));
  return [x, y];
}
function flowAt(point, movement) {
  const [ix, iy] = cell(point);
  const [dx, dy] = movement;
  const basis = [dx, dy, dx * dx / 64, dx * dy / 64, dy * dy / 64];
  const coeff = activeCase.methods[activeMethod].coeff;
  return [0, 1].map(channel => basis.reduce((sum, value, k) => sum + value * coeff[k][channel][iy][ix], 0));
}
function predicted(point) {
  const flow = flowAt(point.xy, drag);
  return [point.xy[0] + flow[0], point.xy[1] + flow[1]];
}
function clearCanvas(canvas) {
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, 512, 512);
  return context;
}
function strokeArrow(context, start, end, color, width) {
  const dx = end[0] - start[0], dy = end[1] - start[1];
  const length = Math.hypot(dx, dy);
  context.save();
  context.strokeStyle = color;
  context.fillStyle = color;
  context.lineWidth = width;
  context.lineCap = "round";
  context.shadowColor = "#10291f";
  context.shadowBlur = width > 1 ? 3 : 2;
  context.beginPath();
  context.moveTo(start[0], start[1]);
  context.lineTo(end[0], end[1]);
  context.stroke();
  if (length > 2) {
    const angle = Math.atan2(dy, dx), head = Math.min(8, Math.max(4, length * 0.22));
    context.beginPath();
    context.moveTo(end[0], end[1]);
    context.lineTo(end[0] - head * Math.cos(angle - Math.PI / 6), end[1] - head * Math.sin(angle - Math.PI / 6));
    context.lineTo(end[0] - head * Math.cos(angle + Math.PI / 6), end[1] - head * Math.sin(angle + Math.PI / 6));
    context.closePath();
    context.fill();
  }
  context.restore();
}
function drawField(context) {
  if (!fieldToggle.checked) return;
  for (let y = 8; y < 512; y += 16) {
    for (let x = 8; x < 512; x += 16) {
      const movement = flowAt([x, y], drag);
      if (Math.hypot(...movement) < 0.8) continue;
      strokeArrow(context, [x, y], [x + movement[0], y + movement[1]], "#ffffff", 1.05);
    }
  }
}
function badgePosition(anchor, occupied) {
  const candidates = [[0, 0]];
  for (const radius of [18, 28, 38, 48, 58]) {
    for (let step = 0; step < 12; step++) {
      const angle = (step / 12) * Math.PI * 2;
      candidates.push([Math.cos(angle) * radius, Math.sin(angle) * radius]);
    }
  }
  for (const [dx, dy] of candidates) {
    const x = Math.max(12, Math.min(500, anchor[0] + dx));
    const y = Math.max(12, Math.min(500, anchor[1] + dy));
    if (occupied.every(other => Math.hypot(other[0] - x, other[1] - y) >= 21)) {
      occupied.push([x, y]);
      return [x, y];
    }
  }
  const fallback = [Math.max(12, Math.min(500, anchor[0])), Math.max(12, Math.min(500, anchor[1]))];
  occupied.push(fallback);
  return fallback;
}
function drawPointBadge(context, anchor, index, color, occupied) {
  const [x, y] = badgePosition(anchor, occupied);
  if (Math.hypot(x - anchor[0], y - anchor[1]) > 12) {
    context.save();
    context.strokeStyle = color;
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(anchor[0], anchor[1]);
    context.lineTo(x, y);
    context.stroke();
    context.restore();
  }
  context.save();
  context.fillStyle = "#ffffff";
  context.strokeStyle = color;
  context.lineWidth = 2;
  context.beginPath();
  context.arc(x, y, 10, 0, Math.PI * 2);
  context.fill();
  context.stroke();
  context.fillStyle = color;
  context.font = "700 10px system-ui, sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(String(index + 1), x, y + 0.5);
  context.restore();
}
function drawPredictions() {
  const context = clearCanvas(sourceCanvas);
  drawField(context);
  const gripTarget = [activeCase.grip[0] + drag[0], activeCase.grip[1] + drag[1]];
  strokeArrow(context, activeCase.grip, gripTarget, "#df7047", 1.7);
  context.save();
  context.fillStyle = "#fff";
  context.strokeStyle = "#df7047";
  context.lineWidth = 2;
  context.beginPath();
  context.arc(activeCase.grip[0], activeCase.grip[1], 5, 0, Math.PI * 2);
  context.fill();
  context.stroke();
  context.restore();
  const occupied = [];
  activeCase.points.forEach((point, index) => {
    const end = predicted(point), color = COLORS[point.role];
    strokeArrow(context, point.xy, end, color, 2.2);
    context.save();
    context.fillStyle = "#fff";
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.beginPath();
    context.arc(point.xy[0], point.xy[1], 4.5, 0, Math.PI * 2);
    context.fill();
    context.stroke();
    context.restore();
    context.save();
    context.fillStyle = color;
    context.beginPath();
    context.arc(end[0], end[1], 3, 0, Math.PI * 2);
    context.fill();
    context.restore();
    drawPointBadge(context, end, index, color, occupied);
  });
}
function drawReferences(show) {
  const context = clearCanvas(afterCanvas);
  if (!show) return;
  const occupied = [];
  activeCase.points.forEach((point, index) => {
    const color = COLORS[point.role], [x, y] = point.end;
    context.save();
    context.fillStyle = "#fff";
    context.strokeStyle = color;
    context.lineWidth = 3;
    context.beginPath();
    context.arc(x, y, 6, 0, Math.PI * 2);
    context.fill();
    context.stroke();
    context.restore();
    drawPointBadge(context, [x, y], index, color, occupied);
  });
}
function metricCard(label, value) {
  const item = document.createElement("div");
  item.className = "metric";
  const heading = document.createElement("span");
  heading.textContent = label;
  const reading = document.createElement("strong");
  reading.textContent = `${Number(value).toFixed(2)} px`;
  item.append(heading, reading);
  return item;
}
function renderMetrics() {
  document.getElementById("metric-definition").hidden = customTrial;
  metrics.replaceChildren();
  if (!activeCase.after || !activeCase.points.length) {
    document.getElementById("metric-definition").hidden = true;
    const note = document.createElement("p");
    note.className = "empty";
    note.textContent = "Only the source photo is available, so no scores are shown.";
    metrics.append(note);
  } else if (!customTrial) {
    const method = activeCase.methods[activeMethod];
    const cards = document.createElement("div");
    cards.className = "metric-grid";
    cards.append(
      metricCard("Mobile endpoint error", method.mobile),
      metricCard("Stationary drift", method.fixed),
      metricCard("Grip error", method.grip_error)
    );
    metrics.append(cards);
    const list = document.createElement("div");
    list.className = "point-list";
    activeCase.points.forEach(point => {
      const end = predicted(point);
      const residual = Math.hypot(end[0] - point.end[0], end[1] - point.end[1]);
      const row = document.createElement("div");
      row.className = `point-row ${point.role}`;
      const name = document.createElement("strong");
      name.textContent = `${list.children.length + 1} · ${point.name} · ${point.role}`;
      const reading = document.createElement("span");
      reading.textContent = `Residual ${residual.toFixed(2)} px`;
      row.append(name, reading);
      list.append(row);
    });
    metrics.append(list);
  } else {
    const note = document.createElement("p");
    note.className = "empty";
    note.textContent = "Reset the trial to restore the recorded measurements and reference markers.";
    metrics.append(note);
  }
}
function updateGrip() {
  const x = Math.max(0, Math.min(512, activeCase.grip[0] + drag[0]));
  const y = Math.max(0, Math.min(512, activeCase.grip[1] + drag[1]));
  grip.style.left = `${x / 512 * 100}%`;
  grip.style.top = `${y / 512 * 100}%`;
  grip.setAttribute("aria-valuetext", `drag ${drag[0].toFixed(1)}, ${drag[1].toFixed(1)} pixels`);
}
function render() {
  if (renderedCaseId !== activeCase.id) {
    sourceImage.src = activeCase.source;
    if (activeCase.after) afterImage.src = activeCase.after;
    renderedCaseId = activeCase.id;
  }
  const hasReference = Boolean(activeCase.after && activeCase.points.length);
  photoCards.classList.toggle("single", !activeCase.after);
  afterCard.hidden = !activeCase.after;
  pointLegend.hidden = !activeCase.points.length;
  document.getElementById("source-caption").textContent = !hasReference || customTrial
    ? "Drag the orange grip to update the predicted arrows."
    : "Drag the orange grip to update the predicted arrows. Numbered markers match the measurements below.";
  document.getElementById("case-title").textContent = activeCase.title;
  document.getElementById("method-description").textContent = DATA.descriptions[activeMethod] || "Predicted point motion from the selected flow method.";
  const status = document.createElement("strong");
  status.textContent = customTrial ? "Custom drag" : "Recorded gesture";
  const suffix = customTrial ? " · arrows are predictions" : "";
  trialStatus.replaceChildren(
    status,
    document.createTextNode(` · Δx ${drag[0].toFixed(1)} px · Δy ${drag[1].toFixed(1)} px${suffix}`)
  );
  updateGrip();
  drawPredictions();
  drawReferences(hasReference && !customTrial);
  afterCaption.textContent = customTrial
    ? "Manual reference markers are hidden during a custom drag. This remains the real after photo for the recorded gesture."
    : "Numbered markers are manual observations on the real after photo.";
  renderMetrics();
}
function fillMethods(preferred) {
  methodSelect.replaceChildren();
  Object.keys(activeCase.methods).forEach(method => {
    const option = document.createElement("option");
    option.value = method;
    option.textContent = method;
    methodSelect.append(option);
  });
  activeMethod = Object.prototype.hasOwnProperty.call(activeCase.methods, preferred)
    ? preferred
    : Object.keys(activeCase.methods)[0];
  methodSelect.value = activeMethod;
}
DATA.cases.forEach(item => {
  const option = document.createElement("option");
  option.value = item.id;
  option.textContent = item.title;
  caseSelect.append(option);
});
caseSelect.value = activeCase.id;
fillMethods(activeMethod);
DATA.credits.forEach(item => {
  const card = document.createElement("div");
  card.className = "credit";
  const title = document.createElement("strong");
  title.textContent = item.name;
  const details = document.createElement("div");
  details.textContent = `Photo by ${item.author} · `;
  const license = document.createElement("a");
  license.href = item.license_url;
  license.rel = "noreferrer";
  license.textContent = item.license;
  details.append(license, document.createTextNode(" · "));
  const source = document.createElement("a");
  source.href = item.url;
  source.rel = "noreferrer";
  source.textContent = "Source";
  details.append(source);
  card.append(title, details);
  document.getElementById("credits").append(card);
});
caseSelect.addEventListener("change", () => {
  activeCase = DATA.cases.find(item => item.id === caseSelect.value);
  fillMethods(activeMethod);
  drag = activeCase.drag.slice();
  fieldToggle.checked = activeCase.after === null;
  customTrial = false;
  render();
});
methodSelect.addEventListener("change", () => {
  activeMethod = methodSelect.value;
  render();
});
fieldToggle.addEventListener("change", render);
document.getElementById("reset").addEventListener("click", () => {
  drag = activeCase.drag.slice();
  customTrial = false;
  render();
});
grip.addEventListener("pointerdown", event => {
  pointerId = event.pointerId;
  grip.setPointerCapture(pointerId);
  event.preventDefault();
});
grip.addEventListener("pointermove", event => {
  if (pointerId !== event.pointerId || !grip.hasPointerCapture(pointerId)) return;
  const bounds = sourceFrame.getBoundingClientRect();
  const x = Math.max(0, Math.min(512, (event.clientX - bounds.left) * 512 / bounds.width));
  const y = Math.max(0, Math.min(512, (event.clientY - bounds.top) * 512 / bounds.height));
  drag = [x - activeCase.grip[0], y - activeCase.grip[1]];
  customTrial = true;
  render();
});
grip.addEventListener("pointerup", event => {
  if (pointerId === event.pointerId) pointerId = null;
});
grip.addEventListener("pointercancel", () => { pointerId = null; });
grip.addEventListener("keydown", event => {
  const step = event.shiftKey ? 10 : 1;
  const changes = {ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step]};
  if (!changes[event.key]) return;
  event.preventDefault();
  drag = [drag[0] + changes[event.key][0], drag[1] + changes[event.key][1]];
  customTrial = true;
  render();
});
render();
</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="gallery directory containing results.json and local frames/"
    )
    args = parser.parse_args()
    try:
        write(args.root)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
