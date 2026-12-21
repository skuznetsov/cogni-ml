#!/usr/bin/env python3
"""Build a self-contained comparison of recorded drag fields and kinematic graphs."""

import argparse
import base64
import json
import math
import struct
from pathlib import Path

CATEGORIES = (
    "seesaw",
    "slider",
    "two_link_arm",
    "transfer_ninja",
    "transfer_carton",
    "transfer_shutter",
)
KINDS = ("Free translation", "Hinge", "Rail", "Two-link arm")


def number(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite number")
    return value


def sequence(value, size, convert):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"Expected a list of length {size}")
    return [convert(v) for v in value]


def vector(value):
    return sequence(value, 2, number)


def grid(value, convert):
    return sequence(value, 32, lambda row: sequence(row, 32, convert))


def integer(value, allowed):
    if type(value) is not int or value not in allowed:
        raise ValueError(f"Expected an integer in {allowed}")
    return value


def probability(value):
    value = number(value)
    if not 0 <= value <= 1:
        raise ValueError("Probability outside [0, 1]")
    return value


def prepare(example):
    for key in ("id", "category", "description"):
        if not isinstance(example[key], str):
            raise ValueError(f"Expected string {key}")
    if example["category"] not in CATEGORIES:
        raise ValueError("Unknown category")
    raw = Path(example["image"]).read_bytes()
    if (
        len(raw) < 33
        or raw[:8] != b"\x89PNG\r\n\x1a\n"
        or raw[12:16] != b"IHDR"
        or struct.unpack(">II", raw[16:24]) != (512, 512)
        or raw[24:26] not in (bytes((8, 2)), bytes((8, 6)))
    ):
        raise ValueError("Expected an 8-bit RGB or RGBA 512 by 512 PNG")
    item = {key: example[key] for key in ("id", "category", "description")}
    item["image"] = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    for key in ("point", "drag"):
        item[key] = vector(example[key])
    for key in ("flow", "baseline", "predicted"):
        item[key] = grid(example[key], vector)
    for key in ("object_mask", "anchor_mask"):
        item[key] = grid(example[key], lambda v: integer(v, (0, 1)))
    for key in ("kind", "predicted_kind"):
        item[key] = integer(example[key], range(4))
    for key in ("joints", "predicted_joints"):
        item[key] = sequence(example[key], 3, vector)
    item["probs"] = sequence(example["probs"], 4, probability)
    if not math.isclose(sum(item["probs"]), 1, abs_tol=0.01):
        raise ValueError("Type probabilities must sum to one")
    metrics = {}
    for key in ("baseline", "predicted"):
        mobile, background = [], []
        for y in range(32):
            for x in range(32):
                p = item[key][y][x]
                if item["object_mask"][y][x] and not item["anchor_mask"][y][x]:
                    t = item["flow"][y][x]
                    mobile.append(math.hypot(p[0] - t[0], p[1] - t[1]))
                elif not item["object_mask"][y][x]:
                    background.append(math.hypot(*p))
        metrics[key] = {
            "epe": sum(mobile) / len(mobile) if mobile else None,
            "background": sum(background) / len(background) if background else None,
            "mobile_cells": len(mobile),
            "background_cells": len(background),
        }
    if "control" in example:
        fields = ("predicted", "predicted_kind", "probs", "predicted_joints")
        other = {k: v for k, v in example.items() if k != "control"}
        other.update({k: example["control"][k] for k in fields})
        control = prepare(other)
        item["control"] = {k: control[k] for k in (*fields, "metrics")}
    item["metrics"] = metrics
    return item


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Drag lab · Kinematic comparison</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151c;color:#e6edf5;font:15px/1.5 system-ui,sans-serif}
main{max-width:1520px;margin:auto;padding:24px}header{border-bottom:1px solid #344255;padding-bottom:16px}
.kicker{color:#80ded1;font-size:11px;letter-spacing:.17em;text-transform:uppercase;font-weight:700}
h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.045em;line-height:1.1;margin:8px 0}
p{color:#afbdcc;margin:6px 0}.controls,.legend,.metrics{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.controls{margin:18px 0}.field{display:grid;gap:4px;min-width:135px;flex:1}
label,.small{font-size:12px;color:#afbdcc}select,button{font:inherit;color:inherit;background:#202b38;border:1px solid #445368;border-radius:8px;padding:8px 12px}
button{cursor:pointer}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #80ded1;outline-offset:2px}
.panels,.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.panel,.metric,.detail{background:#19222d;border:1px solid #344255;border-radius:12px;overflow:hidden}
.panel h2{font-size:16px;margin:0;padding:10px 12px}.panel canvas{display:block;width:100%;height:auto;aspect-ratio:1;background:#111}
.metric,.detail{padding:12px 14px}.metric strong{display:block;font-size:22px;font-variant-numeric:tabular-nums}
.metrics{margin:12px 0}.legend{margin:12px 0;color:#b6c4d3;font-size:13px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px}
.toggles{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:12px 0}.toggles label{font-size:14px}
.detail{margin-top:12px}.detail h2{font-size:18px;margin:0}.prob{display:grid;grid-template-columns:130px 1fr 55px;gap:8px;align-items:center;max-width:540px;font-size:13px;margin:4px 0}
.track{height:8px;border-radius:5px;background:#344255;overflow:hidden}.fill{height:100%;background:#80ded1}
.notice{color:#ffd18a;border-left:3px solid #e6ad58;padding:6px 12px;margin:12px 0}
[hidden]{display:none!important}@media(max-width:760px){main{padding:14px}.panels,.metrics{grid-template-columns:1fr}}
</style></head><body><main>
<header><div class="kicker">Scene lab / recorded gestures</div><h1>Drag fields and kinematics</h1>
<p>Compare the previous graph with the typed graph and solver on the same source image.</p></header>
<div class="controls"><div class="field"><label for="category">Category</label><select id="category"></select></div>
<div class="field"><label for="case">Case</label><select id="case"></select></div>
<button id="prev" aria-label="Previous case">←</button><button id="next" aria-label="Next case">→</button></div>
<p id="description"></p><p class="notice" id="notice" hidden>The transfer reference is a hypothetical rigid translation of a visible proxy. No physical movement was observed.</p>
<div class="toggles"><label for="mode">Solver input</label>
<select id="mode"><option value="graph">GNN</option><option value="self">No graph messages</option></select><label><input type="checkbox" id="flow" checked> Flow arrows</label>
<label><input type="checkbox" id="joints" checked> Kinematic overlays</label>
<label><input type="checkbox" id="mask"> Object and anchor masks</label></div>
<div class="panels">
<section class="panel"><h2 id="truthTitle">Reference</h2><canvas id="truth" width="512" height="512" aria-label="Reference field"></canvas></section>
<section class="panel"><h2>Previous graph A</h2><canvas id="base" width="512" height="512" aria-label="Previous graph field"></canvas></section>
<section class="panel"><h2 id="predTitle">Typed graph + solver</h2><canvas id="graph" width="512" height="512" aria-label="Typed graph field"></canvas></section>
</div>
<div class="legend"><span><i class="sw" style="background:#55e7e0"></i>Reference</span>
<span><i class="sw" style="background:#ffc45b"></i>Prediction</span>
<span><i class="sw" style="background:#f56cbe"></i>Drag request</span>
<span><i class="sw" style="background:#72adff"></i>Object mask</span>
<span><i class="sw" style="background:#ec8dff"></i>Anchor mask</span></div>
<div class="metrics" style="display:grid">
<section class="metric"><span class="small">Previous graph · mobile EPE</span><strong id="baseEpe"></strong><span class="small">Background motion</span><strong id="baseBg"></strong></section>
<section class="metric"><span class="small">Solver · mobile EPE</span><strong id="graphEpe"></strong><span class="small">Background motion</span><strong id="graphBg"></strong></section>
<section class="metric"><span class="small">Type prediction</span><strong id="type"></strong><span class="small" id="refType"></span></section>
</div>
<p class="small">Mobile EPE is mean Euclidean error in source pixels over object cells excluding anchors. Background motion is mean predicted magnitude outside the object. Arrows show motion of at least 2 px at every second cell. Metrics include all cells in each region.</p>
<section class="detail"><h2>Kinematic interpretation</h2><p id="interpret"></p>
<div id="probs"></div><p class="small">Reference overlays use supplied joints. Prediction overlays use predicted joints and predicted type. Previous graph A has no joint prediction.</p></section>
</main><script>
const cases=__DATA__;
const kinds=['Free translation','Hinge','Rail','Two-link arm'];
const el=id=>document.getElementById(id);
let current=0,image=null;
function line(ctx,points,color,width){
 function path(){ctx.beginPath();ctx.moveTo(...points[0]);for(const p of points.slice(1))ctx.lineTo(...p)}
 ctx.lineCap='round';ctx.lineJoin='round';path();ctx.strokeStyle='#111b';ctx.lineWidth=width+3;ctx.stroke();
 path();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
}
function arrow(ctx,x,y,dx,dy,color){
 const len=Math.hypot(dx,dy);if(len<2)return;
 const a=Math.atan2(dy,dx),ex=x+dx,ey=y+dy,h=Math.min(7,len*.45);
 line(ctx,[[x,y],[ex,ey]],color,1.8);
 line(ctx,[[ex-h*Math.cos(a-.55),ey-h*Math.sin(a-.55)],[ex,ey],[ex-h*Math.cos(a+.55),ey-h*Math.sin(a+.55)]],color,1.8);
}
function marker(ctx,p,color,label){
 ctx.beginPath();ctx.arc(...p,6,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#111';ctx.lineWidth=2;ctx.stroke();
 ctx.font='bold 13px system-ui';ctx.lineWidth=3;ctx.strokeStyle='#111';
 const x=Math.max(3,Math.min(509-ctx.measureText(label).width,p[0]+9)),y=Math.max(15,Math.min(509,p[1]-8));
 ctx.strokeText(label,x,y);ctx.fillStyle=color;ctx.fillText(label,x,y);
}
function overlay(ctx,kind,j,color){
 if(kind===1)marker(ctx,j[0],color,'Pivot');
 if(kind===2){line(ctx,[j[0],j[1]],color,3);marker(ctx,j[0],color,'A');marker(ctx,j[1],color,'B');marker(ctx,j[2],color,'Carriage')}
 if(kind===3){line(ctx,j,color,3);['Root','Elbow','Tip'].forEach((s,i)=>marker(ctx,j[i],color,s))}
}
function draw(){
 const c=activeCase();if(!image || !image.naturalWidth)return;
 for(const [id,key,color] of [['truth','flow','#55e7e0'],['base','baseline','#ffc45b'],['graph','predicted','#ffc45b']]){
  const ctx=el(id).getContext('2d');ctx.clearRect(0,0,512,512);ctx.drawImage(image,0,0,512,512);
  if(el('mask').checked)for(let y=0;y<32;y++)for(let x=0;x<32;x++){
   if(c.object_mask[y][x]){ctx.fillStyle=c.anchor_mask[y][x]?'#ec8dff66':'#72adff44';ctx.fillRect(x*16,y*16,16,16)}
  }
  if(el('flow').checked)for(let y=0;y<32;y+=2)for(let x=0;x<32;x+=2)arrow(ctx,8+x*16,8+y*16,...c[key][y][x],color);
  if(el('joints').checked&&id!=='base')overlay(ctx,id==='truth'?c.kind:c.predicted_kind,id==='truth'?c.joints:c.predicted_joints,color);
  arrow(ctx,...c.point,...c.drag,'#f56cbe');marker(ctx,c.point,'#f56cbe','Drag');
 }
}
function options(id,entries,value){
 const s=el(id);s.replaceChildren();
 for(const [v,t] of entries){const o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)}s.value=String(value);
}
const fmt=v=>v===null?'N/A':v.toFixed(2)+' px';
function activeCase(){
 const item=cases[current];
 return el('mode').value==='self'&&item.control ? {...item,...item.control} : item;
}
function show(i){
 current=i;
 el('mode').disabled=!cases[i].control;
 if(el('mode').disabled)el('mode').value='graph';
 el('predTitle').textContent=el('mode').value==='self'?'No graph messages + solver':'Typed graph + solver';
 const c=activeCase(),transfer=c.category.startsWith('transfer_');
 options('category',[...new Set(cases.map(c=>c.category))].map(v=>[v,v.replaceAll('_',' ')]),c.category);
 options('case',cases.map((v,j)=>[j,v]).filter(([j,v])=>v.category===c.category).map(([j,v])=>[j,v.id]),i);
 el('description').textContent=c.description;el('notice').hidden=!transfer;
 el('truthTitle').textContent=transfer?'Hypothetical rigid proxy':'Reference field';
 for(const [prefix,key] of [['base','baseline'],['graph','predicted']]){
  el(prefix+'Epe').textContent=fmt(c.metrics[key].epe);el(prefix+'Bg').textContent=fmt(c.metrics[key].background);
 }
 el('type').textContent=kinds[c.predicted_kind]+' · '+(100*c.probs[c.predicted_kind]).toFixed(0)+'%';
 el('refType').textContent='Reference type · '+kinds[c.kind];
 el('interpret').textContent=['Free translation has no joint overlay.','Hinge uses the first joint as its pivot.','Rail uses endpoints A and B and the carriage center.','Two-link arm connects root, elbow and tip.'][c.predicted_kind];
 if(c.kind===c.predicted_kind&&c.kind!==0){
  const [a,b]=[c.joints,c.predicted_joints];
  const delta=i=>Math.hypot(a[i][0]-b[i][0],a[i][1]-b[i][1]).toFixed(1)+' px';
  const axis=j=>Math.atan2(j[1][1]-j[0][1],j[1][0]-j[0][0]);
  const angle= Math.hypot(b[1][0]-b[0][0],b[1][1]-b[0][1]) ? Math.acos(Math.abs(Math.cos(axis(a)-axis(b))))*180/Math.PI : 90;
  el('interpret').textContent+=' '+['','Pivot error '+delta(0)+'.',
    'Axis error '+angle.toFixed(1)+'°. Carriage error '+delta(2)+'.',
    'Errors at root, elbow and tip are '+[0,1,2].map(delta).join(', ')+'.'][c.kind];
 }
 el('probs').replaceChildren();
 c.probs.forEach((p,k)=>{const row=document.createElement('div');row.className='prob';
  const label=document.createElement('span');label.textContent=kinds[k];
  const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';fill.style.width=100*p+'%';track.append(fill);
  const val=document.createElement('span');val.textContent=(100*p).toFixed(1)+'%';row.append(label,track,val);el('probs').append(row);
 });
 image=null;const next=new Image();next.onload=()=>{if(current===i&&image===next)draw()};image=next;next.src=c.image;
}
el('mode').onchange=()=>show(current);
el('category').onchange=()=>show(cases.findIndex(c=>c.category===el('category').value));
el('case').onchange=()=>show(Number(el('case').value));
el('prev').onclick=()=>show((current+cases.length-1)%cases.length);
el('next').onclick=()=>show((current+1)%cases.length);
for(const id of ['flow','joints','mask'])el(id).onchange=draw;
show(0);
</script></body></html>"""


def render(data):
    examples = data["examples"]
    if not isinstance(examples, list) or not examples:
        raise ValueError("Expected at least one example")
    items = [prepare(e) for e in examples]
    if len({e["id"] for e in items}) != len(items):
        raise ValueError("Duplicate example id")
    # Escape HTML delimiters before embedding JSON in a script element.
    payload = (
        json.dumps(items, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return PAGE.replace("__DATA__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_html", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input_json.read_text(encoding="utf-8"))
    args.output_html.write_text(render(data), encoding="utf-8")


if __name__ == "__main__":
    main()
