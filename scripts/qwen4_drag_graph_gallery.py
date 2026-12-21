#!/usr/bin/env python3
"""Build an offline gallery for recorded drag fields and spatial graph links."""

import argparse
import base64
import json
import math
import struct
from pathlib import Path


def number(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError("Expected a finite number")
    return v


def vector(v):
    if not isinstance(v, list) or len(v) != 2:
        raise ValueError("Expected a two-element vector")
    return [number(n) for n in v]


def grid(v, convert):
    if not isinstance(v, list) or len(v) != 32:
        raise ValueError("Expected 32 rows")
    if any(not isinstance(row, list) or len(row) != 32 for row in v):
        raise ValueError("Expected 32 columns")
    return [[convert(cell) for cell in row] for row in v]


def choice(v, allowed):
    if isinstance(v, bool) or v not in allowed:
        raise ValueError(f"Expected one of {allowed}")
    return v


def probability(v):
    v = number(v)
    if not 0 <= v <= 1:
        raise ValueError("Probability outside [0, 1]")
    return v


def edges(v, convert):
    if not isinstance(v, list) or len(v) != 2:
        raise ValueError("Expected right and down edge grids")
    return [grid(g, convert) for g in v]


def prepare(e):
    image = Path(e["image"]).read_bytes()
    if (
        len(image) < 24
        or image[:8] != b"\x89PNG\r\n\x1a\n"
        or image[12:16] != b"IHDR"
        or struct.unpack(">II", image[16:24]) != (512, 512)
    ):
        raise ValueError("Expected a 512 by 512 PNG")
    item = {k: str(e.get(k, "")) for k in ("id", "category", "description")}
    item.update(
        image="data:image/png;base64," + base64.b64encode(image).decode("ascii"),
        point=vector(e["point"]),
        drag=vector(e["drag"]),
    )
    for k in ("flow", "baseline", "predicted"):
        item[k] = grid(e[k], vector)
    for k in ("object_mask", "anchor_mask"):
        item[k] = grid(e[k], lambda v: choice(v, (0, 1)))
    item["edge_prob"] = edges(e["edge_prob"], probability)
    item["edge_label"] = edges(e["edge_label"], lambda v: choice(v, (-1, 0, 1)))
    metrics = {}
    for name, field in (("baseline", item["baseline"]), ("graph", item["predicted"])):
        mobile, background = [], []
        for y in range(32):
            for x in range(32):
                p, t = field[y][x], item["flow"][y][x]
                if item["object_mask"][y][x] and not item["anchor_mask"][y][x]:
                    mobile.append(math.hypot(p[0] - t[0], p[1] - t[1]))
                elif not item["object_mask"][y][x]:
                    background.append(math.hypot(*p))
        metrics[name] = {
            "mobile": sum(mobile) / len(mobile) if mobile else None,
            "background": sum(background) / len(background) if background else None,
            "mobile_cells": len(mobile),
            "background_cells": len(background),
        }
    scored = []
    for d in range(2):
        for y in range(32):
            for x in range(32):
                if (d == 0 and x == 31) or (d == 1 and y == 31):
                    continue
                label = item["edge_label"][d][y][x]
                if label != -1:
                    scored.append((item["edge_prob"][d][y][x], label))
    metrics["edges"] = {
        "count": len(scored),
        "accuracy": sum((p >= 0.5) == bool(t) for p, t in scored) / len(scored)
        if scored
        else None,
    }
    item["metrics"] = metrics
    if "variants" in e:
        source = {k: v for k, v in e.items() if k != "variants"}
        item["variants"] = {}
        for name, variant in e["variants"].items():
            keys = ("baseline", "predicted", "edge_prob")
            view = prepare({**source, **{k: variant[k] for k in keys}})
            item["variants"][name] = {k: view[k] for k in (*keys, "metrics")}
    return item


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Drag fields · Graph inspector</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151c;color:#e6edf5;font:15px/1.5 system-ui,sans-serif}
main{max-width:1500px;margin:auto;padding:24px}header{border-bottom:1px solid #354253;padding-bottom:16px}
.kicker{color:#80ded1;text-transform:uppercase;font-size:11px;letter-spacing:.17em;font-weight:700}
h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.045em;line-height:1.1;margin:8px 0}
p{margin:6px 0;color:#afbdcc}label,.small{font-size:12px;color:#afbdcc}
.controls,.legend,.metrics{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.controls{margin:18px 0}.field{display:grid;gap:4px;min-width:130px;flex:1}
select,button{font:inherit;color:inherit;background:#202b38;border:1px solid #445368;border-radius:8px;padding:9px 12px}
button{cursor:pointer}button:focus-visible,select:focus-visible{outline:2px solid #80ded1;outline-offset:2px}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.panel,.metric,.links{background:#19222d;border:1px solid #344255;border-radius:12px;overflow:hidden}
.panel h2{font-size:16px;margin:0;padding:10px 12px}.panel canvas,.links canvas{display:block;width:100%;height:auto;aspect-ratio:1;background:#111}
.metric{padding:10px 14px;flex:1;min-width:160px}.metric strong{display:block;font-size:22px;font-variant-numeric:tabular-nums}
.metrics{margin:12px 0}.legend{margin:12px 0;color:#b6c4d3;font-size:13px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px}
.links{display:grid;grid-template-columns:minmax(0,1fr) minmax(220px,.7fr);max-width:850px;margin-top:18px}
.linkinfo{padding:16px}.linkinfo h2{margin:0 0 8px;font-size:18px}
@media(max-width:760px){main{padding:14px}.panels{grid-template-columns:1fr}.links{grid-template-columns:1fr}}
</style></head><body><main>
<header><div class="kicker">Scene lab / recorded gestures</div><h1>Drag fields and connectivity</h1>
<p>Source-aligned comparisons. Pink marks the recorded drag request. Images remain unwarped.</p></header>
<div class="controls">
<div class="field"><label for="category">Category</label><select id="category"></select></div>
<div class="field"><label for="variant">Readout</label><select id="variant"></select></div>
<div class="field"><label for="case">Case</label><select id="case"></select></div>
<button id="prev" aria-label="Previous case">←</button><button id="next" aria-label="Next case">→</button>
</div>
<p id="description"></p>
<div class="panels">
<section class="panel"><h2 id="truthTitle">Ground truth</h2><canvas id="truth" width="512" height="512" aria-label="Reference forward vector field"></canvas></section>
<section class="panel"><h2>U-Net baseline</h2><canvas id="base" width="512" height="512" aria-label="U-Net forward vector field"></canvas></section>
<section class="panel"><h2>Graph prediction</h2><canvas id="graph" width="512" height="512" aria-label="Graph forward vector field"></canvas></section>
</div>
<div class="legend"><span><i class="sw" style="background:#55e7e0"></i>Reference</span><span><i class="sw" style="background:#ffc45b"></i>Prediction</span><span><i class="sw" style="background:#f56cbe"></i>Drag request</span></div>
<div class="metrics">
<div class="metric"><span class="small">U-Net · mobile error</span><strong id="baseMobile"></strong><span class="small">Background motion</span><strong id="baseBg"></strong></div>
<div class="metric"><span class="small">Graph · mobile error</span><strong id="graphMobile"></strong><span class="small">Background motion</span><strong id="graphBg"></strong></div>
</div>
<p class="small">Arrows show forward displacement in source pixels at 1× scale, sampled every two cells. Mobile error is mean Euclidean vector error on object cells excluding anchors. Background motion is mean predicted magnitude outside the object. Metrics use all applicable cells.</p>
<div class="links">
<canvas id="links" width="512" height="512" aria-label="Spatial connectivity overlay"></canvas>
<div class="linkinfo"><h2>Spatial connections</h2>
<div class="field"><label for="edgeMode">Edge overlay</label><select id="edgeMode">
<option value="learned">Learned probabilities</option><option value="reference">Reference labels</option><option value="difference">Threshold disagreements</option>
</select></div>
<p>Each segment joins neighboring 16 px cell centers, right or down. A same-part link means both cells belong to the same moving part. Only scored edges are shown.</p>
<p id="edgeLegend"></p><p id="edgeMetric" class="small"></p></div>
</div>
</main><script>
const cases=__DATA__;
const el=id=>document.getElementById(id);
let current=0, image=null;
function selected(){
 const c=cases[current];
 return {...c,...c.variants?.[el('variant').value]};
}
function arrow(ctx,x,y,dx,dy,color,w){
 const len=Math.hypot(dx,dy);if(len<.25)return;
 const a=Math.atan2(dy,dx),ex=x+dx,ey=y+dy,h=Math.min(7,len*.45);
 function path(){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(ex,ey);
 ctx.moveTo(ex-h*Math.cos(a-.55),ey-h*Math.sin(a-.55));ctx.lineTo(ex,ey);
 ctx.lineTo(ex-h*Math.cos(a+.55),ey-h*Math.sin(a+.55));}
 ctx.lineCap='round';path();ctx.strokeStyle='rgba(0,0,0,.8)';ctx.lineWidth=w+2.5;ctx.stroke();
 path();ctx.strokeStyle=color;ctx.lineWidth=w;ctx.stroke();
}
function source(id){
 const ctx=el(id).getContext('2d');ctx.clearRect(0,0,512,512);
 if(image)ctx.drawImage(image,0,0,512,512);return ctx;
}
function request(ctx,c){
 const [x,y]=c.point;arrow(ctx,x,y,...c.drag,'#f56cbe',3);
 ctx.beginPath();ctx.arc(x,y,5,0,Math.PI*2);ctx.fillStyle='#f56cbe';ctx.fill();
 ctx.strokeStyle='#151820';ctx.lineWidth=2;ctx.stroke();
}
function drawLinks(c){
 const ctx=source('links'),mode=el('edgeMode').value;
 for(let d=0;d<2;d++)for(let y=0;y<32;y++)for(let x=0;x<32;x++){
  if((d===0&&x===31)||(d===1&&y===31))continue;
  const t=c.edge_label[d][y][x],p=c.edge_prob[d][y][x];if(t===-1)continue;
  const xx=8+16*x,yy=8+16*y,ex=xx+(d===0?16:0),ey=yy+(d===1?16:0);
  if(mode==='difference'&&Number(p>=.5)===t)continue;
  let color=mode==='reference'?(t?'#55e7e0':'#ff765f'):
   mode==='difference'?'#ff765f':p>=.5?'#55e7e0':'#ff765f';
  ctx.beginPath();ctx.moveTo(xx,yy);ctx.lineTo(ex,ey);ctx.strokeStyle='rgba(0,0,0,.65)';ctx.lineWidth=5;ctx.stroke();
  ctx.strokeStyle=color;ctx.globalAlpha=mode==='learned'?Math.max(.28,Math.abs(p-.5)*2):1;
  ctx.lineWidth=2.5;ctx.stroke();ctx.globalAlpha=1;
 }
 request(ctx,c);
 el('edgeLegend').textContent=mode==='learned'?'Teal ≥ 0.5, coral < 0.5. Stronger opacity indicates greater confidence.':
 mode==='reference'?'Teal = same part, coral = boundary.':'Coral = predicted link disagrees with reference at threshold 0.5.';
}
function draw(){
 const c=selected();
 for(const [id,key,color] of [['truth','flow','#55e7e0'],['base','baseline','#ffc45b'],['graph','predicted','#ffc45b']]){
  const ctx=source(id);
  for(let y=0;y<32;y+=2)for(let x=0;x<32;x+=2)arrow(ctx,8+16*x,8+16*y,...c[key][y][x],color,1.8);
  request(ctx,c);
 }
 drawLinks(c);
}
function options(id,items,selected){
 const s=el(id);s.replaceChildren();
 for(const [v,label] of items){const o=document.createElement('option');o.value=v;o.textContent=label;s.append(o)}
 s.value=String(selected);
}
function show(i){
 current=i;image=null;
 const views=['A · PCA',...Object.keys(cases[i].variants||{})];
 const view=el('variant').value;
 options('variant',views.map(v=>[v,v]),views.includes(view)?view:views[0]);
 const c=selected(),category=c.category;
 const cats=[...new Set(cases.map(v=>v.category))];
 options('category',cats.map(v=>[v,v]),category);
 options('case',cases.map((v,j)=>[v,j]).filter(([v])=>v.category===category).map(([v,j])=>[j,v.id]),i);
 el('description').textContent=c.description||c.id;
 el('truthTitle').textContent=category.startsWith('transfer')?'Hypothetical translation reference':'Ground truth';
 if(el('variant').value.endsWith('connected part'))el('description').textContent+=' Rigid translation of the click component using the validation threshold. Check background leakage.';
 const fmt=v=>v===null?'N/A':v.toFixed(2)+' px';
 for(const [prefix,key] of [['base','baseline'],['graph','graph']]){
  el(prefix+'Mobile').textContent=fmt(c.metrics[key].mobile);
  el(prefix+'Bg').textContent=fmt(c.metrics[key].background);
 }
 const e=c.metrics.edges;
 el('edgeMetric').textContent=e.count+' scored links · accuracy '+(e.accuracy===null?'N/A':(e.accuracy*100).toFixed(1)+'%');
 draw();const img=new Image();img.onload=()=>{if(current===i){image=img;draw()}};img.src=c.image;
}
el('category').onchange=()=>show(cases.findIndex(v=>v.category===el('category').value));
el('case').onchange=()=>show(Number(el('case').value));
el('prev').onclick=()=>show((current+cases.length-1)%cases.length);
el('next').onclick=()=>show((current+1)%cases.length);
el('edgeMode').onchange=()=>drawLinks(selected());
el('variant').onchange=()=>show(current);
show(0);
</script></body></html>"""


def render(examples):
    if not examples:
        raise ValueError("Expected at least one example")
    data = (
        json.dumps(
            [prepare(e) for e in examples],
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return PAGE.replace("__DATA__", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_html", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input_json.read_text())
    args.output_html.write_text(render(data["examples"]), encoding="utf-8")


if __name__ == "__main__":
    main()
