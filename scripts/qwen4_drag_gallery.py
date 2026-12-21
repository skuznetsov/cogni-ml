#!/usr/bin/env python3
"""Build a self-contained, offline drag-field inspection gallery."""

import argparse
import base64
import json
import math
import struct
from pathlib import Path


def number(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite number")
    return value


def pair(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Expected a two-element vector")
    return [number(v) for v in value]


def grid(value, vector=False):
    if not isinstance(value, list) or len(value) != 32:
        raise ValueError("Expected 32 rows")
    result = []
    for row in value:
        if not isinstance(row, list) or len(row) != 32:
            raise ValueError("Expected 32 columns")
        if vector:
            result.append([pair(v) for v in row])
        else:
            if any(v not in (0, 1) for v in row):
                raise ValueError("Masks must contain 0 or 1")
            result.append(row)
    return result


def prepare(example):
    category = example["category"]
    if category not in ("rigid", "hinge", "chain", "cloth", "transfer"):
        raise ValueError("Unknown category")
    image = Path(example["image"]).read_bytes()
    if (
        len(image) < 24
        or image[:8] != b"\x89PNG\r\n\x1a\n"
        or image[12:16] != b"IHDR"
        or struct.unpack(">II", image[16:24]) != (512, 512)
    ):
        raise ValueError("Expected a 512 by 512 PNG")
    item = {
        "id": str(example["id"]),
        "category": category,
        "template": str(example["template"]),
        "description": str(example.get("description", "")),
        "image": "data:image/png;base64," + base64.b64encode(image).decode("ascii"),
        "point": pair(example["point"]),
        "drag": pair(example["drag"]),
        "flow": grid(example["flow"], True),
        "predicted": grid(example["predicted"], True),
        "object_mask": grid(example["object_mask"]),
        "anchor_mask": grid(example["anchor_mask"]),
    }
    if "coefficients" in example:
        coefficients = example["coefficients"]
        if not isinstance(coefficients, list) or len(coefficients) != 5:
            raise ValueError("Expected five coefficient grids")
        item["coefficients"] = [grid(g, True) for g in coefficients]
    errors, leakage = [], []
    for y in range(32):
        for x in range(32):
            truth, pred = item["flow"][y][x], item["predicted"][y][x]
            if item["object_mask"][y][x]:
                if not item["anchor_mask"][y][x]:
                    errors.append(math.hypot(pred[0] - truth[0], pred[1] - truth[1]))
            else:
                leakage.append(math.hypot(*pred))
    item["metrics"] = {
        "foreground": len(errors),
        "background": len(leakage),
        "epe": sum(errors) / len(errors) if errors else None,
        "leak": sum(leakage) / len(leakage) if leakage else None,
        "leak_fraction": sum(v > 1 for v in leakage) / len(leakage)
        if leakage
        else None,
    }
    return item


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Scene Lab · Drag fields</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151c;color:#e8edf3;font:15px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:28px 22px 48px}header{border-bottom:1px solid #303a47;padding-bottom:18px}
.eyebrow{font-size:11px;letter-spacing:.18em;text-transform:uppercase;color:#78daca;font-weight:700}
h1{font-size:clamp(28px,5vw,44px);letter-spacing:-.045em;line-height:1.1;margin:8px 0}p{margin:5px 0;color:#aab8c7}
.controls,.metrics,.legend{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
.controls{margin:20px 0}.field{display:grid;gap:4px;flex:1;min-width:125px}label,.caption{font-size:12px;color:#aab8c7}
select,button{background:#202a36;color:#edf3fa;border:1px solid #405064;border-radius:8px;padding:9px 12px;font:inherit}
button{cursor:pointer}button[aria-pressed=true]{border-color:#78daca;color:#78daca;background:#183430}
.toggles{display:flex;gap:7px;flex-wrap:wrap;margin:15px 0}
.metrics{margin:16px 0}.metric{background:#19222d;border:1px solid #303d4d;border-radius:10px;padding:10px 14px;flex:1;min-width:145px}
.metric strong{display:block;font-size:23px;font-variant-numeric:tabular-nums;letter-spacing:-.03em}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel{background:#19222d;border:1px solid #303d4d;border-radius:12px;overflow:hidden;min-width:0}
.panel h2{font-size:16px;margin:0;padding:10px 14px}.panel canvas{display:block;width:100%;height:auto;aspect-ratio:1;background:#111}
.legend{font-size:13px;margin:14px 0;color:#b8c5d3}.key{display:flex;align-items:center;gap:6px}.sw{width:13px;height:13px;border-radius:3px;display:inline-block}
.note{font-size:12px;color:#97a8ba}.description{color:#d3dee9;margin:12px 0}
@media(max-width:620px){main{padding:18px 12px}.panels{grid-template-columns:1fr}.metric{min-width:110px}}
</style></head><body><main>
<header><div class="eyebrow">Scene Lab / held-out inspection</div><h1>Drag fields</h1>
<p>Source-aligned vector fields in pixel coordinates. Images remain unwarped.</p></header>
<div class="controls"><div class="field"><label for="category">Category</label><select id="category"></select></div>
<div class="field"><label for="template">Template</label><select id="template"></select></div>
<div class="field"><label for="gesture">Gesture / case</label><select id="gesture"></select></div>
<button id="prev" aria-label="Previous case">←</button><button id="next" aria-label="Next case">→</button></div>
<p id="description" class="description"></p>
<div class="toggles"><button id="support" aria-pressed="false">Support mask</button>
<button id="anchor" aria-pressed="false">Anchor mask</button><button id="error" aria-pressed="false">Error view</button></div>
<div class="panels"><section class="panel"><h2 id="leftTitle">Ground truth</h2><canvas id="truth" width="512" height="512" aria-label="Ground truth vector field"></canvas></section>
<section class="panel"><h2 id="rightTitle">Prediction</h2><canvas id="pred" width="512" height="512" aria-label="Predicted vector field"></canvas></section></div>
<div class="toggles"><span class="note" id="dragHint"></span><button id="reset" hidden>Reset to stored gesture</button></div>
<div class="legend"><span class="key"><i class="sw" style="background:#55e7e0"></i>Ground truth</span>
<span class="key"><i class="sw" style="background:#ffc45b"></i>Prediction</span>
<span class="key"><i class="sw" style="background:#f56cbe"></i>Drag request</span>
<span class="key"><i class="sw" style="background:#688cff"></i>Support</span>
<span class="key"><i class="sw" style="background:#f47c65"></i>Anchor / high error</span></div>
<div class="metrics" id="metrics"><div class="metric"><span class="caption">Mobile foreground mean vector error</span><strong id="epe"></strong></div>
<div class="metric"><span class="caption">Background mean motion</span><strong id="leak"></strong></div>
<div class="metric"><span class="caption">Background motion &gt; 1 px</span><strong id="fraction"></strong></div></div>
<p class="note">Arrows use source-pixel displacement at 1× scale, sampled every two grid cells. Metrics use all grid cells. Background motion measures predicted magnitude outside the object mask. Error colors show vector difference magnitude, saturating at 16 px.</p>
</main><script>
const cases=__DATA__;
const el=id=>document.getElementById(id);
let current=0, loaded=null, custom=null, dragging=null;
const flags={support:false,anchor:false,error:false};
function options(id,values,selected){
 const s=el(id);s.replaceChildren();
 values.forEach(([value,label])=>{const o=document.createElement('option');o.value=value;o.textContent=label;s.append(o)});
 s.value=String(selected);
}
const uniq=a=>[...new Set(a)];
function populate(){
 const c=cases[current];
 options('category',uniq(cases.map(v=>v.category)).map(v=>[v,v]),c.category);
 const group=cases.filter(v=>v.category===c.category);
 options('template',uniq(group.map(v=>v.template)).map(v=>[v,v]),c.template);
 options('gesture',cases.map((v,i)=>[v,i]).filter(([v])=>v.category===c.category&&v.template===c.template)
 .map(([v,i])=>[i,v.id+' · '+v.drag.map(n=>Math.round(n)).join(', ')+' px']),current);
}
function arrow(ctx,x,y,dx,dy,color,width){
 const len=Math.hypot(dx,dy);if(len<0.25)return;
 const ex=x+dx,ey=y+dy,a=Math.atan2(dy,dx),head=Math.min(7,len*.45);
 ctx.lineCap='round';ctx.lineJoin='round';
 function path(){ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(ex,ey);
 ctx.moveTo(ex-head*Math.cos(a-.55),ey-head*Math.sin(a-.55));ctx.lineTo(ex,ey);
 ctx.lineTo(ex-head*Math.cos(a+.55),ey-head*Math.sin(a+.55));}
 path();ctx.strokeStyle='rgba(0,0,0,.8)';ctx.lineWidth=width+2.5;ctx.stroke();
 path();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
}
function customField(c,drag){
 const [dx,dy]=drag, terms=[dx,dy,dx*dx/64,dx*dy/64,dy*dy/64];
 return Array.from({length:32},(_,y)=>Array.from({length:32},(_,x)=>{
  const v=[0,0];for(let k=0;k<5;k++){v[0]+=c.coefficients[k][y][x][0]*terms[k];v[1]+=c.coefficients[k][y][x][1]*terms[k]}return v;
 }));
}
function paint(canvas,c,img,pred){
 const ctx=canvas.getContext('2d');ctx.clearRect(0,0,512,512);
 if(img)ctx.drawImage(img,0,0,512,512);
 for(let y=0;y<32;y++)for(let x=0;x<32;x++){
  if(flags.support&&c.object_mask[y][x]){ctx.fillStyle='rgba(75,120,255,.28)';ctx.fillRect(x*16,y*16,16,16)}
  if(flags.anchor&&c.anchor_mask[y][x]){ctx.fillStyle='rgba(244,95,65,.48)';ctx.fillRect(x*16,y*16,16,16)}
  if(pred&&flags.error&&!custom){const a=c.flow[y][x],b=c.predicted[y][x],e=Math.min(1,Math.hypot(a[0]-b[0],a[1]-b[1])/16);
   ctx.fillStyle='rgba(255,'+Math.round(210*(1-e))+',65,'+(e*.75)+')';ctx.fillRect(x*16,y*16,16,16);}
 }
 if(!(pred&&flags.error&&!custom)&&!(custom&&!pred)){
 const field=pred?(custom?custom.field:c.predicted):c.flow;
 for(let y=0;y<32;y+=2)for(let x=0;x<32;x+=2){
  const v=field[y][x];
  arrow(ctx,7.5+16*x,7.5+16*y,v[0],v[1],pred?'#ffc45b':'#55e7e0',1.8);
 }}
 const [x,y]=c.point, drag=custom?custom.drag:c.drag;arrow(ctx,x,y,drag[0],drag[1],'#f56cbe',3);
 ctx.beginPath();ctx.arc(x,y,5,0,Math.PI*2);ctx.fillStyle='#f56cbe';ctx.fill();
 ctx.strokeStyle='#151820';ctx.lineWidth=2;ctx.stroke();
}
function draw(){
 const c=cases[current];
 paint(el('truth'),c,loaded,false);paint(el('pred'),c,loaded,true);
 el('leftTitle').textContent=custom?'Source':c.category==='transfer'?'Hypothetical rigid reference':'Ground truth';
 el('rightTitle').textContent=custom?'Custom prediction':flags.error?'Vector error':'Prediction';
 el('metrics').hidden=!!custom;
 el('metrics').style.display=custom?'none':'';
 el('reset').hidden=!custom;
 el('error').disabled=!!custom;
 el('dragHint').textContent=c.coefficients
  ?'Drag on the right image to preview motion from the fixed pink point (up to 80 px).'+(custom?' Custom gesture · '+custom.drag.map(n=>Math.round(n)).join(', ')+' px. No reference or metrics available.':'')
  :'Free drag is unavailable for this case.';
}
function show(i){
 current=i;loaded=null;custom=null;dragging=null;const c=cases[i];populate();
 el('description').textContent=(c.description||c.id)+(c.category==='transfer'?' · Reference assumes hypothetical rigid movement.':'');
 const m=c.metrics,fmt=v=>v===null?'N/A':v.toFixed(2)+' px';
 el('epe').textContent=fmt(m.epe);el('leak').textContent=fmt(m.leak);
 el('fraction').textContent=m.leak_fraction===null?'N/A':(100*m.leak_fraction).toFixed(1)+'%';
 draw();const img=new Image();img.onload=()=>{if(current===i){loaded=img;draw()}};img.src=c.image;
}
el('category').onchange=()=>show(cases.findIndex(c=>c.category===el('category').value));
el('template').onchange=()=>show(cases.findIndex(c=>c.category===cases[current].category&&c.template===el('template').value));
el('gesture').onchange=()=>show(Number(el('gesture').value));
el('prev').onclick=()=>show((current+cases.length-1)%cases.length);
el('next').onclick=()=>show((current+1)%cases.length);
Object.keys(flags).forEach(k=>{el(k).onclick=()=>{flags[k]=!flags[k];el(k).setAttribute('aria-pressed',String(flags[k]));draw()}});
function updateDrag(e){
 const c=cases[current],r=el('pred').getBoundingClientRect();
 let dx=(e.clientX-r.left)*512/r.width-c.point[0],dy=(e.clientY-r.top)*512/r.height-c.point[1];
 const length=Math.hypot(dx,dy);if(length>80){dx*=80/length;dy*=80/length}
 const drag=[dx,dy];custom={drag,field:customField(c,drag)};draw();
}
const canvas=el('pred');
canvas.style.touchAction='none';
canvas.onpointerdown=e=>{
 if(!cases[current].coefficients||e.button!==0||dragging!==null)return;
 dragging=e.pointerId;canvas.setPointerCapture(e.pointerId);updateDrag(e);
};
canvas.onpointermove=e=>{if(dragging===e.pointerId)updateDrag(e)};
canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>{
 if(dragging===e.pointerId)dragging=null;
};
el('reset').onclick=()=>{custom=null;dragging=null;draw()};
show(0);
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_html", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.input_json.read_text(encoding="utf-8"))
        if not isinstance(data["examples"], list) or not data["examples"]:
            raise ValueError("Expected a nonempty examples list")
        examples = [prepare(e) for e in data["examples"]]
        payload = json.dumps(examples, ensure_ascii=True, allow_nan=False).replace(
            "<", "\\u003c"
        )
        args.output_html.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Gallery generation failed: {exc}\n")


if __name__ == "__main__":
    main()
