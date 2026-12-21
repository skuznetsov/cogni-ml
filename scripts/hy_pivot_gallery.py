#!/usr/bin/env python3
"""Build an offline, self-contained motion comparison gallery."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

GROUPS = ("bar", "hidden", "ninja_mount", "carton_mount", "ninja", "carton", "real")
METHODS = ("attention", "ffn", "att_response", "ffn_response", "dcae", "rgb")
PATH_METHODS = (
    "path_attention",
    "path_ffn",
    "unit_ffn",
    "unit_dcae",
    "unit_rgb",
    "gap",
)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def build(root):
    cases = json.loads((root / "cases.json").read_text())
    verdicts = json.loads((root / "verdicts.json").read_text())
    if not isinstance(cases, list) or not cases or not isinstance(verdicts, dict):
        raise ValueError("Expected nonempty cases list and verdicts object")
    images, entries, ids, pairs = {}, [], set(), {}
    for case in cases:
        ident, group, pair = case["id"], case["group"], case["pair"]
        if (
            not isinstance(ident, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", ident)
            or ident in ids
        ):
            raise ValueError("Invalid or duplicate case id")
        ids.add(ident)
        if group not in GROUPS or not isinstance(pair, str):
            raise ValueError(f"{ident}: invalid group or pair")
        points, answer = case["points"], case["answer"]
        if not (
            isinstance(points, list)
            and len(points) == 2
            and all(
                isinstance(p, list)
                and len(p) == 2
                and all(number(v) and 0 <= v < 256 for v in p)
                for p in points
            )
        ):
            raise ValueError(f"{ident}: invalid points")
        if answer is not None and (type(answer) is not int or answer not in (0, 1)):
            raise ValueError(f"{ident}: invalid answer")
        frames = case["frames"]
        if not isinstance(frames, list) or len(frames) != 8:
            raise ValueError(f"{ident}: expected eight frames")
        refs = []
        for frame in frames:
            path = Path(frame)
            if not path.is_absolute():
                raise ValueError(f"{ident}: frame path must be absolute")
            data = path.read_bytes()
            if (
                len(data) < 24
                or data[:8] != b"\x89PNG\r\n\x1a\n"
                or data[12:16] != b"IHDR"
                or struct.unpack(">II", data[16:24]) != (256, 256)
            ):
                raise ValueError(f"{ident}: expected 256x256 PNG")
            digest = hashlib.sha256(data).hexdigest()
            if digest not in images:
                images[digest] = base64.b64encode(data).decode("ascii")
            refs.append(digest)
        scores = verdicts.get(ident, {})
        methods = METHODS + (
            PATH_METHODS if "feet" in case or group.endswith("_mount") else ()
        )
        for method in methods:
            values = scores.get(method)
            if (
                not isinstance(values, list)
                or len(values) != 2
                or not all(number(v) for v in values)
            ):
                raise ValueError(f"{ident}: invalid {method} scores")
        grab = case.get("grab")
        if grab is not None and not (
            isinstance(grab, list)
            and len(grab) == 2
            and all(number(v) and 0 <= v < 256 for v in grab)
        ):
            raise ValueError(f"{ident}: invalid grab")
        caption = case.get("caption", "")
        if not isinstance(caption, str):
            raise ValueError(f"{ident}: invalid caption")
        fields = {}
        with np.load(root / "maps" / (case["key"] + ".npz")) as maps:
            for metric in ("attention", "ffn", "att_response", "ffn_response"):
                field = maps[metric]
                if field.shape != (54, 64) or not np.isfinite(field).all():
                    raise ValueError(f"{ident}: invalid {metric} map")
                fields[metric] = field.mean(axis=0, dtype=float).tolist()
        entries.append(
            dict(
                id=ident,
                group=pair.split("-")[0] if group == "bar" else group,
                pair=pair,
                points=points,
                answer=answer,
                frames=refs,
                caption=caption,
                grab=grab,
                fields=fields,
                scores={m: scores[m] for m in methods},
            )
        )
        pairs.setdefault((group, pair), []).append(ident)
    for (group, pair), members in pairs.items():
        if group != "real" and len(members) != 2:
            raise ValueError(f"{group}/{pair}: expected two matched clips")
    payload = json.dumps(
        dict(cases=entries, images=images), separators=(",", ":"), allow_nan=False
    )
    # Prevent HTML script termination even when captions contain arbitrary text.
    payload = (
        payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    return HTML.replace("/*PAYLOAD*/", payload)


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,"><title>Support motion · comparison lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151e;color:#e7edf6;font:15px/1.45 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:12px 22px}h1,h2,h3,p{margin:0}h1{font-size:25px;letter-spacing:-1px}h2{font-size:19px}h3{font-size:16px}
.eyebrow{color:#75dbca;text-transform:uppercase;letter-spacing:2px;font-size:11px;font-weight:700}
.muted{color:#a8b6c9;font-size:13px}.head{margin-bottom:9px}.panel,.clip{background:#19212d;border:1px solid #303d4e;border-radius:13px}
.panel{padding:9px 14px;margin:8px 0}.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
button,select{font:inherit;color:inherit;background:#232e3d;border:1px solid #415166;border-radius:8px;padding:6px 10px;font-size:14px;cursor:pointer}
button.active{background:#174b46;border-color:#68d7c1;color:#b9fff0}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #74decb;outline-offset:2px}
nav{display:flex;gap:7px;flex-wrap:wrap}.grow{flex:1}input[type=range]{accent-color:#64d7c2;min-width:120px;flex:1}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.clip{padding:10px 14px;min-width:0;overflow-x:auto}.grid:has(article:only-child){grid-template-columns:1fr}.clip:only-child{display:grid;grid-template-columns:1fr 1.35fr;gap:12px}.clip:only-child>.row,.clip:only-child>p{grid-column:1/-1}
.visual{display:flex;justify-content:center;margin:6px 0;background:#0e141c;border-radius:9px;overflow:hidden}
canvas{display:block;width:min(100%,228px);height:auto;aspect-ratio:1}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:3px 6px;border-bottom:1px solid #303d4e}th{color:#a8b6c9;font-weight:600}tr:last-child td{border-bottom:0}
.good{color:#70e2b8}.bad{color:#ff9b93}.tie{color:#c1b1e8}.a{color:#67e5dc}.b{color:#ffbc68}.tag{font-size:12px;font-weight:700;border:1px solid currentColor;border-radius:20px;padding:2px 8px}
.summary{display:grid;grid-template-columns:1fr 1.4fr;gap:14px;align-items:start}.legend{display:flex;gap:12px;align-items:center;font-size:13px}.note{margin-top:8px}
@media(max-width:700px){main{padding:14px}.grid,.summary,.clip:only-child{grid-template-columns:1fr}.panel{overflow:auto}th,td{font-size:12px;padding:3px}}
</style></head><body><main>
<header class="head"><div class="eyebrow">Scene Lab · HyNomas · 54 blocks</div><h1>Can one still reveal the pivot?</h1>
<p class="muted">Only frame 1 enters the model. Play the motion to check the answer. The lower score wins.</p></header>
<section class="panel"><nav id="groups" aria-label="Clip group"></nav>
<div class="row" style="margin-top:8px"><label for="pair" id="picklabel">Matched pair</label><select id="pair" class="grow"></select>
<label for="map">Map</label><select id="map"><option value="">Off</option><option value="attention">Attention</option><option value="ffn">FFN cosine</option><option value="att_response">Attention response</option><option value="ffn_response">FFN response</option></select>
<div class="legend"><label><input type="checkbox" id="pins" checked> Show points</label><span class="a">● A</span><span class="b">● B</span><span class="muted">◆ Grab</span></div></div>
<p class="muted note" id="context"></p>
<div id="scale" class="muted note" hidden></div></section>
<section class="panel"><div class="row"><button id="play" type="button">▶ Play</button><label for="frame" id="framelabel">Frame</label>
<input id="frame" type="range" min="0" max="7" step="1" value="0"><strong id="framecount">1 / 8</strong></div></section>
<section class="grid" id="clips"></section>
<section class="panel"><div class="summary"><div><div class="eyebrow">Experiment</div><h2>Selected group</h2>
<p class="muted note">Both counts pairs with two correct choices. Shift counts pairs whose score moved in the expected direction, even if the choice stayed the same. Ties earn no credit.</p><p class="muted note">Path scores use supplied anchor and rail positions. Unit scores normalize interpolated features. Gap checks color along the known post.</p></div>
<div id="aggregate"></div></div></section>
</main><script>
const data=/*PAYLOAD*/;
const $=id=>document.getElementById(id);
const names={attention:'Attention',ffn:'FFN cosine',att_response:'Attention response',ffn_response:'FFN response',
 dcae:'DCAE cosine',rgb:'RGB cosine',path_attention:'Path · attention',path_ffn:'Path · FFN',unit_ffn:'Unit · FFN',
 unit_dcae:'Unit · DCAE',unit_rgb:'Unit · RGB',gap:'Gap · color'};
const groups=['near','remote','hidden','ninja_mount','carton_mount','ninja','carton','real'];
const labels={near:'Near gap',remote:'Remote gap',hidden:'Hidden joint',ninja_mount:'Ninja + rail',carton_mount:'Carton + rail',ninja:'Ninja',carton:'Carton',real:'Original clips'};
let group=groups.find(g=>data.cases.some(c=>c.group===g)), frame=0, timer=null, current=[];
const cache=new Map();
function el(tag,txt,cls){const n=document.createElement(tag);if(txt!==undefined)n.textContent=txt;if(cls)n.className=cls;return n}
function pred(s){return s[0]===s[1]?null:s[0]<s[1]?0:1}
function letter(v){return v===null?'Abstain':v===0?'A':'B'}
function fmt(n){return Number(n.toPrecision(5)).toString()}
function table(headers){const t=el('table'),head=el('thead'),r=el('tr');headers.forEach(h=>r.append(el('th',h)));head.append(r);t.append(head,el('tbody'));return t}
function row(t,values,classes=[]){const r=el('tr');values.forEach((v,i)=>r.append(el('td',v,classes[i])));t.tBodies[0].append(r)}
function aggregate(){
 const t=table(['Method','Correct','Both','Shift','Ties']);
 const cases=data.cases.filter(c=>c.group===group && c.answer!==null);
 for(const m of Object.keys(cases[0].scores)){
   let right=0,abstain=0,both=0,shift=0;
   const pairs=new Map();
   cases.forEach(c=>{
     const p=pred(c.scores[m]);if(p===null)abstain++;else if(p===c.answer)right++;
     if(!pairs.has(c.pair))pairs.set(c.pair,[]);
     pairs.get(c.pair)[c.answer]=c.scores[m][0]-c.scores[m][1];
   });
   for(const [a,b] of pairs.values()){if(a<0&&b>0)both++;if(a<b)shift++}
   const ratio=n=>group==='real'?'—':n+'/'+pairs.size;
   row(t,[names[m],right+'/'+cases.length,ratio(both),ratio(shift),String(abstain)]);
 }
 $('aggregate').replaceChildren(t);
}
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='▶ Play'}
function draw(canvas,c){
 const key=c.frames[frame], ctx=canvas.getContext('2d');
 let img=cache.get(key);
 const paint=()=>{
  if(canvas.dataset.frame!==key)return;
  ctx.clearRect(0,0,256,256);ctx.drawImage(img,0,0,256,256);
  if(frame===0 && $('map').value){
   const m=$('map').value;
   const click=c=>Math.floor(c.grab[1]/32)*8+Math.floor(c.grab[0]/32);
   const range=current.flatMap(v=>v.fields[m].filter((_,i)=>i!==click(v)));
   const lo=Math.min(...range),hi=Math.max(...range);
   c.fields[m].forEach((v,i)=>{
    if(i===click(c))return;
    const t=(v-lo)/Math.max(hi-lo,1e-15);
    ctx.fillStyle='rgba('+Math.round(34+221*t)+','+Math.round(121+69*t)+','+Math.round(232-194*t)+',0.59)';
    ctx.fillRect(i%8*32,Math.floor(i/8)*32,32,32);
   });
   $('scale').textContent='Input map · Blue (low) '+fmt(lo)+' to gold (high) '+fmt(hi)+' · Shared scale across views. Grab cell omitted.';
  }
  if(!$("pins").checked)return;
  if(c.grab){const [x,y]=c.grab;ctx.beginPath();ctx.moveTo(x,y-6);ctx.lineTo(x+6,y);ctx.lineTo(x,y+6);ctx.lineTo(x-6,y);ctx.closePath();ctx.fillStyle='#ffffff';ctx.fill();ctx.strokeStyle='#10151e';ctx.lineWidth=2;ctx.stroke()}
  c.points.forEach(([x,y],i)=>{
   const color=i?'#ffbc68':'#67e5dc';
   ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.lineWidth=2;ctx.strokeStyle='#10151e';ctx.stroke();
   const lx=Math.max(10,Math.min(246,x+12)),ly=Math.max(11,Math.min(245,y-11));
   ctx.fillStyle='#10151e';ctx.fillRect(lx-8,ly-9,16,18);ctx.fillStyle=color;ctx.font='bold 13px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(i?'B':'A',lx,ly);
  });
 };
 canvas.dataset.frame=key;
 if(!img){img=new Image();cache.set(key,img);img.src='data:image/png;base64,'+data.images[key]}
 if(img.complete&&img.naturalWidth)paint();else img.addEventListener('load',paint,{once:true});
}
function renderFrame(){
 $('scale').hidden=frame!==0||!$('map').value;
 $('frame').value=frame;$('framecount').textContent=frame===0?'Input · 1 / 8':'Evaluation only · '+(frame+1)+' / 8';
 document.querySelectorAll('canvas').forEach((canvas,i)=>draw(canvas,current[i]));
}
function renderClips(){
 const nodes=current.map(c=>{
  const card=el('article',undefined,'clip'),head=el('div',undefined,'row');
  head.append(el('h3',group==='real'?c.id:(c.answer===0?'View 1':'View 2'),'grow'),el('span',c.answer===null?'No label':(group==='real'?'Less motion · ':'Pivot · ')+letter(c.answer),'tag'));
  card.append(head);
  if(c.caption)card.append(el('p',c.caption,'muted'));
  const vis=el('div',undefined,'visual'),canvas=el('canvas');canvas.width=256;canvas.height=256;canvas.setAttribute('aria-label','Frame with candidate points');vis.append(canvas);card.append(vis);
  const t=table(['Method','A score','B score','Prediction']);
  Object.keys(c.scores).forEach(m=>{const p=pred(c.scores[m]);row(t,[names[m],fmt(c.scores[m][0]),fmt(c.scores[m][1]),letter(p)],['','','',p===null?'tie':c.answer===null?'':p===c.answer?'good':'bad'])});
  card.append(t);return card;
 });
 $('clips').replaceChildren(...nodes);renderFrame();
}
function selectPair(){
 stop();frame=0;
 const v=$('pair').value;
 current=data.cases.filter(c=>c.group===group&&(group==='real'?c.id===v:c.pair===v));
 renderClips();
}
function selectGroup(g){
 stop();group=g;
 [...$('groups').children].forEach(b=>{b.classList.toggle('active',b.dataset.group===g);b.setAttribute('aria-pressed',String(b.dataset.group===g))});
 const individual=g==='real', options=individual?data.cases.filter(c=>c.group===g).map(c=>[c.id,c.id]):[...new Set(data.cases.filter(c=>c.group===g).map(c=>c.pair))].map(p=>[p,p]);
 $('pair').replaceChildren(...options.map(([v,label])=>{const o=el('option',label);o.value=v;return o}));
 $('picklabel').textContent=individual?'Individual clip':'Matched pair';
 $('context').textContent=g==='real'?'The label marks less apparent movement on screen. The diamond is a midpoint. Neither indicates a physical joint.':g==='hidden'?'Both pins are visible. The two inputs are identical and the attachment is hidden.':g.endsWith('_mount')?'Photo cutouts with synthetic brackets and controlled rotations. These pivots are artificial.':['near','remote'].includes(g)?'The gap switches sides. The pin on the continuous post supports the bar.':'Identical photo inputs with two hypothetical pivots. No motion history is available.';
 aggregate();
 selectPair();
}
groups.filter(g=>data.cases.some(c=>c.group===g)).forEach(g=>{
 const b=el('button',labels[g]);b.type='button';b.dataset.group=g;b.onclick=()=>selectGroup(g);$('groups').append(b);
});
$('pair').onchange=selectPair;
$('frame').oninput=e=>{frame=Number(e.target.value);renderFrame()};
$('play').onclick=()=>{if(timer!==null){stop();return}$('play').textContent='Ⅱ Pause';timer=setInterval(()=>{frame=(frame+1)%8;renderFrame()},300)};
$('map').onchange=()=>{stop();frame=0;renderFrame()};
$('pins').onchange=renderFrame;selectGroup(group);
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    output = args.root / "gallery.html"
    output.write_text(build(args.root), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
