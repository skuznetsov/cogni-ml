"""Build a portable interactive viewer of measured, label-free response fields."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from scene_response_audit import inspect
from scene_response_inputs import requests

MODELS = {
    "qwen": "Qwen Image 2.1",
    "ideo": "Ideogram 4.6 Dev",
    "hy": "HyNomas · one slot",
}


def panel(root, name, row):
    scores, m = inspect(root, name, row)
    remote = m["remote"]
    # Scale to a within-panel percentile. Count ties at their middle rank.
    magnitude = m["response_norm"]
    vals = np.sort(magnitude[remote])
    rank = sum(np.searchsorted(vals, magnitude, side=s) for s in ("left", "right")) / (
        2 * len(vals)
    )
    level = np.where(remote & (magnitude > 0), np.rint(100 * rank), 0).astype(int)
    valid = (
        remote
        & m["mobile"]
        & ~m["anchor"]
        & (m["expected"] > 1e-8)
        & np.isfinite(m["projected"])
    )
    sign = np.zeros_like(level)
    sign[valid] = np.where(m["projected"][valid] > 0, 1, -1)
    sign[valid & (m["projected"] == 0)] = 2
    return dict(
        model="HyNomas · second slot" if name == "temporal/hy" else MODELS[name],
        n=level.shape[0],
        rank=level.ravel().tolist(),
        sign=sign.ravel().tolist(),
        support=scores["mobile"]["n"],
        agreement=scores["mobile_signed_agreement"],
        far=scores["far"],
        near=scores["near_parallel"],
        background=scores["background_rank"],
        neighbor=scores["neighbor_rank"],
    )


def build(root, holdout=False, temporal=False, pivot=False):
    cases = [(r, root, list(MODELS)) for r in requests(root / "cases.json")]
    if holdout:
        extra = root / "holdout"
        cases.extend((r, extra, ["ideo"]) for r in requests(extra / "cases.json"))
    photos, rows = {}, []
    for row, source, models in cases:
        if row["scene"] not in photos:
            photos[row["scene"]] = base64.b64encode(
                Path(row["image"]).read_bytes()
            ).decode()
        with np.load(source / "labels" / (row["id"] + ".npz")) as labels:
            flow = labels["flow"]
            cells = np.argwhere(
                labels["mobile"] & (np.linalg.norm(flow, axis=2) > 1e-8)
            )
            reference = [[int(x), int(y), *flow[y, x].tolist()] for y, x in cells]
        rows.append(
            dict(
                **{k: row[k] for k in ("id", "scene", "category", "point", "drag")},
                reference=reference,
                second=panel(root, "temporal/hy", row)
                if temporal and source == root and row["category"] == "seesaw"
                else None,
                panels=[panel(source, name, row) for name in models],
            )
        )
    if pivot:
        from scene_response_pivot import audit as audit_pivot

        extra = root / "pivot"
        pivots = requests(extra / "cases.json")
        for name in ("ideo", "qwen"):
            for ix, record in enumerate(audit_pivot(extra, name)):
                entries = pivots[2 * ix : 2 * ix + 2]
                first = entries[0]
                comparison = dict(
                    id=first["id"].removesuffix("-near") + "-" + name,
                    category="pivot",
                    center=record["center"],
                    point=first["point"],
                    drag=first["drag"],
                    panels=[],
                )
                for kind, request in zip(("near", "far"), entries):
                    scene = request["scene"]
                    photos[scene] = base64.b64encode(
                        Path(request["image"]).read_bytes()
                    ).decode()
                    p = panel(extra, name, request)
                    with np.load(extra / "labels" / (scene + ".npz")) as label:
                        f = label["flow"]
                        reference = [
                            [int(x), int(y), *f[y, x].tolist()]
                            for y, x in np.argwhere(label["mobile"])
                        ]
                    p.update(
                        scene=scene,
                        reference=reference,
                        center_score=record[kind],
                        pivot=kind,
                    )
                    comparison["panels"].append(p)
                rows.append(comparison)
    data = json.dumps(
        dict(rows=rows, photos=photos), separators=(",", ":"), allow_nan=False
    )
    (root / "gallery.html").write_text(
        HTML.replace("__CAPTURES__", data.replace("<", r"\u003c"))
    )


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Scene Lab · Frozen response atlas</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f0;color:#172e2e;font:16px/1.45 system-ui,sans-serif}
main{max-width:1510px;padding:30px 4%;margin:auto}h1{font:500 clamp(30px,3.3vw,54px)/1.08 Georgia,serif;letter-spacing:-.04em;margin:8px 0 15px}
.eyebrow{font:600 12px system-ui;letter-spacing:2px;text-transform:uppercase;color:#38705f}
p{max-width:92ch;margin:5px 0 15px}small,footer{font-size:13px;color:#4c625e}
nav,.switch{display:flex;gap:6px;flex-wrap:wrap;align-items:center}nav{margin:22px 0 11px}.switch{margin-left:auto}
button,select{font:inherit;padding:9px 12px;max-width:100%;background:white;color:inherit;border:1px solid #b2beb8;border-radius:8px;cursor:pointer}
button[aria-pressed=true]{background:#164b44;color:white;border-color:#164b44}
#legend{min-height:38px;font-size:14px;display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-bottom:10px}
i{display:inline-block;width:11px;height:11px;border-radius:50%}
#panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:17px}
@media(min-width:736px){#panels.paired{grid-template-columns:repeat(2,minmax(0,1fr));max-width:1000px}}
article{overflow:hidden;background:white;border-radius:14px;border:1px solid #d5ded8}
header,.metric{padding:13px 16px;display:flex;align-items:baseline;justify-content:space-between;gap:8px}
.metric{font-size:14px;padding:7px 16px;border-bottom:1px solid #ebeeeb}
.metric:last-child{border:none;padding-bottom:14px}.metric b{font-variant-numeric:tabular-nums}
figure{margin:0 0 7px;position:relative;background:#202626}img,canvas{width:100%;display:block}
canvas{position:absolute;inset:0}footer{margin:21px 0;padding-top:16px;border-top:1px solid #ccd4ce}
@media(max-width:1000px){.switch{margin-left:0}header{display:grid;gap:1px}#panels{gap:9px}.metric{display:grid;gap:1px}}
@media(max-width:735px){#panels{grid-template-columns:1fr}main{padding:20px 4%}.metric,header{display:flex}select{order:-1;width:100%}button{font-size:14px}}
</style><main>
<div class="eyebrow">Scene Lab &nbsp; / &nbsp; Frozen weights &nbsp; / &nbsp; 512 × 512</div>
<h1>Where does a local change travel?</h1>
<p>Compare two opposite local perturbations of the same still scene. The dashed circle marks the excluded 40 px radius. The arrow shows the requested direction.</p>
<nav><button id="prev" aria-label="Previous gesture">←</button><select id="pick" aria-label="Gesture"></select>
<button id="next" aria-label="Next gesture">→</button>
<div class="switch"><button data-mode="strength">Strength</button><button data-mode="direction">Direction</button><button data-mode="velocity">Velocity</button><button data-mode="reference">Reference</button><button data-mode="source">Source</button></div></nav>
<div id="scope"></div>
<label id="compare" hidden><input id="later" type="checkbox"> Read HyNomas in the untouched second slot</label><div id="legend"></div><div id="panels"></div>
<footer>
<p>Strength ranks the response norm within each panel. Brightness cannot be compared across models. Direction scores the sign of the clean response projected on reference motion. Velocity uses the opposite sign outside the disk. Both readouts come from the same forward passes. The near and far cosines pool the full latent templates, giving textured cells more weight. The field is a sensitivity measurement from a single noise level, σ = 0.35. It is not observed displacement.</p>
<p>Rank compares one moving cell with controls in the same 16 px distance band. A tie earns half a point. A dash means no eligible comparison. Studio object masks describe hypothetical rigid drags in two layouts rendered by two VAEs. HyNomas uses one zero text token and a single attention segment with four repeated frames per slot. The two-slot option is a sensitivity test on a repeated still, without future video observations.</p></footer>
</main><script>
const data=__CAPTURES__, rows=data.rows, get=id=>document.getElementById(id), pick=get('pick');
let mode='strength',index=Math.max(0,rows.findIndex(r=>r.id===location.hash.slice(1)));
const fixed=x=>x==null?'—':x.toFixed(3);
const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
rows.forEach((r,i)=>pick.add(new Option(String(i+1).padStart(2,'0')+' / '+rows.length+'   '+r.id.replaceAll('_',' '),i)));
function draw(c,r,p){
 const g=c.getContext('2d'), pitch=512/p.n;
 const disk=(x,y,r,fill)=>{g.fillStyle=fill;g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fill()};
 if(mode==='source')return;
 if(mode==='reference'){
  const max=Math.max(1,...r.reference.map(([x,y,u,v])=>Math.hypot(u,v)));
  for(const [x,y,u,v] of r.reference){
   const len=5+9*Math.hypot(u,v)/max;
   g.save();g.translate(x*16+8,y*16+8);g.rotate(Math.atan2(v,u));
   for(const [color,w] of [['#09201d',4],['#8efff1',2]]){
    g.strokeStyle=color;g.lineWidth=w;g.beginPath();g.moveTo(-len/2,0);g.lineTo(len/2,0);
    g.lineTo(len/2-3,-3);g.moveTo(len/2,0);g.lineTo(len/2-3,3);g.stroke();
   }
   g.restore();
  }
 }else for(let i=0;i<p.rank.length;i++){
  const x=(i%p.n+.5)*pitch,y=(Math.floor(i/p.n)+.5)*pitch;
  if(mode==='strength'){
   const q=p.rank[i]/100;
   if(q<.7)continue;
   g.fillStyle='rgba(255,182,38,'+(.08+.74*(q-.70)/.3)+')';g.fillRect(x-pitch/2,y-pitch/2,pitch,pitch);
  }else if(p.sign[i]){
   const agrees=p.sign[i]===(mode==='velocity'?-1:1);
   disk(x,y,pitch*.37,'#102a30');disk(x,y,pitch*.29,agrees?'#73ffdf':p.sign[i]===2?'white':'#ff796c');
  }
 }
 if(r.center){
  const [cx,cy]=r.center;
  for(const [color,w] of [['#142b30',5],['#ffe27c',2]]){
   g.strokeStyle=color;g.lineWidth=w;g.beginPath();g.arc(cx+.5,cy+.5,24,0,Math.PI*2);g.stroke();
  }
 }
 const [x,y]=r.point,[u,v]=r.drag,a=Math.atan2(v,u);
 g.save();g.translate(x+.5,y+.5);g.rotate(a);
 for(const [color,w] of [['#102a30',6],['white',3]]){
  g.strokeStyle=color;g.lineWidth=w;g.setLineDash([7,5]);g.beginPath();g.arc(0,0,40,0,Math.PI*2);g.stroke();g.setLineDash([]);
  g.beginPath();g.moveTo(0,0);g.lineTo(33,0);g.moveTo(22,-9);g.lineTo(33,0);g.lineTo(22,9);g.stroke();
 }
 disk(0,0,5,'white');g.restore();
}
function show(){
 const row=rows[index];pick.value=index;history.replaceState(null,'','#'+row.id);
 document.querySelectorAll('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===mode));
 get('compare').hidden=!row.second;
 get('scope').textContent=row.center?'Shifted pivot · noise seed 31415 · the yellow circle marks the center. Its velocity cosine along the pointer should go from negative to positive.':row.panels.length===1?'Held-out seesaw · Ideogram only · noise seed 2718':'Original comparison · noise seed 1729';
 get('legend').innerHTML=(mode==='direction'||mode==='velocity')?'<i style="background:#20bc9b"></i> Agrees with reference <i style="background:#fb6855"></i> Opposite sign · white means zero · only eligible moving cells shown':
 mode==='reference'?'Reference motion for scoring only · arrows follow the mechanism or hypothetical object drag · no model prediction':
 mode==='strength'?'<i style="background:#ffb626"></i> Top 30% of remote responses · brighter means stronger within this view':'Original PNG without overlays';
 const target=get('panels');target.replaceChildren();target.classList.toggle('paired',Boolean(row.center));
 const panels=row.panels.slice();
 if(row.second&&get('later').checked)panels[2]=row.second;
 for(const p of panels){
  const box=document.createElement('article'), caption=document.createElement('header');
  caption.innerHTML='<b>'+p.model+(p.pivot?' · '+p.pivot+' support':'')+'</b><small>'+p.n+' × '+p.n+' grid</small>';box.append(caption);
  const f=document.createElement('figure'),img=new Image(),canvas=document.createElement('canvas');
  canvas.width=canvas.height=512;img.alt=row.id;img.src='data:image/png;base64,'+data.photos[p.scene||row.scene];
  f.append(img,canvas);box.append(f);draw(canvas,p.pivot?{...row,reference:p.reference}:row,p);
  const metric=(k,v)=>{const el=document.createElement('div');el.className='metric';el.innerHTML='<span>'+k+'</span><b>'+v+'</b>';box.append(el)};
  const velocity=mode==='velocity',sign=velocity?-1:1;
  const agree=velocity?(p.support?p.sign.filter(i=>i===-1).length/p.support:null):p.agreement;
  if(p.pivot){
   metric('Center velocity · along drag',fixed(p.center_score.parallel));
   metric('Center velocity · transverse',fixed(p.center_score.transverse));
  }
  metric((velocity?'Velocity':'Clean')+' sign · '+p.support+' cells',pct(agree));
  if(row.category==='seesaw'){
   const cosine=(x)=>fixed(x==null?null:sign*x);
   metric('Near ∥ / far cosine',cosine(p.near.template_cosine)+' / '+cosine(p.far.template_cosine));
   metric('Far transverse cosine',cosine(p.far.transverse_cosine));
  }
  if(row.category.startsWith('transfer'))metric('Rank vs neighbor · '+p.neighbor.paired+' cells',pct(p.neighbor.response));
  if(row.category.startsWith('transfer')){
   metric('Color alone vs neighbor',pct(p.neighbor.color));
   metric('Latent cosine vs neighbor',pct(p.neighbor.latent_cosine));
  }
  metric('Rank vs background',pct(p.background.response));
  metric('Color alone vs background',pct(p.background.color));target.append(box);
 }
}
get('later').onchange=show;
pick.onchange=()=>{index=Number(pick.value);show()};
get('next').onclick=()=>{index=(index+1)%rows.length;show()};
get('prev').onclick=()=>{index=(index+rows.length-1)%rows.length;show()};
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;show()});
show();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--pivot", action="store_true")
    build(**vars(parser.parse_args()))
