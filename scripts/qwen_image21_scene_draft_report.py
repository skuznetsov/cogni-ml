"""Reproducible numerical summary and synchronized local viewer for the wrist probe."""

import argparse
import json
from pathlib import Path

import numpy as np

from qwen_image21_scene_draft_train import LAYERS, SEEDS, load_teacher


def read(path):
    return json.loads(path.read_text())


def teacher_direction(root):
    """Descriptive retrieval on known training edits, excluding the query's view."""
    rows = [r for r in read(root / "poses.json") if r["split"] == "train"]
    folder = root / "teacher" / "deltas"
    load_teacher(folder, "identity")
    maps = np.stack([load_teacher(folder, r["key"]).numpy() for r in rows])
    ids = np.array([r["id"] for r in rows])
    angles = np.array([r["angle"] for r in rows])
    same = np.equal.outer(ids, ids)
    metrics = {}
    for i, layer in enumerate(LAYERS):
        v = maps[:, 64 * i : 64 * (i + 1)].reshape(len(rows), -1)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        if np.any(norm == 0) or same.all(axis=1).any():
            raise ValueError("missing FFN contrast or competing view")
        v = v / norm
        pred = angles[np.where(same, -np.inf, v @ v.T).argmax(1)]
        metrics[layer] = dict(
            n=len(rows),
            sign=int((angles * pred > 0).sum()),
            exact=int((angles == pred).sum()),
        )
    return metrics


def report(root):
    data = dict(training_retrieval=teacher_direction(root), seeds=SEEDS, clips={})
    for clip, prefix in [("6322", ""), ("6321", "near/")]:
        folder = root / prefix
        score = read(folder / "score.json")
        poses = [r for r in read(folder / "poses.json") if r["split"] == "test"]
        if set(score["rows"]) != {r["key"] for r in poses}:
            raise ValueError("incomplete test matrix")
        data["clips"][clip] = dict(
            prefix=prefix,
            poses=poses,
            rows=score["rows"],
            summary=score["summary"],
            timing=read(folder / "timing.json")["summary"],
        )
    raw = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (root / "report.json").write_text(raw + "\n")
    (root / "comparison.html").write_text(
        HTML.replace("__DATA__", raw.replace("<", r"\u003c"))
    )
    print("Cross-view retrieval on training edits", data["training_retrieval"])
    print(root / "comparison.html")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene Lab · Wrist rotation</title>
<style>
*{box-sizing:border-box}body{background:#f6f5f0;color:#192e30;font:15px/1.4 system-ui;margin:0}
main{max-width:1220px;padding:25px 32px;margin:auto}header,section>div,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:2px solid #223637;padding-bottom:15px}
h1{font:normal 33px Georgia,serif;margin:0}b{font-weight:650}nav{gap:7px}
select,button{font:inherit;border:1px solid #c8cfca;padding:6px 8px;border-radius:6px;background:white;color:inherit;cursor:pointer}
section{margin-top:18px}section>div{margin-bottom:9px}section b{color:#08725f}
figure{margin:0}article{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}
.crop{aspect-ratio:1;position:relative;overflow:hidden;border-radius:6px;background:#dadad4}
img{position:absolute}figcaption{padding-top:6px;font-variant-numeric:tabular-nums}
small{display:block;font-size:13px;color:#475d5b}footer{border-top:1px solid #bbc5bf;margin-top:18px;padding-top:12px}
@media(max-width:760px){main{padding:14px}article{grid-template-columns:repeat(5,145px);overflow-x:auto}}
</style>
<main><header><h1>Scene Lab  /  Wrist rotation</h1>
<nav><label>Training seed <select id="seed"></select></label>
<button id="zoom">Full frame</button><button id="control">More controls</button></nav></header>
<section id="cross"></section><section id="near"></section>
<footer>Measured rotation at the intended wrist / with up to 8 px of realignment. A dash marks an uncertain fit.
<br>Edge similarity compares the finger region to the controlled turn at its intended position. Higher is closer.
<br>Both references are synthetic in-plane turns of the same toy. Use the menus to inspect all 68 commands.</footer>
</main><script>
const data=__DATA__, seed=document.querySelector('#seed');
for(const s of data.seeds)seed.add(new Option(s,s));
let full=false,extra=false;
const methods=[['source','Original'],['target','Known turn'],['coarse','Geometry'],['plain','Draft'],['ffn','Draft + FFN']];
function create(id,clip,initial,label){
 const section=document.getElementById(id),d=data.clips[clip];
 section.innerHTML='<div><b>'+label+'</b><select aria-label="View and angle for '+clip+'"></select><span></span></div><article></article>';
 const s=section.querySelector('select');
 for(const p of d.poses)s.add(new Option('IMG_'+clip+' · '+p.id.slice(-3)+'  /  '+(p.angle>0?'+':'')+p.angle+'°',p.key));
 s.value=initial;
 function update(){
  const p=d.poses.find(x=>x.key===s.value),suffix=+seed.value===data.seeds[0]?'':'-'+seed.value;
  const fields=extra?[...methods.slice(0,3),['calibrated','Mean offset'],['shuffled','Shuffled FFN']]:methods;
  const stats=name=>d.summary[name].within_5deg+'/'+d.poses.length;
  section.querySelector('span').textContent='Within ±5° at position · Geometry '+stats('coarse')+'   /   Draft + FFN '+stats('ffn'+suffix);
  const size=full?192:72, start=p.center.map(n=>Math.max(0,Math.min(192-size,n-size/2)));
  const deg=a=>a==null?'—':(a>0?'+':'')+a+'°';
  section.querySelector('article').innerHTML=fields.map(([method,title])=>{
    const m=method+(['ffn','plain','shuffled'].includes(method)?suffix:'');
    const r=d.rows[p.key][m];
    const text=r?deg(r.angle_deg)+' / '+deg(r.free_angle_deg)+' · edges '+r.placed_edges.toFixed(2):'Stationary source';
    return '<figure><div class="crop"><img alt="'+title+'" style="width:'+19200/size+'%;left:'+-100*start[0]/size+'%;top:'+-100*start[1]/size+'%" src="'+d.prefix+m+'/'+p.key+'.png"></div><figcaption>'+title+'<small>'+text+'</small></figcaption></figure>';
  }).join('');
 }
 s.onchange=update;return update;
}
const cross=create('cross','6322','ninja22_052_m34','Different clip');
const near=create('near','6321','ninja21_018_p34','Same clip · unseen views');
function update(){cross();near()}seed.onchange=update;
document.querySelector('#zoom').onclick=function(){full=!full;this.textContent=full?'Wrist crops':'Full frame';update()};
document.querySelector('#control').onclick=function(){extra=!extra;this.textContent=extra?'Draft models':'More controls';update()};
update();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
