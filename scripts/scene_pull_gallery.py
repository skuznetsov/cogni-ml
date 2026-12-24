"""Offline comparison of pull estimates on held-out waist observations."""

import argparse
import json
import os
from pathlib import Path

from scene_drape_fixtures import pull
from scene_pivot_trace import read

KINDS = ("qwen", "ideo")
SIGNS = ("neg", "zero", "pos")


def gallery_data(root, previous, source=None):
    views = read(root / "design.json") if source is not None else None
    source = source or root
    data = read(root / "results.json")
    base = read(previous / "design.json")["cases"]
    old = read(previous / "challenge/design.json")["cases"]
    fresh = read(source / "design.json")["cases"]
    runs = [str(s) for s in data["seeds"]] + ["clean"]
    groups = {k: [] for k in ("reverse", "cancel", "small", "large", "both", "curve")}

    def frame(folder, c):
        path = folder / "frames" / (c["upper"] + ".png")
        if not path.is_file() or path.parent != folder / "frames":
            raise ValueError("Missing gallery frame")
        return Path(os.path.relpath(path, root)).as_posix()

    def references(key):
        if views is None:
            return {}
        return {
            k: frame(root, {"upper": views[k][key]})
            for k in ("upper", "neutral")
            if key in views[k]
        }

    def paired(key):
        if not views or key not in views["neutral"]:
            return {}
        return {
            f"{kind}/{seed}": data["diagnostics"][kind]["rest"][seed]["oracle"]["predictions"][key]
            for kind in KINDS
            for seed in runs
        }

    def values(section, keys, j=None):
        out = {}
        for kind in KINDS:
            for m in data["methods"]:
                method = data["models"][kind][m]
                for seed in runs:
                    obs = method[section][seed]
                    if j is None:
                        o = obs[keys[0]]
                        entry = [o["values"], o["best"], o["pred"]]
                    else:
                        entry = [[obs[k][j] for k in keys]]
                    out[f"{kind}/{m}/{seed}"] = entry
        return out

    for table, directory, section in (
        (fresh, source, "curve_reversals"),
        (old, previous / "challenge", "reversals"),
    ):
        for k, c in table.items():
            if c["mode"] not in ("reverse", "cancel", "small", "large") or not k.endswith("-neg"):
                continue
            if base[c["source"]]["split"] != "test":
                raise ValueError("Training reversal in gallery")
            triple = c["mode"] == "reverse"
            pair = c["group" if triple else "pair"]
            j = c["index"]
            keys = [pair + "-" + s for s in (SIGNS if triple else ("neg", "pos"))]
            if any(table[q]["index"] != j or table[q]["source"] != c["source"] for q in keys):
                raise ValueError("Unpaired interventions")
            groups[c["mode"]].append(
                dict(
                    name=pair.replace("reverse-", ""),
                    frames=[frame(directory, table[q]) for q in keys],
                    xy=c["tops"][j],
                    truth=[table[q]["signed"][j] if triple else table[q]["signed"] for q in keys],
                    estimates=values(section, keys, j),
                    refs=references(keys[0]),
                )
            )
    for k, c in base.items():
        if c["split"] != "test" or c["condition"] != "both":
            continue
        for mode, folder, case, key, section in (
            ("both", previous, c, k, "predictions"),
            ("curve", source, fresh["curve-" + k], "curve-" + k, "novel"),
        ):
            groups[mode].append(
                dict(
                    name=c["pair"],
                    frames=[frame(folder, case)],
                    truth=pull(c).tolist(),
                    loose=c["truth"].index(-1) if -1 in c["truth"] else -1,
                    estimates=values(section, [key]),
                    refs=references(key),
                    paired=paired(key),
                )
            )
    if [len(g) for g in groups.values()] != [12, 12, 12, 12, 48, 48]:
        raise ValueError("Incomplete gallery")
    summary = {}
    if views:
        for kind in KINDS:
            for m in data["methods"]:
                r = data["models"][kind][m]
                loose = r["metrics"]["noisy"]["both"]
                summary[f"{kind}/{m}"] = [
                    r["direction"]["noisy"]["cancel"]["both_signs"],
                    loose["forced"],
                    loose["false"],
                ]
    return dict(groups=groups, methods=data["methods"], runs=runs, summary=summary)


def write(root, previous, source=None):
    payload = json.dumps(
        gallery_data(root, previous, source), separators=(",", ":"), allow_nan=False
    )
    (root / "index.html").write_text(HTML.replace("__DATA__", payload.replace("<", "\\u003c")))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene Lab · Pull and neutral bend</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f1;color:#1a3134;font:15px/1.5 system-ui,sans-serif}
main{width:min(1080px,94%);margin:34px auto 56px}header,nav,.row,.split{display:flex;gap:16px;align-items:center}
header,.split{justify-content:space-between}header{border-bottom:1px solid #bfc8c2;padding-bottom:14px}
h1{font:normal clamp(32px,4vw,52px)/1.1 Georgia,serif;letter-spacing:-1.4px;margin:28px 0 10px}
p{margin:4px 0 20px;color:#475d60}.eyebrow,label{font-size:11px;letter-spacing:1.45px;font-weight:700;text-transform:uppercase}
nav{flex-wrap:wrap;margin:24px 0 18px;gap:12px;align-items:end}label{display:grid;gap:5px;flex:1}
select,button{font:500 14px system-ui;border:1px solid #bac5c3;padding:9px 11px;border-radius:7px;background:white;color:inherit;cursor:pointer;min-height:40px}
button:hover,select:hover{border-color:#1e6458}button{width:42px}section{padding:20px;border:1px solid #d7ddd7;background:white;border-radius:14px;margin:12px 0}
#images{display:grid;gap:12px;margin-top:12px}figure{margin:0;text-align:center;min-width:0}canvas{width:100%;display:block;background:#e6e9e6;border-radius:6px}
figcaption{font-weight:600;margin-top:8px}small{color:#526366;font-size:13px}#cards{display:grid;grid-template-columns:1fr 1fr;gap:16px}
h2{font-size:20px;margin:0}b{font-weight:650}.scale{position:relative;height:9px;border-radius:5px;background:#eeefea;overflow:hidden}
.scale:after{content:"";display:block;position:absolute;height:100%;width:1px;left:50%;top:0;background:#415354}
.bar{height:100%;position:absolute;background:#176b59}.bad .bar{background:#bc5734}.bad b{color:#a44227}
.row{margin:12px 0;font-variant-numeric:tabular-nums}.row span{min-width:88px}.row b{min-width:78px;text-align:right}
.scale{flex:1}.note{padding-top:12px;border-top:1px solid #ddd;font-size:14px}.muted{color:#586b6c}
@media(max-width:750px){#cards{grid-template-columns:1fr;gap:0}section{padding:12px}nav{gap:7px}header small{display:none}label{max-width:100%}.row{gap:7px}figcaption{font-size:12px}}
#refs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:16px;margin-top:16px}
#refs:empty{display:none}#refs figure:only-child{max-width:520px;margin:auto;width:100%}#refs img{width:100%;aspect-ratio:512/220;object-fit:cover;object-position:top;display:block;border-radius:6px}
#refs figcaption{font-size:13px;color:#475d60;font-weight:500}
#images.compare{max-width:590px;margin-inline:auto}#totals{display:flex;gap:14px;flex-wrap:wrap}
#totals div{flex:1;min-width:235px;font-size:14px;font-variant-numeric:tabular-nums}
</style>
<main>
<header><b class="eyebrow">Scene Lab &nbsp; / &nbsp; 69</b><small>Frozen VAE · Single-frame inference · Synthetic fabric</small></header>
<h1>Can the model find zero?</h1>
<p>Compare the direction of pull with the position of the fabric edge. Each prediction uses just one frame.</p>
<nav>
<label>Test<select id="mode"><option value="reverse">New curve · three states</option><option value="cancel">Fixed edge · ±8 px</option>
<option value="small">Small pull · ±3 px</option><option value="large">Large pull · ±14 px</option>
<option value="both">Loose top · drape + tilt</option><option value="curve">Loose top · new curve</option></select></label>
<label>Readout<select id="method"></select></label><label>Noise seed<select id="seed"></select></label>
<label>Example<select id="case"></select></label>
<button id="prev" aria-label="Previous example">←</button><button id="next" aria-label="Next example">→</button></nav>
<div id="totals"></div>
<section><div class="split"><b id="title"></b><small id="number"></small></div><div id="images"></div><div id="refs"></div></section>
<div id="cards"></div>
<small>Minuses indicate leftward pull in garment coordinates. The center line is zero. Bars clip at ±32 px.
Warm bars mark a wrong sign or a zero estimate outside ±2 px. A correct ordering can still miss the neutral point.</small>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), mode=$('mode'), method=$('method'), seed=$('seed'), example=$('case')
const labels={previous:'Previous regression',linear:'Linear control',direct:'Direct',pair_only:'Differences only',anchored:'Differences + zero',stable:'Prior + consistency',offset:'Masked + constant',blank:'Gray control',separate:'Independent noise',upper:'Learned reference',upper_stable:'Reference + consistency'}
const px=x=>(x>0?'+':'')+x.toFixed(1)+' px', slot=i=>i<0?'none':['left','middle','right'][i]
const options=(el,arr)=>el.replaceChildren(...arr.map(([v,t])=>new Option(t,v)))
options(method,data.methods.map(k=>[k,labels[k]]));method.value='anchored'
const neutral=data.methods.includes('upper')
if(neutral){
 method.value='upper';mode.value='both'
 document.querySelector('.eyebrow').textContent='Scene Lab   /   70'
 document.querySelector('h1').textContent='What does the fabric look like at rest?'
 document.querySelector('p').textContent='The network predicts waist features from the isolated top. The zero-pull image is a test target. The totals below combine three noise seeds.'
}
options(seed,data.runs.map(s=>[s,s==='clean'?'Clean field':s]))
function setup(){
 const g=data.groups[mode.value]
 options(example,g.map((o,i)=>[i,o.name]))
 if('loose' in g[0])example.value=g.findIndex(o=>o.loose>=0)
 draw()
}
function draw(){
 const g=data.groups[mode.value], item=g[+example.value], t=item.truth, loose='loose' in item
 $('number').textContent=(1+Number(example.value))+' of '+g.length
 $('title').textContent=loose?'Ground truth · loose top: '+slot(item.loose):
 (mode.value==='reverse'||mode.value==='cancel'?'One waist · fixed endpoint':'One waist · fixed drape')
 $('images').classList.toggle('compare',neutral&&loose)
 $('refs').replaceChildren(...Object.entries(item.refs).map(([id,url])=>{
  const fig=document.createElement('figure'),im=new Image(),cap=document.createElement('figcaption')
  im.src=url;im.alt=id==='upper'?'Isolated upstream fabric':'True reference without pull'
  cap.textContent=id==='upper'?'Isolated top · deformation masked before encoding':'Zero pull · scoring only, same natural bend'
  fig.append(im,cap);return fig
 }))
 if(neutral)$('totals').replaceChildren(...['qwen','ideo'].map(kind=>{
    const [signs,rank,falsePos]=data.summary[kind+'/'+method.value],s=document.createElement('div')
    s.innerHTML='<b>'+(kind==='qwen'?'Qwen':'Ideogram')+'</b> &nbsp; Fixed-edge signs '+signs+'/36 · First choice '+rank+'/108 · False alarms '+falsePos+'/36'
    return s
 }))
 $('images').style.gridTemplateColumns='repeat('+item.frames.length+',minmax(0,1fr))'
 $('images').replaceChildren(...item.frames.map((url,i)=>{
  const fig=document.createElement('figure'),canvas=document.createElement('canvas'),cap=document.createElement('figcaption')
  const im=new Image(),w=loose?512:128,h=loose?226:100
  canvas.width=2*w;canvas.height=2*h
  im.onload=()=>canvas.getContext('2d').drawImage(im,loose?0:item.xy[0]-64,loose?0:item.xy[1]-49,w,h,0,0,2*w,2*h)
  im.onerror=()=>cap.textContent='Missing frame'
  cap.textContent=loose?t.map((v,j)=>slot(j)+' '+px(v)).join('   ·   '):px(t[i])
  im.src=url;fig.append(canvas,cap);return fig
 }))
 $('cards').replaceChildren(...['qwen','ideo'].map(kind=>{
  const card=document.createElement('section'),[v,best,pred]=item.estimates[[kind,method.value,seed.value].join('/')]
  const signs=v[0]<0&&v.at(-1)>0,ordered=v.every((x,i)=>!i||x>v[i-1])
  let note=loose?'First choice: '+slot(best)+' · After threshold: '+slot(pred):
      (ordered?'Ordered':'Order missed')+' · '+(signs?'Both signs correct':'Sign missed')+(v.length===3?' · Zero error '+Math.abs(v[1]).toFixed(1)+' px':'')
  const ideal=item.paired?.[kind+'/'+seed.value]
  if(ideal)note+='<br>With true zero-pull frame: <b>'+slot(ideal.map(Math.abs).indexOf(Math.min(...ideal.map(Math.abs))))+'</b> ('+ideal.map(px).join(', ')+')'
  card.innerHTML='<h2>'+(kind==='qwen'?'Qwen Image 2.1':'Ideogram 4.6 Dev')+'</h2>'+v.map((x,i)=>{
   const bad=t[i]===0?Math.abs(x)>2:x*t[i]<=0,w=Math.min(50,Math.abs(x)*50/32)
   return '<div class="row '+(bad?'bad':'')+'"><span class="muted">'+(loose?slot(i):px(t[i]))+'</span><div class="scale"><div class="bar" style="width:'+w+'%;left:'+(x<0?50-w:50)+'%"></div></div><b>'+px(x)+'</b></div>'
  }).join('')+'<div class="note">'+note+'</div>'
  return card
 }))
}
mode.onchange=setup;method.onchange=seed.onchange=example.onchange=draw
for(const [id,step] of [['next',1],['prev',-1]])$(id).onclick=()=>{
 example.selectedIndex=(example.selectedIndex+step+example.length)%example.length;draw()
}
setup()
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("source", type=Path, nargs="?")
    args = cli.parse_args()
    write(args.root, args.previous, args.source)
