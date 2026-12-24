"""Offline comparison of pull estimates on held-out waist observations."""

import argparse
import json
import os
from pathlib import Path

from scene_drape_fixtures import pull
from scene_pivot_trace import digest, read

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


def hypothesis_gallery_data(root, graph68, graph69, graph70):
    """Prepare the natural-bend bank comparison without the v70 oracle fields."""
    data = read(root / "results.json")
    cases = read(graph68 / "design.json")["cases"]
    selected = {
        method: field
        for method, field in (("multi", "selection"), ("transfer", "transfer_selection"))
        if method in data["methods"]
    }
    if "multi" not in selected:
        raise ValueError("Missing multi-height selector")
    if len(data["seeds"]) != 3:
        raise ValueError("Expected the three shared noise seeds")
    if not data.get("levels"):
        raise ValueError("Missing natural-bend hypothesis levels")
    for name, folder in (("graph-v68", graph68), ("graph-v69", graph69), ("graph-v70", graph70)):
        expected = data.get("sources", {}).get(name)
        if expected and digest(folder / "design.json") != expected:
            raise ValueError(f"Mismatched {name} design")
    if data.get("baseline") and digest(graph70 / "results.json") != data["baseline"]:
        raise ValueError("Mismatched v70 baseline")

    table = {
        key: case
        for key, case in cases.items()
        if case["split"] == "test" and case["condition"] == "both"
    }
    if len(table) != 48:
        raise ValueError("Expected 48 combined-condition test cases")
    seeds = [str(seed) for seed in data["seeds"]]
    methods = list(data["methods"])
    summary = {}
    gallery_cases = []
    for kind in KINDS:
        total = {method: 0.0 for method in selected}
        count = {method: 0 for method in selected}
        for method, field in selected.items():
            for seed in seeds:
                fold = data["diagnostics"][kind]["folds"][seed]
                values = fold.get(field)
                if values is None or set(values) != set(table):
                    raise ValueError(f"Incomplete {method} selections for {kind}/{seed}")
                for key, drift in values.items():
                    if len(drift) != 3:
                        raise ValueError("Natural-bend selections must have three values")
                    total[method] += sum(
                        abs(float(a) - float(b))
                        for a, b in zip(drift, table[key]["drift"], strict=True)
                    )
                    count[method] += 3
        summary[kind] = {method: total[method] / count[method] for method in selected}

    for key, case in table.items():
        frame = (graph68 / case["frame"]).resolve()
        frame_root = (graph68 / "frames").resolve()
        if frame.parent != frame_root or not frame.is_file():
            raise ValueError("Missing or invalid natural-drape frame")
        estimates = {kind: {} for kind in KINDS}
        selections = {kind: {} for kind in KINDS}
        for kind in KINDS:
            for method in methods:
                predictions = data["models"][kind][method]["predictions"]
                for seed in seeds:
                    result = predictions[seed][key]
                    if len(result["values"]) != 3:
                        raise ValueError("Pull estimates must have three values")
                    estimates[kind].setdefault(method, {})[seed] = {
                        field: result[field] for field in ("values", "best", "pred")
                    }
                    if method in selected:
                        values = data["diagnostics"][kind]["folds"][seed][selected[method]][key]
                        selections[kind].setdefault(method, {})[seed] = values
        gallery_cases.append(
            dict(
                key=key,
                pair=case["pair"],
                cut=case["cut"],
                background=case["background"],
                frame=Path(os.path.relpath(frame, root.resolve())).as_posix(),
                drift=case["drift"],
                free=case["truth"].index(-1) if -1 in case["truth"] else -1,
                pull=pull(case).tolist(),
                estimates=estimates,
                selections=selections,
            )
        )
    links = {
        name: Path(os.path.relpath(folder / "index.html", root.resolve())).as_posix()
        for name, folder in (("v68", graph68), ("v69", graph69), ("v70", graph70))
    }
    return dict(
        cases=gallery_cases,
        methods=methods,
        seeds=seeds,
        levels=data["levels"],
        selection_methods=list(selected),
        summary=summary,
        links=links,
    )


def write(root, previous, source=None):
    payload = json.dumps(
        gallery_data(root, previous, source), separators=(",", ":"), allow_nan=False
    )
    (root / "index.html").write_text(HTML.replace("__DATA__", payload.replace("<", "\\u003c")))


def write_hypothesis(root, graph68, graph69, graph70):
    payload = json.dumps(
        hypothesis_gallery_data(root, graph68, graph69, graph70),
        separators=(",", ":"),
        allow_nan=False,
    )
    (root / "index.html").write_text(
        HYPOTHESIS_HTML.replace("__DATA__", payload.replace("<", "\\u003c"))
    )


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


HYPOTHESIS_HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene Lab · Natural bend hypotheses</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f1;color:#1a3134;font:15px/1.5 system-ui,sans-serif}
main{width:min(1080px,94%);margin:34px auto 56px}header,.controls,.hero,.drift-row{display:flex;gap:16px;align-items:center}
header{justify-content:space-between;border-bottom:1px solid #bfc8c2;padding-bottom:14px}
h1{font:normal clamp(32px,4vw,52px)/1.1 Georgia,serif;letter-spacing:-1.4px;margin:28px 0 10px}
p{margin:4px 0 18px;color:#475d60}.eyebrow,label{font-size:11px;letter-spacing:1.45px;font-weight:700;text-transform:uppercase}
.controls{flex-wrap:wrap;align-items:end;margin:24px 0 18px}.controls label{display:grid;gap:5px;flex:1;min-width:170px}
select,button{font:500 14px system-ui;border:1px solid #bac5c3;padding:9px 11px;border-radius:7px;background:white;color:inherit;cursor:pointer;min-height:40px}
button:hover,select:hover{border-color:#1e6458}button{width:42px}section{padding:20px;border:1px solid #d7ddd7;background:white;border-radius:14px;margin:12px 0}
.hero{align-items:flex-start}.hero img{display:block;width:min(38%,380px);height:auto;max-height:420px;object-fit:contain;background:#e6e9e6;border-radius:8px}
.case-info{flex:1;min-width:0}h2{font-size:20px;margin:0 0 10px}small,.muted{color:#526366;font-size:13px}
.metric{display:inline-block;margin:4px 7px 4px 0;padding:5px 9px;border:1px solid #d9dfd9;border-radius:20px;background:#fafaf8;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin:8px 0 14px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
.truth{background:#176b59}.multi{background:#bd5a34}.transfer{background:#6355a6}
.drift-row{margin:11px 0;gap:12px}.point{width:96px;flex:none;font-weight:650}.scale{position:relative;height:12px;border-radius:7px;background:#eeefea;flex:1;min-width:80px}
.scale:after{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:#657575}
.mark{position:absolute;width:4px;height:12px;border-radius:3px;top:0;transform:translateX(-50%)}.mark.truth{z-index:1}.mark.multi{top:2px;height:8px}.mark.transfer{top:4px;height:4px}
.values{min-width:172px;font-variant-numeric:tabular-nums;font-size:13px;color:#475d60}
.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:9px 8px;border-bottom:1px solid #e4e8e3;text-align:left;white-space:nowrap}th{font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#526366}
td.method{font-weight:650}td.v{min-width:74px;padding:6px;border-radius:5px;margin-right:4px;text-align:right;background:#eef2ef}
td.v.bad{background:#fae8e1;color:#9e4126}.links{display:flex;gap:12px;flex-wrap:wrap;margin-top:16px}.links a{color:#1e6458;text-decoration:none;border-bottom:1px solid #9ab8af}
@media(max-width:720px){main{width:94%;margin-top:20px}.hero{display:block}.hero img{width:100%;max-width:460px;max-height:none;margin-bottom:14px}section{padding:13px}.drift-row{gap:7px;flex-wrap:wrap}.point{width:92px}.values{width:100%;text-align:right}th,td{padding:7px 5px}}
</style>
<main>
<header><b class="eyebrow">Scene Lab &nbsp; / &nbsp; 71</b><small>Frozen VAEs · Three shared seeds · Held-out natural bends</small></header>
<h1>Can height differences find the natural drape?</h1>
<p>Each scene combines a tilted camera with independent fabric bends. The skirt area is hidden. Which bodice, if any, hangs free?</p>
<div class="controls"><label>VAE<select id="kind"><option value="qwen">Qwen Image 2.1</option><option value="ideo">Ideogram 4.6 Dev</option></select></label>
<label>Noise seed<select id="seed"></select></label><label>Test case<select id="case"></select></label>
<button id="prev" aria-label="Previous example">←</button><button id="next" aria-label="Next example">→</button></div>
<section class="hero"><img id="frame" alt="Held-out generated garment with natural drape"><div class="case-info">
<h2 id="title"></h2><div id="case-meta" class="muted"></div><div id="summary"></div>
<p id="pull-truth"></p><small>Negative values point left relative to the garment.</small></div></section>
<section><h2>Natural bend selected from the bank</h2><small>Each row compares the true bend with two predictions. The mean absolute errors above cover 48 scenes and three seeds.</small>
<div id="legend" class="legend"></div><div id="drift"></div><small>Bank levels (px) · <span id="levels"></span></small></section>
<section><h2>Signed pull readout</h2><small>“Closest” picks the waist with the smallest absolute pull. “Gate” can abstain. Red marks a wrong direction or a free waist with more than 2 px of predicted pull.</small>
<div class="table-wrap"><table><thead><tr><th>Method</th><th>Left</th><th>Center</th><th>Right</th><th>Closest</th><th>Gate</th></tr></thead><tbody id="predictions"></tbody></table></div>
<div class="links" id="links"></div></section></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), kind=$('kind'), seed=$('seed'), example=$('case')
const labels={high:'Upper band',low:'Lower band',multi:'Multi-height',transfer:'Cut holdout',fixed:'Fixed center',reverse_bank:'Reversed bank',upper:'v70 upper reference',offset:'Offset baseline',anchored:'Anchored baseline'}
const points=['Left waist','Center waist','Right waist'], selected=data.selection_methods
const fmt=x=>(x>0?'+':'')+Number(x).toFixed(1), point=i=>i<0?'none':points[i]||'none'
const options=(el,arr)=>el.replaceChildren(...arr.map(([v,t])=>new Option(t,v)))
options(seed,data.seeds.map(s=>[s,s]));seed.value=data.seeds[0]
options(example,data.cases.map((c,i)=>[i,c.key]))
function marker(value,cls){const p=Math.max(0,Math.min(100,50+Number(value)*2.5));return '<i class="mark '+cls+'" style="left:'+p+'%"></i>'}
function draw(){
 const item=data.cases[Number(example.value)], model=kind.value, run=seed.value
 $('frame').src=item.frame;$('title').textContent=item.key
 $('case-meta').textContent=item.cut+' · '+item.background+' · '+item.pair+' · Free waist — '+point(item.free)
 $('pull-truth').innerHTML='<b>Natural bend</b> · '+item.drift.map(fmt).join(' / ')+' px<br><b>True pull</b> · '+item.pull.map(fmt).join(' / ')+' px'
 $('levels').textContent=data.levels.map(fmt).join(', ')
 $('summary').replaceChildren(...selected.map(method=>{const e=document.createElement('span');e.className='metric';e.textContent=labels[method]+' · bend MAE '+data.summary[model][method].toFixed(1)+' px';return e}))
 $('legend').replaceChildren(...[['truth','Generated drift'],...selected.map(m=>[m,labels[m]+' choice'])].map(([cls,label])=>{const e=document.createElement('span');e.innerHTML='<i class="dot '+cls+'"></i>'+label;return e}))
 const picks=selected.map(m=>[m,item.selections[model][m][run]])
 $('drift').innerHTML=item.drift.map((actual,i)=>'<div class="drift-row"><span class="point">'+points[i]+'</span><div class="scale">'+marker(actual,'truth')+picks.map(([m,v])=>marker(v[i],m)).join('')+'</div><span class="values">'+fmt(actual)+' · '+picks.map(([m,v])=>fmt(v[i])).join(' · ')+'</span></div>').join('')
 $('predictions').replaceChildren(...data.methods.map(method=>{
  const result=item.estimates[model][method][run], actual=item.pull
  const row=document.createElement('tr'), cells=result.values.map((v,i)=>{
   const bad=actual[i]===0?Math.abs(v)>2:v*actual[i]<=0
   return '<td class="v '+(bad?'bad':'')+'">'+fmt(v)+'</td>'
  }).join('')
  row.innerHTML='<td class="method">'+labels[method]+'</td>'+cells+'<td>'+point(result.best)+'</td><td>'+point(result.pred)+'</td>'
  return row
 }))
}
kind.onchange=seed.onchange=example.onchange=draw
for(const [id,step] of [['next',1],['prev',-1]])$(id).onclick=()=>{example.selectedIndex=(example.selectedIndex+step+example.length)%example.length;draw()}
$('links').replaceChildren(...Object.entries(data.links).map(([version,url])=>{const a=document.createElement('a');a.href=url;a.textContent=version+' gallery';return a}))
draw()
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("baseline", type=Path, nargs="?")
    args = cli.parse_args()
    if args.baseline is None:
        write(args.root, args.previous, args.source)
    else:
        if args.source is None:
            cli.error("v71 gallery needs v68, v69, and v70 folders")
        write_hypothesis(args.root, args.previous, args.source, args.baseline)
