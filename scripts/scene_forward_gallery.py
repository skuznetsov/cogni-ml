"""Offline gallery for joint natural-drape and signed-pull predictions."""

import argparse
import base64
import json
import math
import os
from pathlib import Path

from scene_drape_fixtures import pull
from scene_pivot_trace import read

KINDS = ("qwen", "ideo")


def _axis(values, name):
    axis = [float(value) for value in values]
    if len(axis) < 2 or any(not math.isfinite(value) for value in axis):
        raise ValueError(f"Invalid {name} axis")
    if any(right <= left for left, right in zip(axis, axis[1:])):
        raise ValueError(f"Unordered {name} axis")
    return axis


def _joint(grid, drift_axis, pull_axis):
    if len(grid) != len(drift_axis) or any(len(row) != len(pull_axis) for row in grid):
        raise ValueError("Joint posterior shape does not match axes")
    values = [[float(value) for value in row] for row in grid]
    flat = [value for row in values for value in row]
    if any(not math.isfinite(value) or value < 0 for value in flat):
        raise ValueError("Invalid joint posterior mass")
    total = sum(flat)
    peak = max(flat, default=0.0)
    if total <= 0 or peak <= 0:
        raise ValueError("Empty joint posterior mass")

    mean_drift = sum(drift_axis[i] * sum(row) for i, row in enumerate(values)) / total
    mean_pull = (
        sum(
            pull_axis[j] * sum(values[i][j] for i in range(len(values)))
            for j in range(len(pull_axis))
        )
        / total
    )
    # Eight-bit square-root intensity keeps the embedded gallery small while
    # retaining visible low-probability tails in the static heat map.
    density = bytes(
        min(255, round(math.sqrt(value / peak) * 255)) for row in values for value in row
    )
    return {
        "density": base64.b64encode(density).decode("ascii"),
        "mean": [mean_drift, mean_pull],
        "pull_sd": math.sqrt(
            sum(
                value * (pull_axis[j] - mean_pull) ** 2
                for row in values
                for j, value in enumerate(row)
            )
            / total
        ),
    }


def gallery_data(root, world):
    root, world = root.resolve(), world.resolve()
    data = read(root / "results.json")
    design = read(world / "design.json")
    available = list(data["methods"])
    if "forward" not in available:
        raise ValueError("Missing forward joint method")
    methods = [method for method in ("forward", "multi") if method in available]
    methods.extend(method for method in available if method not in methods)
    seeds = [str(seed) for seed in data["seeds"]]
    axes = data["axes"]
    drift_axis = _axis(axes["drift"], "drift")
    pull_axis = _axis(axes["pull"], "pull")
    if len(seeds) != 3 or not methods or len(set(methods)) != len(methods):
        raise ValueError("Expected three seeds and a unique method list")

    selected = {
        key: case
        for key, case in design["cases"].items()
        if case["split"] == "test" and case["condition"] == "both"
    }
    if len(selected) != 48:
        raise ValueError("Expected 48 combined-condition test cases")

    frame_root = (world / "frames").resolve()
    cases = []
    summary = {kind: {} for kind in KINDS}
    for kind in KINDS:
        for method in methods:
            metrics = data["models"][kind][method]["metrics"]["noisy"]["both"]
            summary[kind][method] = {
                "sign": int(metrics["all"]["sign"]),
                "n": int(metrics["all"]["n"]),
                "forced": int(metrics["forced"]),
            }

    for key, case in selected.items():
        frame = (world / case["frame"]).resolve()
        if frame.parent != frame_root or not frame.is_file():
            raise ValueError("Missing or invalid held-out frame")
        truth_pull = [float(value) for value in pull(case).tolist()]
        drift = [float(value) for value in case["drift"]]
        if len(truth_pull) != 3 or len(drift) != 3:
            raise ValueError("Each held-out case must have three waist points")

        estimates = {kind: {} for kind in KINDS}
        joints = {kind: {} for kind in KINDS}
        for kind in KINDS:
            for method in methods:
                predictions = data["models"][kind][method]["predictions"]
                for seed in seeds:
                    result = predictions[seed][key]
                    values = [float(value) for value in result["values"]]
                    if len(values) != 3:
                        raise ValueError("Each method must predict three signed pulls")
                    estimates[kind].setdefault(method, {})[seed] = {
                        "values": values,
                        "best": int(result["best"]),
                        "pred": int(result["pred"]),
                    }
            for seed in seeds:
                fold_case = data["diagnostics"][kind]["folds"][seed]["cases"][key]
                if len(fold_case["mass"]) != 3 or len(fold_case["drift"]) != 3:
                    raise ValueError("Joint posterior needs three waist distributions")
                joints[kind][seed] = {
                    "mass": [_joint(grid, drift_axis, pull_axis) for grid in fold_case["mass"]],
                    "drift": [float(value) for value in fold_case["drift"]],
                }

        cases.append(
            {
                "key": key,
                "pair": case["pair"],
                "cut": case["cut"],
                "background": case["background"],
                "frame": Path(os.path.relpath(frame, root)).as_posix(),
                "drift": drift,
                "pull": truth_pull,
                "free": case["truth"].index(-1) if -1 in case["truth"] else -1,
                "estimates": estimates,
                "joints": joints,
            }
        )

    return {
        "cases": cases,
        "methods": methods,
        "seeds": seeds,
        "axes": {"drift": drift_axis, "pull": pull_axis},
        "summary": summary,
    }


def write(root, world):
    root = root.resolve()
    payload = json.dumps(gallery_data(root, world), separators=(",", ":"), allow_nan=False)
    (root / "index.html").write_text(HTML.replace("__DATA__", payload.replace("<", "\\u003c")))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene Lab · Joint drape and pull</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5f1;color:#1a3134;font:15px/1.5 system-ui,sans-serif}
main{width:min(1120px,94%);margin:32px auto 54px}header,.controls,.heading{display:flex;align-items:center;gap:16px}
header,.heading{justify-content:space-between}header{border-bottom:1px solid #bfc8c2;padding-bottom:14px}
h1{font:normal clamp(32px,4vw,52px)/1.1 Georgia,serif;letter-spacing:-1.4px;margin:27px 0 8px}
p{margin:4px 0 18px;color:#475d60}.eyebrow,label{font-size:11px;letter-spacing:1.4px;font-weight:700;text-transform:uppercase}
small,.muted{color:#526366;font-size:13px}.controls{flex-wrap:wrap;align-items:end;margin:23px 0 17px;gap:10px}
label{display:grid;gap:5px;flex:1;min-width:140px}select,button{font:500 14px system-ui;border:1px solid #bac5c3;padding:9px 11px;border-radius:7px;background:#fff;color:inherit;min-height:40px}
button{width:42px;cursor:pointer}button:hover,select:hover{border-color:#1e6458}section{padding:18px;border:1px solid #d7ddd7;background:#fff;border-radius:14px;margin:12px 0}
.hero{display:grid;grid-template-columns:minmax(220px,38%) 1fr;gap:22px;align-items:center}.hero img{width:100%;aspect-ratio:2/1;object-fit:cover;object-position:top;background:#e6e9e6;border-radius:7px;display:block}
h2{font-size:20px;margin:0 0 9px}.metric{display:inline-block;margin:5px 8px 2px 0;padding:5px 9px;border:1px solid #d9dfd9;border-radius:20px;background:#fafaf8;font-variant-numeric:tabular-nums}
.key{font-weight:650}.truth-dot,.mean-diamond{display:inline-block;width:11px;height:11px;margin:0 6px 0 3px;vertical-align:-1px}
.truth-dot{border-radius:50%;background:#176b59;border:2px solid #fff;box-shadow:0 0 0 1px #176b59}.mean-diamond{background:#c55a34;transform:rotate(45deg)}
.chart{position:relative;margin-top:12px}.chart canvas{display:block;width:100%;height:auto;background:#fbfcfa;border:1px solid #e1e6e0;border-radius:7px}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:9px 0 0}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:8px 7px;border-bottom:1px solid #e4e8e3;text-align:right;white-space:nowrap}th{font-size:10px;letter-spacing:.8px;text-transform:uppercase;color:#526366}th:first-child,td:first-child{text-align:left}
td.method{font-weight:650}td.value{min-width:70px}td.bad{color:#a44227;background:#fae8e1;border-radius:4px}td.choice{color:#526366}
.foot{margin:12px 2px 0;line-height:1.45}
@media(max-width:720px){main{margin-top:20px}.hero{grid-template-columns:1fr;gap:12px}.hero img{max-height:420px;max-width:480px}section{padding:13px}th,td{padding:7px 5px}.heading{align-items:start;gap:4px;flex-direction:column}}
</style>
<main>
<header><b class="eyebrow">Scene Lab &nbsp; / &nbsp; 72</b><small>Held-out natural drape · Three shared noise seeds</small></header>
<h1>Can we tell a natural bend from a pull?</h1>
<p>Select a waist to see which combinations of bend and pull could explain the same frame.</p>
<div class="controls">
<label>VAE<select id="kind"><option value="qwen">Qwen Image 2.1</option><option value="ideo">Ideogram 4.6 Dev</option></select></label>
<label>Noise seed<select id="seed"></select></label><label>Held-out case<select id="case"></select></label>
<label>Waist point<select id="point"><option value="0">Left</option><option value="1" selected>Center</option><option value="2">Right</option></select></label>
<button id="prev" aria-label="Previous example">←</button><button id="next" aria-label="Next example">→</button></div>
<section class="hero"><img id="frame" alt="Held-out generated garment with natural drape"><div>
<div class="heading"><h2 id="title"></h2><small id="number"></small></div><div id="case-meta" class="muted"></div>
<p id="truth"></p><div id="summary"></div></div></section>
<section><div class="heading"><h2>Joint posterior for bend and pull</h2><small id="point-title"></small></div>
<small>Darker cells have greater probability. Color intensity follows a square-root scale.</small>
<div class="legend"><span><i class="truth-dot"></i>Simulator target</span><span><i class="mean-diamond"></i>Predicted mean</span></div>
<div class="chart"><canvas id="joint" width="900" height="470" aria-label="Joint probability heat map"></canvas></div>
<p class="foot" id="joint-values"></p></section>
<section><h2>Signed pull by method</h2><small>Red cells show a wrong pull direction or an estimate over 2 px when the true pull is zero. The last two columns pool the same 48 scenes across three seeds. The gate can abstain even when the closest waist is correct.</small>
<div class="table-wrap"><table><thead><tr><th>Method</th><th>Left</th><th>Center</th><th>Right</th><th>Closest</th><th>Gate</th><th>Direction</th><th>Forced free choices</th></tr></thead><tbody id="predictions"></tbody></table></div></section>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), kind=$('kind'), seed=$('seed'), example=$('case'), point=$('point')
const names={left:'Left waist',center:'Center waist',right:'Right waist'}
const labels={forward:'Forward joint',plain:'Plain · unweighted',uncrossed:'Uncrossed · old only',endpoint:'Endpoint only',inverse:'Inverse regressor',upper:'Upper · v70',multi:'Multi · v71',offset:'Offset',anchored:'Anchored'}
const fmt=x=>(Number(x)>0?'+':'')+Number(x).toFixed(1), slot=i=>i<0?'none':['Left','Center','Right'][i]||'none'
const options=(el,arr)=>el.replaceChildren(...arr.map(([v,t])=>new Option(t,v)))
options(seed,data.seeds.map(s=>[s,s]));seed.value=data.seeds[0]
options(example,data.cases.map((c,i)=>[i,c.key]));
function drawHeatmap(canvas,joint,truth){
 const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height,da=data.axes.drift,pa=data.axes.pull
 const margin={left:64,right:18,top:18,bottom:58},plotW=w-margin.left-margin.right,plotH=h-margin.top-margin.bottom
 const nx=da.length,ny=pa.length,raw=atob(joint.density),density=new Uint8Array(raw.length)
 for(let i=0;i<raw.length;i++)density[i]=raw.charCodeAt(i)
 ctx.clearRect(0,0,w,h);ctx.fillStyle='#fbfcfa';ctx.fillRect(0,0,w,h)
 const cellW=plotW/nx,cellH=plotH/ny
 for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){
  const v=density[i*ny+j]/255,low=[239,244,239],high=[23,100,84]
  ctx.fillStyle='rgb('+low.map((x,k)=>Math.round(x+(high[k]-x)*v)).join(',')+')'
  ctx.fillRect(margin.left+i*cellW,margin.top+(ny-1-j)*cellH,cellW+.5,cellH+.5)
 }
 const x=(v)=>margin.left+cellW/2+(Number(v)-da[0])/(da.at(-1)-da[0])*(plotW-cellW)
 const y=(v)=>margin.top+plotH-cellH/2-(Number(v)-pa[0])/(pa.at(-1)-pa[0])*(plotH-cellH)
 ctx.strokeStyle='rgba(32,54,51,.22)';ctx.lineWidth=1
 if(da[0]<=0&&da.at(-1)>=0){ctx.beginPath();ctx.moveTo(x(0),margin.top);ctx.lineTo(x(0),margin.top+plotH);ctx.stroke()}
 if(pa[0]<=0&&pa.at(-1)>=0){ctx.beginPath();ctx.moveTo(margin.left,y(0));ctx.lineTo(margin.left+plotW,y(0));ctx.stroke()}
 function marker(d,p,mean){const px=Math.max(margin.left,Math.min(margin.left+plotW,x(d))),py=Math.max(margin.top,Math.min(margin.top+plotH,y(p)))
  ctx.beginPath();if(mean){ctx.moveTo(px,py-8);ctx.lineTo(px+8,py);ctx.lineTo(px,py+8);ctx.lineTo(px-8,py);ctx.closePath();ctx.fillStyle='#c55a34';ctx.strokeStyle='#fff'}
  else{ctx.arc(px,py,7,0,Math.PI*2);ctx.fillStyle='#176b59';ctx.strokeStyle='#fff'}ctx.lineWidth=2.5;ctx.fill();ctx.stroke()}
 marker(truth[0],truth[1],false);marker(joint.mean[0],joint.mean[1],true)
 ctx.fillStyle='#526366';ctx.font='12px system-ui';ctx.textAlign='center';ctx.textBaseline='top'
 for(const value of [da[0],0,da.at(-1)]){const px=x(value);ctx.fillText(fmt(value),px,margin.top+plotH+8)}
 ctx.textAlign='right';ctx.textBaseline='middle'
 for(const value of [pa[0],0,pa.at(-1)])ctx.fillText(fmt(value),margin.left-9,y(value))
 ctx.fillStyle='#1a3134';ctx.font='13px system-ui';ctx.textAlign='center';ctx.textBaseline='bottom';ctx.fillText('Natural drape / drift (px)',margin.left+plotW/2,h-3)
 ctx.save();ctx.translate(15,margin.top+plotH/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.textBaseline='top';ctx.fillText('Signed pull (px)',0,0);ctx.restore()
}
function draw(){
 const item=data.cases[Number(example.value)],model=kind.value,run=seed.value,waist=Number(point.value)
 $('frame').src=item.frame;$('title').textContent=item.key;$('number').textContent=(Number(example.value)+1)+' of '+data.cases.length
 $('case-meta').textContent=item.cut+' · '+item.background+' · Free waist — '+slot(item.free)
 $('truth').innerHTML='<b>Natural bend</b> · '+item.drift.map(fmt).join(' / ')+' px<br><b>Signed pull</b> · '+item.pull.map(fmt).join(' / ')+' px'
 $('point-title').textContent=names[['left','center','right'][waist]]
 const joint=item.joints[model][run].mass[waist]
 const observed=[item.drift[waist],item.pull[waist]]
 drawHeatmap($('joint'),joint,observed)
 $('joint-values').textContent='Target bend '+fmt(observed[0])+' px and pull '+fmt(observed[1])+' px · Mean bend '+fmt(joint.mean[0])+' px and pull '+fmt(joint.mean[1])+' px · Pull standard deviation '+joint.pull_sd.toFixed(1)+' px'
 const answer=item.estimates[model].forward[run]
 $('summary').textContent='Forward model · closest '+slot(answer.best)+' · '+(answer.pred<0?'gate abstains':'gate selects '+slot(answer.pred))
 $('predictions').replaceChildren(...data.methods.map(method=>{
  const result=item.estimates[model][method][run],aggregate=data.summary[model][method],row=document.createElement('tr')
  row.append(cell(labels[method]||method,'method'))
  result.values.forEach((value,i)=>{
   const bad=item.pull[i]===0?Math.abs(value)>2:value*item.pull[i]<=0
   row.append(cell(fmt(value),'value'+(bad?' bad':'')))
  })
  row.append(cell(slot(result.best),'choice'),cell(slot(result.pred),'choice'))
  row.append(cell(aggregate.sign+'/'+aggregate.n,'choice'),cell(aggregate.forced+'/108','choice'))
  return row
 }))
}
function cell(text,cls){const td=document.createElement('td');td.className=cls;td.textContent=text;return td}
kind.onchange=seed.onchange=example.onchange=point.onchange=draw
for(const [id,step] of [['next',1],['prev',-1]])$(id).onclick=()=>{example.selectedIndex=(example.selectedIndex+step+example.length)%example.length;draw()}
draw()
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("forward", type=Path, help="graph-v72 folder containing results.json")
    cli.add_argument("world", type=Path, help="graph-v68 folder containing design.json and frames/")
    args = cli.parse_args()
    write(args.forward, args.world)
