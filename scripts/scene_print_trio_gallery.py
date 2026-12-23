"""Build the offline Scene Lab 64 comparison gallery from results.json."""

import argparse
import json
from pathlib import Path, PurePosixPath


def assignment(value, location):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(v) is not int or v not in (-1, 0, 1, 2) for v in value)
    ):
        raise ValueError(f"{location}: expected three assignments in -1..2")


def validate(data):
    seeds, cases, models = data["seeds"], data["cases"], data["models"]
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct integers")
    if not cases or not models:
        raise ValueError("cases and models must be nonempty")
    for key, case in cases.items():
        frame = PurePosixPath(case["frame"])
        if frame.is_absolute() or ".." in frame.parts or not frame.parts:
            raise ValueError(f"{key}: frame must be a relative path")
        for name in ("tops", "skirts"):
            points = case[name]
            if (
                not isinstance(points, list)
                or len(points) != 3
                or any(
                    not isinstance(p, list)
                    or len(p) != 2
                    or any(type(v) not in (int, float) or not 0 <= v <= 512 for v in p)
                    for p in points
                )
            ):
                raise ValueError(f"{key}.{name}: expected three points in 512 × 512")
        assignment(case["truth"], f"{key}.truth")
    for model, item in models.items():
        if not item["methods"]:
            raise ValueError(f"{model}: methods must be nonempty")
        for seed, predictions in item["predictions"].items():
            if seed not in {str(s) for s in seeds}:
                raise ValueError(f"{model}: unknown seed {seed}")
            for key, methods in predictions.items():
                if key not in cases:
                    raise ValueError(f"{model}: unknown case {key}")
                for method, value in methods.items():
                    if method not in item["methods"]:
                        raise ValueError(f"{model}: unknown method {method}")
                    assignment(value, f"{model}/{seed}/{key}/{method}")


def summarize(data):
    """Score only recorded predictions. Missing records remain visible as coverage."""
    out = {}
    for model, item in data["models"].items():
        out[model] = {}
        for method in item["methods"]:
            counts = dict(
                partial=0, partial_exact=0, missing_owner=0, full=0, full_exact=0, absent=0
            )
            seeds = data["seeds"][:1] if method in item.get("deterministic", ()) else data["seeds"]
            for seed in seeds:
                records = item["predictions"].get(str(seed), {})
                for key, case in data["cases"].items():
                    pred = records.get(key, {}).get(method)
                    if pred is None:
                        counts["absent"] += 1
                        continue
                    truth = case["truth"]
                    if -1 in truth:
                        counts["partial"] += 1
                        counts["partial_exact"] += pred == truth
                        counts["missing_owner"] += [v == -1 for v in pred] == [
                            v == -1 for v in truth
                        ]
                    else:
                        counts["full"] += 1
                        counts["full_exact"] += pred == truth
            out[model][method] = counts
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene Lab 64 · Three dresses</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f5ef;color:#192f32;font:16px/1.5 -apple-system,BlinkMacSystemFont,sans-serif}
main{width:min(1120px,94vw);margin:24px auto 60px}header{border-bottom:1px solid #c4ceca;padding-bottom:12px}
.mark{font-size:13px;font-weight:750;letter-spacing:2px;text-transform:uppercase;color:#12675e}
.mark:before{content:"";display:inline-block;width:11px;height:11px;background:#c92b38;border-radius:50%;margin-right:9px}
h1,h2{font:500 clamp(32px,4vw,48px)/1.12 Georgia,serif;letter-spacing:-1px;margin:22px 0 10px}
h2{font-size:30px}h3{font-size:17px;margin:0 0 8px}p,small{color:#4b6060}p{margin:8px 0 16px;max-width:82ch}
.controls{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}.control{display:flex;flex-direction:column;gap:3px;font-size:13px;font-weight:650;min-width:90px}
button,select{font:inherit;color:inherit;background:#fff;border:1px solid #bdc9c5;border-radius:8px;padding:8px 11px;max-width:100%}
button{cursor:pointer}button:disabled{cursor:default;opacity:.6}button[aria-pressed=true]{background:#155c55;border-color:#155c55;color:white}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid #b86c17;outline-offset:2px}
.workspace{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(260px,.8fr);gap:22px;align-items:start}
figure{margin:0;min-width:0}.stage{position:relative;aspect-ratio:1;background:#e3e8e3;border-radius:14px;overflow:hidden}
.stage img,.stage svg{position:absolute;inset:0;width:100%;height:100%}.stage svg{pointer-events:none}
figcaption{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:13px;padding:8px 0;color:#4b6060}
a{color:#12675e;text-underline-offset:3px}.panel{background:#fff;border:1px solid #cbd4cf;border-radius:14px;padding:16px;min-width:0}
.topbuttons{display:flex;gap:6px;margin:10px 0;flex-wrap:wrap}.topbuttons button{flex:1}
.toggle{display:flex;gap:8px;align-items:center;margin:13px 0;font-size:14px}.toggle input{accent-color:#155c55;width:18px;height:18px}
.readout{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
.readout th,.readout td{text-align:left;border-bottom:1px solid #dce2dd;padding:9px 5px}
.readout th{font-size:12px;color:#4b6060}.right{text-align:right!important}
.good{color:#12675e}.bad{color:#a92532}.muted{color:#667674}.status{font-weight:650}
.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:13px;color:#4b6060;margin:8px 0}
.line{display:inline-block;width:22px;border-top:3px solid #14776d;vertical-align:middle;margin-right:5px}
.truthline{border-top:3px dashed #ad5c12}
section{border-top:1px solid #c4ceca;margin-top:28px;padding-top:2px}.table{overflow-x:auto}
.summary{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
.summary th,.summary td{padding:10px 8px;border-bottom:1px solid #d7dcd8;text-align:right;white-space:nowrap}
.summary th:first-child,.summary td:first-child,.summary th:nth-child(2),.summary td:nth-child(2){text-align:left}
.summary th{font-size:12px;color:#4b6060}.selected{background:#e4efea}footer{margin-top:22px;font-size:13px}
@media(max-width:700px){main{margin-top:12px}.workspace{grid-template-columns:1fr;gap:10px}.panel{padding:12px}.controls{gap:8px}.control{flex:1 1 110px}button,select{padding:8px}.summary th,.summary td{padding:8px 5px}}
</style></head><body><main>
<header><div class="mark">Scene Lab / 64</div></header>
<h1>__TITLE__</h1>
<p>Inspect top-to-skirt ownership across layouts and noise seeds. Each scene has three top anchors and three possible skirt positions. Select a top to compare its predicted partner with the reference.</p>
<div class="controls">
<label class="control">Model<select id="model"></select></label>
<label class="control">Scene<select id="scene"></select></label>
<label class="control">Noise seed<select id="seed"></select></label>
<label class="control">Method<select id="method"></select></label>
</div>
<p id="mode"></p><div class="workspace">
<figure><div class="stage"><img id="frame" alt="Dress scene"><svg id="overlay" viewBox="0 0 512 512" aria-hidden="true"></svg></div>
<figcaption><span id="layout"></span><a id="original" target="_blank" rel="noopener">Open original image ↗</a></figcaption>
<label class="toggle"><input id="anchors" type="checkbox" checked> Show anchor labels</label>
</figure>
<div class="panel">
<h3>Assignment readout</h3>
<small>Select a top on the image or below to trace its predicted skirt. Reveal the reference when ready to compare.</small>
<div class="topbuttons" id="tops"></div>
<label class="toggle"><input id="reveal" type="checkbox"> Reveal reference</label><button type="button" id="nextMiss" hidden>Next mismatch</button>
<div class="legend"><span><i class="line"></i>Prediction</span><span id="truthlegend" hidden><i class="line truthline"></i>Reference</span></div>
<div id="readout"></div>
<p id="detail" aria-live="polite"></p>
</div></div>
<section><h2>Across scenes and seeds</h2>
<p>Each partial scene has one top without a skirt. Full scenes have three pairs. Clean paths and geometry are counted once per scene. Other rows repeat the same scenes at three noise seeds.</p>
<div class="table" id="summary"></div>
<p><small>Partial exact requires all three assignments to match. Lone top requires exactly the right top to be unmatched. Full exact requires all three assignments to match on full scenes. Each cell shows correct / recorded. Absent predictions are excluded and counted separately.</small></p>
</section>
<footer><a href="results.json">Download measurements</a> &nbsp; __OTHER__</footer>
</main><script>
const report=__REPORT__, data=report.data, summaries=report.summaries;
const $=id=>document.getElementById(id);
const modelNames={qwen:"Qwen Image 2.1",ideo:"Ideogram 4.6 Dev"};
let model=Object.keys(data.models)[0], scene=Object.keys(data.cases)[0],
    seed=String(data.seeds[0]), method=Object.keys(data.models[model].methods)[0], activeTop=0;
function options(id, pairs, selected) {
  $(id).replaceChildren(...pairs.map(([v,l])=>new Option(l,v,false,String(v)===String(selected))));
}
function el(tag,text,cls){const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;return e}
function imagePath(path){return "./"+path.split("/").map(encodeURIComponent).join("/")}
function assignment(v){return v===undefined?"Unavailable":v===-1?"No match":"S"+(v+1)}
function prediction(){return data.models[model].predictions[seed]?.[scene]?.[method]}
function svg(tag,attrs,content){
  const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
  if(content!==undefined)n.textContent=content;
  $("overlay").append(n);
}
function draw(c,pred,showTruth){
  $("overlay").replaceChildren();
  const from=c.tops[activeTop];
  function link(v,color,dash){
    if(v===undefined||v<0)return;
    const to=c.skirts[v];
    svg("line",{x1:from[0],y1:from[1],x2:to[0],y2:to[1],stroke:"#fff", "stroke-width":5,opacity:.8,"stroke-dasharray":dash});
    svg("line",{x1:from[0],y1:from[1],x2:to[0],y2:to[1],stroke:color,"stroke-width":3,"stroke-dasharray":dash});
  }
  link(pred?.[activeTop],"#14776d","none");
  if(showTruth)link(c.truth[activeTop],"#ad5c12","7 5");
  if(!$("anchors").checked)return;
  for(const [points,prefix] of [[c.tops,"T"],[c.skirts,"S"]]){
    points.forEach(([x,y],i)=>{
      const active=prefix==="T"&&i===activeTop;
      svg("circle",{cx:x,cy:y,r:active?7:5,fill:active?"#155c55":"#fff",stroke:"#192f32","stroke-width":2});
      const lx=Math.max(18,Math.min(494,x+15)), ly=Math.max(14,Math.min(500,y-10));
      svg("text",{x:lx,y:ly,fill:"#fff",stroke:"#192f32","stroke-width":4,
        "paint-order":"stroke","font-size":15,"font-weight":700,"text-anchor":"middle"},prefix+(i+1));
      if(prefix==="T"){
        svg("circle",{cx:x,cy:y,r:16,fill:"transparent",style:"pointer-events:all;cursor:pointer"});
        $("overlay").lastChild.addEventListener("click",()=>{activeTop=i;render()});
      }
    });
  }
}
function readout(c,pred,truth){
  const table=el("table","","readout"), head=el("tr","");
  for(const title of ["Top","Prediction",...(truth?["Reference"]:[])])head.append(el("th",title));
  const thead=el("thead","");thead.append(head);table.append(thead);
  const body=el("tbody","");
  c.truth.forEach((t,i)=>{
    const row=el("tr","");row.append(el("td","T"+(i+1)));
    const p=pred?.[i], state=truth&&p!==undefined?(p===t?"good":"bad"):"";
    row.append(el("td",assignment(p),state));
    if(truth)row.append(el("td",assignment(t)));
    body.append(row);
  });
  table.append(body);$("readout").replaceChildren(table);
  const p=pred?.[activeTop], t=c.truth[activeTop];
  $("detail").textContent="T"+(activeTop+1)+" · "+(p===undefined?"No prediction recorded":p===-1?"No skirt predicted": "Predicted "+assignment(p))+
    (truth?" · Reference "+assignment(t)+(p===undefined?"":p===t?" · Correct":" · Incorrect"):"");
}
function summary(){
  const table=el("table","","summary"), h=el("tr","");
  for(const title of ["Model","Method","Partial exact","Lone top","Full exact","Unrecorded"])h.append(el("th",title));
  const hd=el("thead","");hd.append(h);table.append(hd);
  const body=el("tbody",""), score=(a,b)=>b?a+" / "+b:"—";
  for(const [m,methods] of Object.entries(summaries)){
    for(const [k,s] of Object.entries(methods)){
      const r=el("tr","",m===model&&k===method?"selected":"");
      for(const v of [modelNames[m]||m,data.models[m].methods[k],score(s.partial_exact,s.partial),
        score(s.missing_owner,s.partial),score(s.full_exact,s.full),s.absent])r.append(el("td",v));
      body.append(r);
    }
  }
  table.append(body);$("summary").replaceChildren(table);
}
function mismatch(){
  const keys=Object.keys(data.cases), start=keys.indexOf(scene);
  for(let d=1;d<=keys.length;d++){
    const key=keys[(start+d)%keys.length];
    const pred=data.models[model].predictions[seed]?.[key]?.[method];
    if(!pred)continue;
    const index=pred.findIndex((p,i)=>p!==data.cases[key].truth[i]);
    if(index>=0)return [key,index];
  }
}
function render(){
  options("model",Object.keys(data.models).map(k=>[k,modelNames[k]||k]),model);
  options("scene",Object.entries(data.cases).map(([k,c])=>[k,k+" · "+c.layout]),scene);
  options("seed",data.seeds.map(s=>[s,String(s)]),seed);
  const methods=data.models[model].methods;
  if(!(method in methods))method=Object.keys(methods)[0];
  options("method",Object.entries(methods),method);
  const item=data.models[model], fixed=item.deterministic?.includes(method);
  $("seed").disabled=Boolean(fixed);
  $("mode").textContent=(method==="same_input"
    ? "Controlled input · Known occupied slots were used to prepare the latent, with free assignment."
    : item.forced?.includes(method)
    ? "Known occupied slots · Every existing skirt must be assigned."
    : "Unknown count · The method can leave any top or skirt unassigned.")+
    (method.startsWith("matched") ? " Uses other scenes from the same group." : "")+
    (fixed ? " This result does not depend on noise." : "");
  const c=data.cases[scene], pred=prediction(), truth=$("reveal").checked;
  const path=imagePath(c.frame);$("frame").src=path;$("original").href=path;
  $("layout").textContent="Scene "+scene.toUpperCase()+" · Layout "+c.layout;
  $("truthlegend").hidden=!truth;
  const miss=truth&&mismatch();
  $("nextMiss").hidden=!truth;
  $("nextMiss").disabled=!miss;
  $("nextMiss").textContent=miss?"Next mismatch":"No mismatches at this seed";
  $("nextMiss").onclick=()=>{if(miss){[scene,activeTop]=miss;render()}};
  $("tops").replaceChildren(...c.tops.map((_,i)=>{
    const b=el("button","T"+(i+1));b.setAttribute("aria-pressed",String(i===activeTop));
    b.onclick=()=>{activeTop=i;render();$("tops").children[i].focus()};return b;
  }));
  draw(c,pred,truth);readout(c,pred,truth);summary();
}
$("model").onchange=e=>{model=e.target.value;render()};
$("scene").onchange=e=>{scene=e.target.value;render()};
$("seed").onchange=e=>{seed=e.target.value;render()};
$("method").onchange=e=>{method=e.target.value;render()};
$("anchors").onchange=render;$("reveal").onchange=render;if("continuity" in data.models[model].methods)method="continuity";
render();
</script></body></html>"""


def build(root):
    data = json.loads((root / "results.json").read_text())
    validate(data)
    summary = summarize(data)
    for model, item in data["models"].items():
        for name, values in item.get("counts", {}).items():
            metrics = values.get("total", values)
            actual = summary[model][name]
            if actual["absent"] or any(actual[k] != metrics[k] for k in actual if k != "absent"):
                raise ValueError(f"{model}/{name} inconsistent coverage or counts")
    report = json.dumps(
        {"data": data, "summaries": summary}, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    bends = root.name == "bends"
    page = PAGE.replace("__TITLE__", "Curved connections" if bends else "Three dresses, one print")
    other = ""
    if bends and (root.parent / "results.json").exists():
        other = '<a href="../index.html">Compare original scenes</a>'
    elif (root / "bends" / "results.json").exists():
        other = '<a href="bends/index.html">Stress test with curved connections</a>'
    (root / "index.html").write_text(page.replace("__OTHER__", other).replace("__REPORT__", report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing results.json and frames")
    build(parser.parse_args().root)
