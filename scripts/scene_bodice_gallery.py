"""Build an offline gallery for paired Scene Lab bodice measurements."""

import argparse
import json
import math
from pathlib import Path, PurePosixPath

VIEWS = ("full", "upper", "far")
CONDITIONS = ("hidden", "visible", "sway", "late")


def target(truth):
    """Return the loose top index, or -1 when every top is attached."""
    return truth.index(-1) if -1 in truth else -1


def validate(design, results):
    cases = design["cases"]
    seeds = results["seeds"]
    if not cases or not results["models"] or not seeds:
        raise ValueError("cases, models and seeds must be nonempty")
    if any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct integers")
    pairs = {}
    for key, case in cases.items():
        path = PurePosixPath(case["frame"])
        if path.is_absolute() or not path.parts or ".." in path.parts or "\\" in case["frame"]:
            raise ValueError(f"{key}: frame must be a relative path")
        upper = case["upper"]
        if (
            not isinstance(upper, str)
            or not upper
            or "/" in upper
            or "\\" in upper
            or upper in (".", "..")
        ):
            raise ValueError(f"{key}: invalid upper image id")
        truth = case["truth"]
        if (
            not isinstance(truth, list)
            or len(truth) != 3
            or any(type(v) is not int or v not in (-1, 0, 1, 2) for v in truth)
            or len(set(truth)) != 3
        ):
            raise ValueError(f"{key}: expected three distinct assignments in -1..2")
        tops = case["tops"]
        if (
            not isinstance(tops, list)
            or len(tops) != 3
            or any(
                not isinstance(p, list)
                or len(p) != 2
                or any(type(v) not in (int, float) or not 0 <= v <= 512 for v in p)
                for p in tops
            )
        ):
            raise ValueError(f"{key}: expected three top points in 512 × 512")
        if case["split"] not in ("train", "test") or case["condition"] not in CONDITIONS:
            raise ValueError(f"{key}: invalid split or condition")
        if case["split"] == "test":
            pair = pairs.setdefault(case["pair"], {})
            if case["condition"] in pair:
                raise ValueError(f"{key}: duplicate pair condition")
            pair[case["condition"]] = key
    for name, pair in pairs.items():
        if set(pair) != set(CONDITIONS):
            raise ValueError(f"{name}: incomplete test pair")
        a = cases[pair["hidden"]]
        for other in pair.values():
            if any(a[k] != cases[other][k] for k in ("truth", "tops", "cut", "background")):
                raise ValueError(f"{name}: paired cases disagree")
    if not pairs:
        raise ValueError("no test pairs")
    allowed_seeds = {str(s) for s in seeds} | {"clean"}
    for model, item in results["models"].items():
        for seed, records in item["predictions"].items():
            if seed not in allowed_seeds:
                raise ValueError(f"{model}: unknown seed {seed}")
            for key, views in records.items():
                if key not in cases or cases[key]["split"] != "test":
                    raise ValueError(f"{model}: unknown or non-test case {key}")
                for view, p in views.items():
                    if view not in VIEWS:
                        raise ValueError(f"{model}: unknown view {view}")
                    scores = p["scores"]
                    if (
                        not isinstance(scores, list)
                        or len(scores) != 3
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores)
                        or type(p["pred"]) is not int
                        or p["pred"] not in (-1, 0, 1, 2)
                        or type(p["best"]) is not int
                        or p["best"] not in (0, 1, 2)
                    ):
                        raise ValueError(f"{model}/{seed}/{key}/{view}: invalid prediction")


def summarize(design, results):
    """Keep counts by model, seed, input view and visibility condition."""
    summary = {}
    for model, item in results["models"].items():
        summary[model] = {}
        for seed in [*(str(s) for s in results["seeds"]), "clean"]:
            summary[model][seed] = {}
            records = item["predictions"].get(seed, {})
            for view in VIEWS:
                summary[model][seed][view] = {}
                for condition in CONDITIONS:
                    counts = dict(
                        forced=0, loose=0, rejected=0, attached=0, complete=0, recorded=0, missing=0
                    )
                    for key, case in design["cases"].items():
                        if case["split"] != "test" or case["condition"] != condition:
                            continue
                        p = records.get(key, {}).get(view)
                        if p is None:
                            counts["missing"] += 1
                            continue
                        t = target(case["truth"])
                        counts["recorded"] += 1
                        counts["complete"] += p["pred"] == t
                        if t == -1:
                            counts["attached"] += 1
                            counts["rejected"] += p["pred"] == -1
                        else:
                            counts["loose"] += 1
                            counts["forced"] += p["best"] == t
                    summary[model][seed][view][condition] = counts
    return summary


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Scene Lab · Bodice ownership</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f4ee;color:#203237;font:16px/1.5 -apple-system,BlinkMacSystemFont,sans-serif}
main{width:min(1180px,94vw);margin:24px auto 50px}header,section{border-bottom:1px solid #c4ceca;padding-bottom:14px}
.mark,.tag{font-size:12px;font-weight:750;letter-spacing:1.6px;text-transform:uppercase;color:#12675e}
h1,h2{font:500 clamp(30px,4vw,46px)/1.12 Georgia,serif;letter-spacing:-1px;margin:15px 0 9px}h2{font-size:30px}h3{margin:2px 0;font-size:18px}
p{color:#485d5f;margin:7px 0 13px;max-width:95ch}.controls{display:flex;gap:10px;align-items:end;flex-wrap:wrap;margin:16px 0}
label{font-size:13px;font-weight:650;display:flex;flex-direction:column;gap:3px}button,select{font:inherit;color:inherit;background:white;border:1px solid #b7c5bf;border-radius:8px;padding:8px 10px;max-width:100%}button{cursor:pointer}button:disabled{opacity:.5;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #b86c17;outline-offset:2px}.toggle{flex-direction:row;align-items:center;gap:5px}.toggle input{accent-color:#155c55}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px;margin:12px 0}.card{background:white;border:1px solid #c7d0cb;border-radius:14px;padding:14px;min-width:0}
.stage{position:relative;aspect-ratio:1;background:#e0e5df;overflow:hidden;border-radius:9px;margin:8px 0}.stage img,.stage svg{position:absolute;inset:0;width:100%;height:100%}.stage svg{pointer-events:none}
table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:7px 5px;border-bottom:1px solid #dce2dd}th{color:#485d5f;font-size:12px}.scroll{overflow:auto}.good{color:#12675e}.bad{color:#a92532}.muted{color:#5c6c6b}.model{margin:12px 0}.model p{margin:3px 0}.summary{margin:16px 0}.summary section{border:0}footer{margin-top:20px;font-size:13px}a{color:#12675e}
.cropped .stage{aspect-ratio:2}.cropped .stage img,.cropped .stage svg{height:200%}@media(max-width:700px){.cards{grid-template-columns:1fr}.card{padding:10px}main{margin-top:12px}}
</style></head><body><main>
<header><div class="mark">Scene Lab / Bodice probe</div><h1>Which top is loose?</h1>
<p>Compare paired observations of the same ownership assignment. The first panel shows the original hidden seam. Compare it with a visible gap, a sideways bend or a fully hidden route. Some scenes have all three tops attached.</p></header>
<div class="controls">
<label>Noise seed<select id="seed"></select></label>
<label>Input view<select id="view"><option value="full">Full scene</option><option value="upper">Upper only</option><option value="far">Upper, far from edge</option></select></label>
<label>Compare with<select id="comparison"><option value="visible">Visible gap</option><option value="sway">8 px sideways bend</option><option value="late">Fully hidden route</option></select></label>
<label>Scene<select id="pair"></select></label>
<label class="toggle"><input type="checkbox" id="errors"> Errors only</label>
<button id="prev" type="button">Previous</button><button id="next" type="button">Next</button>
</div>
<p id="context" aria-live="polite"></p>
<div class="cards">
<article class="card"><div class="tag">A · Hidden</div><h3>Only the bend is visible</h3><div class="stage"><img id="imgHidden" alt="Hidden condition"><svg id="svgHidden" viewBox="0 0 512 512" aria-hidden="true"></svg></div><div id="readHidden"></div></article>
<article class="card"><div class="tag" id="tag">B · Visible</div><h3 id="subtitle">Gap above the panel</h3><div class="stage"><img id="imgVisible" alt="Visible condition"><svg id="svgVisible" viewBox="0 0 512 512" aria-hidden="true"></svg></div><div id="readVisible"></div></article>
</div>
<section><h2>Measurement guide</h2><p>Each dashed box covers 24 packed VAE tokens. No blank background is needed. Upper-only views use a reflected copy of the top 256 rows in place of the skirts. Only the original half is shown. The far probe reads the higher windows. A larger score favors a loose top. The detector can answer “all attached” if the two best scores are too close.</p>
<p>The probe learned from halter and puff styles on wood and knit. Wrap and boat styles on brick and tile were held out. The missing skirt position varies independently of the loose top. The 8 px bend affects all three waists equally. Switch to the visible gap or late bend to enable the full scene. When every bend is behind the panel, three different answers share exactly the same image.</p></section>
<section><h2>Test results</h2><p>For the selected seed and view, forced choice always selects one top. Detection allows an all-attached answer. The last column counts correct all-attached decisions on complete scenes. The error filter changes only the scene list.</p><div class="scroll" id="summary"></div></section>
<footer><a href="results.json">Measurements</a> · <a href="design.json">Scene design</a></footer>
</main><script>
const report=__REPORT__, design=report.design, results=report.results, sums=report.summaries;
const $=id=>document.getElementById(id), conditions=["hidden","visible"], models=Object.keys(results.models);
const seeds=[...results.seeds.map(String),"clean"];
const pairs={};for(const [k,c] of Object.entries(design.cases))if(c.split==="test")(pairs[c.pair]??={})[c.condition]=k;
let seed=seeds[0], view="full", selected=Object.keys(pairs).find(k=>truth(design.cases[pairs[k].hidden])>=0);
// Open on a measured joint failure if the first seed contains one.
const example=Object.keys(pairs).find(pair=>{
  const p=pairs[pair], actual=truth(design.cases[p.hidden]);
  const wrong=models.map(m=>results.models[m].predictions[seed]?.[p.sway]?.upper?.pred);
  return actual>=0 && wrong[0]>=0 && wrong[0]!==actual && wrong.every(i=>i===wrong[0]) &&
    models.every(m=>["hidden","visible"].every(v=>results.models[m].predictions[seed]?.[p[v]]?.upper?.pred===actual));
});
if(example){selected=example;$("comparison").value="sway";view=$("view").value="upper"}
const headings={visible:"Gap above the panel",sway:"All three waists bend 8 px",late:"All bends behind the panel"};
const modelName={qwen:"Qwen Image 2.1",ideo:"Ideogram 4.6 Dev"};
function el(tag,txt,cls){const n=document.createElement(tag);n.textContent=txt;if(cls)n.className=cls;return n}
function pred(model,key){return results.models[model].predictions[seed]?.[key]?.[view]}
function truth(c){return c.truth.indexOf(-1)}
function label(n){return n===-1?"All attached":"T"+(n+1)}
function keys(){return Object.keys(pairs).filter(pair=>!$("errors").checked||conditions.some(c=>models.some(m=>{const k=pairs[pair][c],p=pred(m,k);return p&&p.pred!==truth(design.cases[k])})))}
function image(id,path){$(id).src="./"+path.split("/").map(encodeURIComponent).join("/")}
function anchors(id,c){const svg=$(id);svg.replaceChildren();c.tops.forEach(([x,y],i)=>{
  const r=document.createElementNS("http://www.w3.org/2000/svg","rect"), y0=view==="far"?64:128;
  for(const [a,b] of Object.entries({x:x-48,y:y0,width:96,height:64,stroke:"#fff",fill:"none","stroke-dasharray":"5 4","stroke-width":1.4}))r.setAttribute(a,b);
  svg.append(r);
  const n=document.createElementNS("http://www.w3.org/2000/svg","text");n.setAttribute("x",Math.max(15,Math.min(497,x)));n.setAttribute("y",y0-8);n.setAttribute("text-anchor","middle");n.setAttribute("font-size","17");n.setAttribute("font-weight","700");n.setAttribute("fill","white");n.setAttribute("stroke","#203237");n.setAttribute("stroke-width","4");n.setAttribute("paint-order","stroke");n.textContent="T"+(i+1);svg.append(n)})}
function card(condition){const suffix=condition==="hidden"?"Hidden":"Visible",k=pairs[selected][condition],c=design.cases[k];
  image("img"+suffix,view==="full"?c.frame:c.frame.replace(/[^/]+$/,c.upper+".png"));anchors("svg"+suffix,c);
  const box=$("read"+suffix);box.replaceChildren(el("p","Reference · "+label(truth(c))));
  if(condition!=="hidden"){$("tag").textContent="B · "+condition;$("subtitle").textContent=truth(c)===-1&&condition==="visible"?"All three tops attached":headings[condition]}
  for(const m of models){const p=pred(m,k), section=el("div","","model");section.append(el("h3",modelName[m]||m));
    if(!p){section.append(el("p","No measurement","muted"));box.append(section);continue}
    section.append(el("p","Decision · "+label(p.pred)+(truth(c)<0?"":" / Forced · "+label(p.best)),p.pred===truth(c)?"good":"bad"));
    section.append(el("p",p.scores.map((s,i)=>"T"+(i+1)+": "+s.toFixed(3)).join(" · "),"muted"));box.append(section)}
}
function summary(){const table=el("table",""), head=el("tr","");for(const t of ["Model","Condition","Forced choice","Loose detected","All attached"])head.append(el("th",t));
  const h=el("thead","");h.append(head);table.append(h);const body=el("tbody","");
  for(const m of models)for(const c of conditions){const s=sums[m][seed][view][c],r=el("tr","");
    for(const v of [modelName[m]||m,c,s.forced+" / "+s.loose,(s.complete-s.rejected)+" / "+s.loose,s.rejected+" / "+s.attached])r.append(el("td",v));body.append(r)}
  table.append(body);$("summary").replaceChildren(table)}
function render(){
  conditions[1]=$("comparison").value;
  $("view").querySelector('option[value="full"]').disabled=conditions[1]==="sway";
  if(conditions[1]==="sway" && view==="full")view=$("view").value="upper";
  document.querySelector(".cards").classList.toggle("cropped",view!=="full");
  const list=keys();if(!list.includes(selected))selected=list[0];
  $("pair").replaceChildren(...list.map(k=>new Option(k,k,false,k===selected)));
  $("pair").disabled=!list.length;$("prev").disabled=$("next").disabled=list.length<2;
  for(const s of ["Hidden","Visible"])$("read"+s).hidden=$("img"+s).parentElement.hidden=!list.length;
  if(list.length){const c=design.cases[pairs[selected].hidden];$("context").textContent=c.cut+" · "+c.background+" · "+selected;card("hidden");card(conditions[1])}
  else $("context").textContent="No pairs match this filter.";
  summary()}
function step(d){const list=keys();if(!list.length)return;selected=list[(list.indexOf(selected)+d+list.length)%list.length];render()}
$("seed").replaceChildren(...seeds.map(s=>new Option(s,s)));
$("seed").onchange=e=>{seed=e.target.value;render()};$("view").onchange=e=>{view=e.target.value;render()};
$("comparison").onchange=render;$("pair").onchange=e=>{selected=e.target.value;render()};$("errors").onchange=render;
$("prev").onclick=()=>step(-1);$("next").onclick=()=>step(1);render();
</script></body></html>"""


def build(root):
    design = json.loads((root / "design.json").read_text())
    results = json.loads((root / "results.json").read_text())
    for group in ("late", "sway"):
        folder = root / group / "design.json"
        if folder.exists():
            for k, case in json.loads(folder.read_text())["cases"].items():
                case["frame"] = group + "/" + case["frame"]
                design["cases"][k] = case
    validate(design, results)
    report = json.dumps(
        dict(design=design, results=results, summaries=summarize(design, results)),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    (root / "index.html").write_text(PAGE.replace("__REPORT__", report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="directory with design.json, results.json and frames"
    )
    build(parser.parse_args().root)
