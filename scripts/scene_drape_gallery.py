"""Build a compact offline gallery for paired Scene Lab drape measurements."""

import argparse
import json
import math
from pathlib import Path, PurePosixPath

CONDITIONS = ("hidden", "sway", "independent", "roll", "both", "late")
METHODS = ("baseline", "augmented", "total", "centered", "common", "relative", "absolute")
MODELS = ("qwen", "ideo")

CONDITION_LABELS = {
    "hidden": "Hidden baseline",
    "sway": "Shared bend",
    "independent": "Independent drape",
    "roll": "Camera tilt",
    "both": "Drape + tilt",
    "late": "Late occlusion",
}
MODEL_LABELS = {"qwen": "Qwen Image 2.1", "ideo": "Ideogram"}
METHOD_LABELS = {
    "baseline": "v67 baseline",
    "augmented": "Augmented",
    "total": "Total",
    "centered": "Centered",
    "common": "Common",
    "relative": "Relative curvature",
    "absolute": "Absolute magnitude gate",
}


def loose_top(truth):
    """Return the zero-based loose top, or None for an all-attached assignment."""
    return truth.index(-1) if -1 in truth else None


def _case_error(key, message):
    return ValueError(f"{key}: {message}")


def eligible_pairs(design):
    """Return complete six-condition test pairs in their source order."""
    groups = {}
    for key, case in design["cases"].items():
        if case["split"] == "test":
            group = groups.setdefault(case["pair"], {})
            if case["condition"] in group:
                raise _case_error(key, "duplicate test pair condition")
            group[case["condition"]] = key
    return [
        {"id": name, "cases": group}
        for name, group in groups.items()
        if set(group) == set(CONDITIONS)
    ]


def validate(design, results):
    """Reject malformed paths, pairings and measurements before embedding them."""
    cases = design["cases"]
    images = design["images"]
    archived = design.get("archived", {})
    seeds = results["seeds"]
    models = results["models"]
    if not cases or not images or not seeds:
        raise ValueError("cases, images and seeds must be nonempty")
    if not isinstance(archived, dict):
        raise ValueError("archived images must be an object")
    if any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct integers")
    if not all(model in models for model in MODELS):
        raise ValueError("results must include qwen and ideo models")

    for image_id, digest in images.items():
        if (
            not isinstance(image_id, str)
            or not image_id
            or "/" in image_id
            or "\\" in image_id
            or image_id in (".", "..")
        ):
            raise ValueError(f"invalid image id {image_id!r}")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"{image_id}: expected a lowercase SHA-256 digest")

    known_images = set(images) | set(archived)
    grouped = {}
    for key, case in cases.items():
        if case.get("split") != "test":
            continue
        if not isinstance(case.get("pair"), str) or not case["pair"]:
            raise _case_error(key, "pair must be a nonempty string")
        if case.get("condition") not in CONDITIONS:
            raise _case_error(key, "invalid condition")
        if not isinstance(case.get("cut"), str) or not isinstance(case.get("background"), str):
            raise _case_error(key, "cut and background must be strings")
        frame = case.get("frame")
        if not isinstance(frame, str) or "\\" in frame:
            raise _case_error(key, "frame must be a relative image path")
        path = PurePosixPath(frame)
        if (
            path.is_absolute()
            or len(path.parts) != 2
            or path.parts[0] != "frames"
            or path.suffix != ".png"
            or path.stem not in known_images
        ):
            raise _case_error(key, "frame must reference frames/<known-image-id>.png")
        upper = case.get("upper")
        if (
            not isinstance(upper, str)
            or not upper
            or "/" in upper
            or "\\" in upper
            or upper in (".", "..")
            or upper not in known_images
        ):
            raise _case_error(key, "upper must reference a known image id")

        truth = case.get("truth")
        if (
            not isinstance(truth, list)
            or len(truth) != 3
            or any(type(value) is not int or value not in (-1, 0, 1, 2) for value in truth)
            or len(set(truth)) != 3
        ):
            raise _case_error(key, "expected three distinct assignments in -1..2")
        tops = case.get("tops")
        if (
            not isinstance(tops, list)
            or len(tops) != 3
            or any(
                not isinstance(point, list)
                or len(point) != 2
                or any(
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not 0 <= value <= 512
                    for value in point
                )
                for point in tops
            )
        ):
            raise _case_error(key, "expected three finite top centers in 512 × 512")
        if case["split"] == "test":
            group = grouped.setdefault(case["pair"], {})
            if case["condition"] in group:
                raise _case_error(key, "duplicate test pair condition")
            group[case["condition"]] = key

    if not grouped:
        raise ValueError("no test pairs")
    for name, pair in grouped.items():
        if set(pair) != set(CONDITIONS):
            raise ValueError(f"{name}: incomplete test pair")
        reference = cases[pair["hidden"]]
        for other_key in pair.values():
            other = cases[other_key]
            if any(reference[field] != other[field] for field in ("truth", "cut", "background")):
                raise ValueError(f"{name}: paired cases disagree")

    allowed_seeds = {str(seed) for seed in seeds} | {"clean"}
    for model in MODELS:
        predictions = models[model].get("predictions")
        if not isinstance(predictions, dict):
            raise ValueError(f"{model}: predictions must be an object")
        for seed, records in predictions.items():
            if seed not in allowed_seeds:
                raise ValueError(f"{model}: unknown seed {seed}")
            if not isinstance(records, dict):
                raise ValueError(f"{model}/{seed}: records must be an object")
            for key, methods in records.items():
                if key not in cases or cases[key]["split"] != "test":
                    raise ValueError(f"{model}: unknown or non-test case {key}")
                if not isinstance(methods, dict):
                    raise ValueError(f"{model}/{seed}/{key}: methods must be an object")
                for method, prediction in methods.items():
                    if method not in METHODS:
                        continue
                    if not isinstance(prediction, dict):
                        raise ValueError(f"{model}/{seed}/{key}/{method}: invalid record")
                    scores = prediction.get("scores")
                    best = prediction.get("best")
                    pred = prediction.get("pred")
                    if (
                        not isinstance(scores, list)
                        or len(scores) != 3
                        or any(
                            type(value) not in (int, float) or not math.isfinite(value)
                            for value in scores
                        )
                        or type(best) is not int
                        or best not in (0, 1, 2)
                        or type(pred) is not int
                        or pred not in (-1, 0, 1, 2)
                    ):
                        raise ValueError(f"{model}/{seed}/{key}/{method}: invalid prediction")


def summarize(design, results):
    """Count loose, complete, forced, abstained and missing test observations."""
    summary = {}
    for model in MODELS:
        predictions = results["models"][model]["predictions"]
        summary[model] = {}
        for seed in [*(str(value) for value in results["seeds"]), "clean"]:
            records = predictions.get(seed, {})
            summary[model][seed] = {}
            for method in METHODS:
                summary[model][seed][method] = {}
                for condition in CONDITIONS:
                    counts = {
                        "partial": 0,
                        "complete": 0,
                        "forced_correct": 0,
                        "readout_correct": 0,
                        "false_positive": 0,
                        "abstain": 0,
                        "missing": 0,
                    }
                    for pair in eligible_pairs(design):
                        key = pair["cases"][condition]
                        case = design["cases"][key]
                        target = loose_top(case["truth"])
                        counts["partial" if target is not None else "complete"] += 1
                        prediction = records.get(key, {}).get(method)
                        if prediction is None:
                            counts["missing"] += 1
                            continue
                        if target is not None:
                            counts["forced_correct"] += prediction["best"] == target
                            counts["readout_correct"] += prediction["pred"] == target
                        if prediction["pred"] == -1:
                            counts["abstain"] += 1
                        elif target is None:
                            counts["false_positive"] += 1
                    summary[model][seed][method][condition] = counts
    return summary


def test_design(design):
    """Keep training cases and their image metadata out of the gallery payload."""
    cases = {key: case for key, case in design["cases"].items() if case["split"] == "test"}
    image_ids = {
        image_id
        for case in cases.values()
        for image_id in (PurePosixPath(case["frame"]).stem, case["upper"])
    }
    filtered = {
        key: value for key, value in design.items() if key not in ("cases", "images", "archived")
    }
    filtered["cases"] = cases
    filtered["images"] = {
        image_id: digest for image_id, digest in design["images"].items() if image_id in image_ids
    }
    filtered["archived"] = {
        image_id: metadata
        for image_id, metadata in design.get("archived", {}).items()
        if image_id in image_ids
    }
    return filtered


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Scene Lab · Relative drape</title>
<style>
:root{color-scheme:light;--ink:#1f3134;--muted:#526366;--line:#cbd4d0;--green:#11665c;--red:#a62d3b;--amber:#8a5800}
*{box-sizing:border-box}body{margin:0;background:#f3f2ec;color:var(--ink);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{width:min(1200px,94vw);margin:22px auto 46px}header{border-bottom:1px solid var(--line);padding-bottom:16px}
.eyebrow,.condition-tag{font-size:11px;font-weight:750;letter-spacing:1.5px;text-transform:uppercase;color:var(--green)}
h1,h2{font:500 clamp(30px,4.2vw,47px)/1.1 Georgia,serif;letter-spacing:-.8px;margin:9px 0}
h2{font-size:28px}h3{font-size:17px;margin:2px 0 0}h4{font-size:14px;margin:0}
p{margin:7px 0 12px;color:var(--muted);max-width:100ch}
.controls{display:flex;align-items:end;flex-wrap:wrap;gap:9px;margin:16px 0 9px}
label{display:flex;flex-direction:column;gap:3px;font-size:12px;font-weight:700;color:var(--muted)}
button,select{font:inherit;color:var(--ink);background:#fff;border:1px solid #b9c6c0;border-radius:8px;padding:7px 9px;max-width:100%}
button{cursor:pointer}button:disabled{opacity:.5;cursor:default}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #c47721;outline-offset:2px}
.toggle{display:flex;flex-direction:row;align-items:center;gap:5px}.toggle input{accent-color:var(--green)}
#context{font-size:13px;margin:5px 0 11px}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.card{background:#fff;border:1px solid var(--line);border-radius:13px;padding:13px;min-width:0}
.card-head{display:flex;justify-content:space-between;align-items:start;gap:8px}
.truth{font-size:13px;font-weight:700;margin:4px 0;color:var(--green)}
.stage{position:relative;aspect-ratio:2;background:#dce3df;overflow:hidden;border-radius:8px;margin:9px 0}
.stage img{position:absolute;left:0;top:0;width:100%;height:auto;display:block}
.stage svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.readout{border-top:1px solid #e0e5e1;padding:9px 0 2px}
.model-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.model-name{font-size:13px;font-weight:760}
.method-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;margin-top:6px}
.method{border:1px solid #e0e5e1;border-radius:8px;padding:7px;min-width:0}
.method-title{display:flex;flex-wrap:wrap;justify-content:space-between;gap:5px;font-size:12px;font-weight:720}
.status{font-size:11px;font-weight:750}.correct{color:var(--green)}.wrong{color:var(--red)}.abstain{color:var(--amber)}.quiet{color:var(--muted)}
.predline{font-size:12px;margin-top:3px}.scores{display:flex;gap:4px;margin-top:6px}
.score{flex:1;background:#f1f3f0;border-radius:5px;padding:3px 4px;text-align:center;font-size:11px;font-variant-numeric:tabular-nums}
.score.best{background:#e1efea;color:#07584e;font-weight:750}
section.summary{border-top:1px solid var(--line);margin-top:22px;padding-top:13px}
.scroll{overflow:auto;border:1px solid var(--line);border-radius:9px;background:white}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:top;padding:7px 8px;border-bottom:1px solid #e0e5e1;white-space:nowrap}
th{background:#f6f7f4;color:var(--muted);font-size:11px;position:sticky;top:0}
tbody tr:last-child td{border-bottom:0}.foot{font-size:12px;margin-top:10px}
footer{font-size:12px;margin-top:17px;color:var(--muted)}
.cards.empty{display:none}
@media(max-width:760px){main{margin-top:12px}.cards{grid-template-columns:1fr}.card{padding:10px}.method-grid{gap:5px}}
</style>
</head>
<body><main>
<header>
<div class="eyebrow">Scene Lab / Local VAE</div>
<h1>Relative drape under change</h1>
<p>Compare the same three tops across paired conditions. Choose any two methods, starting with the v67 baseline and relative curvature. The baseline ranks its trained classifier score. Relative ranks the smallest magnitude of estimated signed attachment pull in pixels after subtracting estimated local drape. Absolute uses the same relative scores with a magnitude gate. All methods read 24 samples per projected anchor. Camera tilt is already part of the rendered scene. Each image is cropped to its first 256 rows so the reflected lower half stays out of view.</p>
</header>
<div class="controls">
<label>Noise run<select id="seed"></select></label>
<label>Condition A<select id="conditionA"></select></label>
<label>Condition B<select id="conditionB"></select></label>
<label>Method A<select id="methodA"></select></label>
<label>Method B<select id="methodB"></select></label>
<label>Test pair<select id="pair"></select></label>
<label class="toggle"><input type="checkbox" id="errors"> Errors only</label>
<button id="prev" type="button">Previous</button><button id="next" type="button">Next</button>
</div>
<p id="context" aria-live="polite"></p>
<div class="cards" id="cards">
<article class="card"><div class="card-head"><div><div class="condition-tag" id="tagA"></div><h3 id="titleA"></h3></div></div><div class="stage"><img id="imgA" alt=""><svg id="svgA" viewBox="0 0 512 256" aria-hidden="true"></svg></div><div class="truth" id="truthA"></div><div id="readA"></div></article>
<article class="card"><div class="card-head"><div><div class="condition-tag" id="tagB"></div><h3 id="titleB"></h3></div></div><div class="stage"><img id="imgB" alt=""><svg id="svgB" viewBox="0 0 512 256" aria-hidden="true"></svg></div><div class="truth" id="truthB"></div><div id="readB"></div></article>
</div>
<section class="summary" id="direction" hidden>
<div class="eyebrow">Paired intervention · waist detail</div>
<h2>Can the direction change while the edge stays put?</h2>
<p>These controls have all three tops attached. In the fixed-edge test, opposing drape cancels the pull at the panel edge. Only the shape above it changes. Estimates are signed pixels in garment coordinates.</p>
<div class="controls">
<label>Waist and layout<select id="waist"></select></label>
<label>Intervention<select id="swap"><option value="cancel">Fixed edge · ±8 px</option><option value="small">Fixed drape · ±3 px</option><option value="large">Fixed drape · ±14 px</option></select></label>
<label>Noise run for detail<select id="detailRun"></select></label>
</div>
<div class="cards" id="details"></div>
<p id="order" aria-live="polite"></p>
</section>
<section class="summary"><h2>Test summary</h2><p id="summaryNote" class="foot"></p><div class="scroll" id="summary"></div></section>
<footer>Scores are relative to the selected method and model. “Best” is the forced top. “Abstain” is shown exactly as recorded and is never relabeled as an all-attached prediction.</footer>
</main>
<script>
const report=__REPORT__, design=report.design, results=report.results, summaries=report.summaries;
const $=id=>document.getElementById(id);
const conditions=["hidden","sway","independent","roll","both","late"];
const conditionLabel={hidden:"Hidden baseline",sway:"Shared bend",independent:"Independent drape",roll:"Camera tilt",both:"Drape + tilt",late:"Late occlusion"};
const models=["qwen","ideo"], methods=["baseline","augmented","total","centered","common","relative","absolute"];
const modelLabel={qwen:"Qwen Image 2.1",ideo:"Ideogram"};
const methodLabel={baseline:"v67 baseline",augmented:"Augmented",total:"Total",centered:"Centered",common:"Common",relative:"Relative curvature",absolute:"Absolute magnitude gate"};
const seeds=[...results.seeds.map(String),"clean"], pairs=report.pairs;
let seed=seeds[0], conditionA="hidden", conditionB="both";
let methodA="baseline", methodB="relative";
let selected=(pairs.find(pair=>design.cases[pair.cases.hidden].truth.includes(-1))||pairs[0]||{}).id||"";
function pairRecord(id){return pairs.find(p=>p.id===id)}
function truthTop(c){const i=c.truth.indexOf(-1);return i<0?null:i}
function truthLabel(c){const i=truthTop(c);return i===null?"Truth · all tops attached":"Truth · T"+(i+1)+" is loose"}
function predLabel(p){return p.pred===-1?"Abstain":"T"+(p.pred+1)+" loose"}
function el(tag,text,cls){const node=document.createElement(tag);node.textContent=text;if(cls)node.className=cls;return node}
function prediction(model,method,key){return results.models[model].predictions[seed]?.[key]?.[method]||null}
function isError(pair,condition){
  const key=pair.cases[condition],c=design.cases[key],target=truthTop(c);
  for(const model of models)for(const method of [methodA,methodB]){
    const p=prediction(model,method,key);
    if(!p)return true;
    if(target===null){if(p.pred!==-1)return true}
    else if(p.best!==target||p.pred!==target)return true;
  }
  return false;
}
function visiblePairs(){
  return pairs.filter(pair=>!$("errors").checked||isError(pair,conditionA)||isError(pair,conditionB));
}
function renderScores(box,p){
  const row=el("div","","scores");
  p.scores.forEach((score,index)=>{
    const chip=el("div","T"+(index+1)+" · "+Number(score).toFixed(3),"score"+(index===p.best?" best":""));
    row.append(chip);
  });
  box.append(row);
}
function methodCard(model,method,key,c){
  const p=prediction(model,method,key), box=el("div","","method");
  const title=el("div",methodLabel[method],"method-title");
  if(!p){title.append(el("span","Missing","quiet"));box.append(title);return box}
  const target=truthTop(c);
  let statusText, statusClass;
  if(p.pred===-1){statusText="Abstain";statusClass="abstain"}
  else if(target===null){statusText="False loose flag";statusClass="wrong"}
  else if(p.pred===target){statusText="Correct";statusClass="correct"}
  else{statusText="Wrong";statusClass="wrong"}
  title.append(el("span",statusText,statusClass));
  box.append(title);
  box.append(el("div","Decision · "+predLabel(p),"predline "+statusClass));
  box.append(el("div","Best · T"+(p.best+1),"predline quiet"));
  renderScores(box,p);
  return box;
}
function renderCard(side,condition){
  const pair=pairRecord(selected), key=pair.cases[condition], c=design.cases[key];
  $("tag"+side).textContent="Condition "+side+" · "+condition.toUpperCase();
  $("title"+side).textContent=conditionLabel[condition];
  $("truth"+side).textContent=truthLabel(c);
  const frame=c.frame;
  $("img"+side).src="./"+frame.split("/").map(encodeURIComponent).join("/");
  $("img"+side).alt=conditionLabel[condition]+" scene, first 256 rows of 512";
  const svg=$("svg"+side);svg.replaceChildren();
  c.tops.forEach(([x,y],index)=>{
    if(y>256)return;
    const circle=document.createElementNS("http://www.w3.org/2000/svg","circle");
    circle.setAttribute("cx",x);circle.setAttribute("cy",y);circle.setAttribute("r","10");
    circle.setAttribute("fill","none");circle.setAttribute("stroke","#fff");circle.setAttribute("stroke-width","2");
    svg.append(circle);
    const label=document.createElementNS("http://www.w3.org/2000/svg","text");
    label.setAttribute("x",x);label.setAttribute("y",Math.max(13,y-13));label.setAttribute("text-anchor","middle");
    label.setAttribute("font-size","13");label.setAttribute("font-weight","750");label.setAttribute("fill","#fff");
    label.setAttribute("stroke","#203237");label.setAttribute("stroke-width","3");label.setAttribute("paint-order","stroke");
    label.textContent="T"+(index+1);svg.append(label);
  });
  const readout=$("read"+side);readout.replaceChildren();
  for(const model of models){
    const group=el("section","","readout");
    group.append(el("div",modelLabel[model],"model-name"));
    const methodsGrid=el("div","","method-grid");
    for(const method of [methodA,methodB])methodsGrid.append(methodCard(model,method,key,c));
    group.append(methodsGrid);readout.append(group);
  }
}
function renderSummary(){
  $("summaryNote").textContent="Selected run: "+seed+". Partial means truth has one loose top. Complete means no loose top. Forced and readout counts are correct / partial. False flags count a selected top on a complete scene. Abstain includes every recorded pred=-1. Missing is counted by method.";
  const table=el("table",""),head=el("thead",""),headRow=el("tr","");
  for(const name of ["Model","Method","Condition","Partial","Forced","Readout","Complete","False flags","Abstain","Missing"])headRow.append(el("th",name));
  head.append(headRow);table.append(head);
  const body=el("tbody","");
  for(const model of models)for(const method of methods)for(const condition of conditions){
    const c=summaries[model][seed][method][condition],row=el("tr","");
    const fields=[
      modelLabel[model],methodLabel[method],conditionLabel[condition],String(c.partial),
      c.forced_correct+" / "+c.partial,c.readout_correct+" / "+c.partial,String(c.complete),
      String(c.false_positive),String(c.abstain),String(c.missing)
    ];
    fields.forEach(value=>row.append(el("td",value)));body.append(row);
  }
  table.append(body);$("summary").replaceChildren(table);
}
function render(){
  const visible=visiblePairs();
  if(!visible.some(pair=>pair.id===selected))selected=visible.length?visible[0].id:"";
  $("pair").replaceChildren(...visible.map(pair=>new Option(pair.id,pair.id,false,pair.id===selected)));
  $("pair").disabled=!visible.length;
  $("prev").disabled=$("next").disabled=visible.length<2;
  $("cards").classList.toggle("empty",!visible.length);
  if(visible.length){
    $("context").textContent=selected+" · "+design.cases[pairRecord(selected).cases[conditionA]].cut+" · "+design.cases[pairRecord(selected).cases[conditionA]].background;
    renderCard("A",conditionA);renderCard("B",conditionB);
  }else $("context").textContent="No pair matches these conditions and the error filter.";
  renderSummary();
}
function renderDirection(){
  const run=$("detailRun").value, pair=$("waist").value+"-"+$("swap").value;
  const grid=$("details"), estimates={qwen:[],ideo:[]};
  grid.replaceChildren();
  for(const suffix of ["-neg","-pos"]){
    const id=pair+suffix, c=report.controls[id], [x,y]=c.tops[c.index];
    const box=el("article","","card"), clip=el("div","","stage");
    const img=document.createElement("img");
    img.src="challenge/frames/"+encodeURIComponent(id)+".png";
    img.alt="Waist close-up with signed displacement "+c.signed+" px";
    img.style.width="400%";
    img.style.left=(64-x)*100/128+"%";
    img.style.top=(16-y)*100/64+"%";
    clip.append(img);
    box.append(el("div",(c.signed<0?"Left":"Right")+" pull · "+c.signed+" px","condition-tag"),clip);
    for(const m of models){
      const [total,drape]=results.models[m].reversals[run][id][c.index], value=total-drape;
      estimates[m].push(value);
      const sign=value*c.signed>0?"correct sign":"missed sign";
      box.append(el("div",modelLabel[m]+" · "+value.toFixed(2)+" px · "+sign,value*c.signed>0?"correct":"wrong"));
    }
    grid.append(box);
  }
  $("order").textContent=models.map(m=>{
    const [a,b]=estimates[m];
    return modelLabel[m]+(b>a?" orders the pair correctly":" misses the pair order");
  }).join(". ")+". A correct order can still leave both estimates on the same side of zero.";
}
if(report.controls){
  $("direction").hidden=false;
  for(const c of Object.values(report.controls)){
    if(c.mode==="cancel" && c.signed>0){
      const source=design.cases[c.source];
      $("waist").add(new Option(source.cut+" · "+source.background+" · T"+(c.index+1),c.pair.slice(0,-c.mode.length-1)));
    }
  }
  $("detailRun").replaceChildren(...seeds.map(s=>new Option(s,s)));
  for(const id of ["waist","swap","detailRun"])$(id).onchange=renderDirection;
  renderDirection();
}
function step(delta){
  const visible=visiblePairs();if(!visible.length)return;
  let index=visible.findIndex(pair=>pair.id===selected);
  index=(index+delta+visible.length)%visible.length;selected=visible[index].id;render();
}
function fillConditions(id,selectedCondition){
  $(id).replaceChildren(...conditions.map(condition=>new Option(conditionLabel[condition],condition,false,condition===selectedCondition)));
}
function fillMethods(id,selectedMethod){
  $(id).replaceChildren(...methods.map(method=>new Option(methodLabel[method],method,false,method===selectedMethod)));
}
$("seed").replaceChildren(...seeds.map(value=>new Option(value,value,false,value===seed)));
fillConditions("conditionA",conditionA);fillConditions("conditionB",conditionB);
fillMethods("methodA",methodA);fillMethods("methodB",methodB);
$("conditionA").onchange=event=>{conditionA=event.target.value;render()};
$("conditionB").onchange=event=>{conditionB=event.target.value;render()};
$("methodA").onchange=event=>{methodA=event.target.value;render()};
$("methodB").onchange=event=>{methodB=event.target.value;render()};
$("seed").onchange=event=>{seed=event.target.value;render()};
$("pair").onchange=event=>{selected=event.target.value;render()};
$("errors").onchange=render;$("prev").onclick=()=>step(-1);$("next").onclick=()=>step(1);
render();
</script></body></html>"""


def build(root):
    design = json.loads((root / "design.json").read_text())
    results = json.loads((root / "results.json").read_text())
    validate(design, results)
    controls = None
    if "reversals" in results["models"]["qwen"]:
        from scene_drape_probe import validate_challenge

        extra = json.loads((root / "challenge" / "design.json").read_text())
        validate_challenge(extra, design["cases"])
        controls = extra["cases"]
        for model in MODELS:
            for seed in [*map(str, results["seeds"]), "clean"]:
                if results["models"][model]["reversals"][seed].keys() != controls.keys():
                    raise ValueError("Incomplete reversal measurements")
    report = json.dumps(
        dict(
            design=test_design(design),
            controls=controls,
            results=results,
            summaries=summarize(design, results),
            pairs=eligible_pairs(design),
        ),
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
