"""Build the offline Scene Lab 66 transfer comparison from results.json."""

import argparse
import json
from pathlib import Path, PurePosixPath

METHODS = ("edge", "shift_edge")
FAMILIES = ("base", "curve", "asym", "decoy", "mixed")


def assignment(value, location):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or any(type(v) is not int or v not in (-1, 0, 1, 2) for v in value)
        or len({v for v in value if v >= 0}) != sum(v >= 0 for v in value)
    ):
        raise ValueError(f"{location}: expected three assignments in -1..2")


def validate(data):
    seeds, cases, models = data["seeds"], data["cases"], data["models"]
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct integers")
    if not cases or not models:
        raise ValueError("cases and models must be nonempty")
    for key, case in cases.items():
        for name in ("frame", "clear", "opaque"):
            path = PurePosixPath(case[name])
            if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in case[name]:
                raise ValueError(f"{key}.{name}: expected a relative path")
        if case["family"] not in FAMILIES:
            raise ValueError(f"{key}: unknown family")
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
        for seed, records in item["predictions"].items():
            if seed not in {str(s) for s in seeds}:
                raise ValueError(f"{model}: unknown seed {seed}")
            for key, methods in records.items():
                if key not in cases:
                    raise ValueError(f"{model}: unknown case {key}")
                for method in (*METHODS, "slots_edge", "slots_shift_edge"):
                    if method in methods:
                        assignment(methods[method], f"{model}/{seed}/{key}/{method}")


def summarize(data, prefix=""):
    """Count recorded predictions by family, pooling seeds without hiding gaps."""
    out = {}
    for model, item in data["models"].items():
        out[model] = {}
        for family in FAMILIES:
            cases = [(k, c) for k, c in data["cases"].items() if c["family"] == family]
            out[model][family] = {}
            for method in METHODS:
                counts = dict(
                    partial=0, partial_exact=0, lone_top=0, full=0, full_exact=0, absent=0
                )
                for seed in data["seeds"]:
                    records = item["predictions"].get(str(seed), {})
                    for key, case in cases:
                        pred = records.get(key, {}).get(prefix + method)
                        if pred is None:
                            counts["absent"] += 1
                            continue
                        truth = case["truth"]
                        if -1 in truth:
                            counts["partial"] += 1
                            counts["partial_exact"] += pred == truth
                            counts["lone_top"] += [v == -1 for v in pred] == [
                                v == -1 for v in truth
                            ]
                        else:
                            counts["full"] += 1
                            counts["full_exact"] += pred == truth
                out[model][family][method] = counts
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<link rel="icon" href="data:,">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene Lab 66 · Transfer</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f4ee;color:#203237;font:16px/1.5 -apple-system,BlinkMacSystemFont,sans-serif}
main{width:min(1160px,94vw);margin:24px auto 56px}header{border-bottom:1px solid #c4ceca;padding-bottom:12px}
.mark{font-size:13px;font-weight:750;letter-spacing:2px;text-transform:uppercase;color:#12675e}
.mark:before{content:"";display:inline-block;width:11px;height:11px;background:#c92b38;border-radius:50%;margin-right:9px}
h1,h2{font:500 clamp(32px,4vw,48px)/1.12 Georgia,serif;letter-spacing:-1px;margin:20px 0 10px}
h2{font-size:30px}h3{font-size:18px;margin:0 0 4px}p{color:#485d5f;margin:8px 0 15px;max-width:88ch}
.controls,.actions{display:flex;gap:10px;flex-wrap:wrap;align-items:end;margin:16px 0}
.control{display:flex;flex-direction:column;gap:3px;font-size:13px;font-weight:650;min-width:90px}
button,select{font:inherit;color:inherit;background:white;border:1px solid #b7c5bf;border-radius:8px;padding:8px 11px;max-width:100%}
button{cursor:pointer}button:disabled{opacity:.55;cursor:default}button[aria-pressed=true]{background:#155c55;color:white;border-color:#155c55}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #b86c17;outline-offset:2px}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.card{background:white;border:1px solid #c7d0cb;border-radius:15px;padding:14px;min-width:0}
.stage{position:relative;aspect-ratio:1;background:#e0e5df;border-radius:10px;overflow:hidden;margin-top:9px}
.stage img,.stage svg{position:absolute;inset:0;width:100%;height:100%}.stage svg{pointer-events:none}
.tag{font-size:12px;color:#12675e;letter-spacing:1.3px;text-transform:uppercase;font-weight:700}
.status{font-weight:650;font-size:14px;margin:8px 0}.good{color:#12675e}.bad{color:#a92532}.muted{color:#5c6c6b}
.toggle{display:flex;gap:7px;align-items:center;font-size:14px}.toggle input{accent-color:#155c55;width:18px;height:18px}
.legend{display:flex;gap:13px;flex-wrap:wrap;font-size:13px;color:#485d5f;margin:9px 0}
.line{display:inline-block;width:22px;border-top:3px solid #14776d;vertical-align:middle;margin-right:5px}
.truthline{border-top:3px dashed #ad5c12}
.readout,.summary{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
.readout th,.readout td,.summary th,.summary td{text-align:left;border-bottom:1px solid #dce2dd;padding:8px 5px}
.readout th,.summary th{font-size:12px;color:#485d5f}.table{overflow-x:auto}
section{border-top:1px solid #c4ceca;margin-top:28px;padding-top:2px}.selected{background:#e4efea}
a{color:#12675e;text-underline-offset:3px}footer{margin-top:22px;font-size:13px}
[hidden]{display:none!important}
@media(max-width:700px){main{margin-top:12px}.cards{grid-template-columns:1fr;gap:10px}.card{padding:10px}.control{flex:1 1 110px}.controls,.actions{gap:7px}}
</style></head><body><main>
<header><div class="mark">Scene Lab / 66</div></header>
<h1>Which skirt belongs to each top?</h1>
<p>Compare one pass with two passes on the same scene. T1–T3 are top anchors. S1–S3 are possible skirt anchors. A top may have no partner, and the number of links is unknown to the readout.</p>
<div class="controls">
<label class="control">Model<select id="model"></select></label>
<label class="control">Noise seed<select id="seed"></select></label>
<label class="control">Family<select id="family"></select></label>
<label class="control">Origin<select id="origin"></select></label>
<label class="control">Scene<select id="scene"></select></label>
<label class="control">Image view<select id="view">
<option value="frame">Observed</option><option value="clear">Clear reference</option><option value="opaque">Wide cover</option>
</select></label></div>
<div class="actions">
<label class="toggle"><input id="reveal" type="checkbox"> Show reference</label>
<label class="toggle"><input id="anchors" type="checkbox" checked> Show anchors</label>
<label class="toggle"><input id="slots" type="checkbox"> Use VAE skirt detection</label>
<button id="prev" type="button">Previous</button><button id="next" type="button">Next</button>
<button id="rescue" type="button">Next rescued</button><button id="broken" type="button">Next broken</button>
</div>
<p id="slotnote" hidden>Exploratory control. Both methods use the same lower anchor detections from the observed VAE and an empty background. Neither is given the loose top. The table below follows this setting.</p>
<p id="context" aria-live="polite"></p>
<div class="legend"><span><i class="line"></i>Prediction</span><span id="truthlegend" hidden><i class="line truthline"></i>Reference</span></div>
<div class="cards">
<article class="card"><div class="tag">A · One pass</div><h3>Observed edge</h3>
<div class="stage"><img id="imgA" alt="Scene for one pass"><svg id="svgA" viewBox="0 0 512 512" aria-hidden="true"></svg></div>
<div id="statusA" class="status"></div><div id="readA"></div></article>
<article class="card"><div class="tag">B · Two passes</div><h3>Observed and wide cover</h3>
<div class="stage"><img id="imgB" alt="Scene for two passes"><svg id="svgB" viewBox="0 0 512 512" aria-hidden="true"></svg></div>
<div id="statusB" class="status"></div><div id="readB"></div></article>
</div>
<p>Both predictions use the observed frame and the given anchors. The second pass also uses a wider cover of that frame and compares the scores. Changing the view leaves predictions unchanged. The readout was trained on the base family from the other cut and other seeds.</p>
<section><h2>Scores by family</h2>
<p>Scores pool the noise seeds for the selected model. Each cell is correct / recorded. Missing predictions are counted separately.</p>
<div class="table" id="summary"></div>
<p><small>Partial exact requires every link and the lone top to be correct. Lone top checks the unmatched top alone. Full exact requires all three links in the controls. Rescued and broken show where a second pass fixes or introduces a mistake.</small></p>
</section><footer><a href="results.json">Download measurements</a></footer>
</main><script>
const report=__REPORT__, data=report.data, summaries=report.summaries;
const $=id=>document.getElementById(id);
const familyNames={base:"Base",curve:"Curved connections",asym:"Asymmetric panel",decoy:"Distractor strips",mixed:"All three"};
const modelNames={qwen:"Qwen Image 2.1",ideo:"Ideogram 4.6 Dev"};
let model=Object.keys(data.models)[0], seed=String(data.seeds[0]), family="all", origin="all", scene=Object.keys(data.cases).find(k=>data.cases[k].family==="mixed")||Object.keys(data.cases)[0];
function el(tag,txt,cls){const n=document.createElement(tag);n.textContent=txt;if(cls)n.className=cls;return n}
function options(id,pairs,selected){$(id).replaceChildren(...pairs.map(([v,l])=>new Option(l,v,false,String(v)===String(selected))))}
function keys(){return Object.keys(data.cases).filter(k=>(family==="all"||data.cases[k].family===family)&&(origin==="all"||data.cases[k].origin===origin))}
function pred(k,m){return data.models[model].predictions[seed]?.[k]?.[$("slots").checked?"slots_"+m:m]}
function exact(k,m){const p=pred(k,m);return p? p.every((v,i)=>v===data.cases[k].truth[i]):null}
function label(v){return v===undefined?"Unavailable":v===-1?"No match":"S"+(v+1)}
function svg(id,tag,attrs,txt){const n=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(txt!==undefined)n.textContent=txt;$(id).append(n)}
function draw(id,c,p,truth){
  $(id).replaceChildren();
  function links(a,color,dash){a?.forEach((v,i)=>{if(v<0)return;const [x1,y1]=c.tops[i],[x2,y2]=c.skirts[v];
    const pos={x1,y1,x2,y2};if(dash==="none")svg(id,"line",{...pos,stroke:"white","stroke-width":6,opacity:.8});
    svg(id,"line",{...pos,stroke:color,"stroke-width":3,"stroke-dasharray":dash});})}
  links(p,"#14776d","none");if(truth)links(c.truth,"#ad5c12","8 5");
  if(!$("anchors").checked)return;
  for(const [pts,prefix] of [[c.tops,"T"],[c.skirts,"S"]])pts.forEach(([x,y],i)=>{
    svg(id,"circle",{cx:x,cy:y,r:5,fill:"white",stroke:"#203237","stroke-width":2});
    svg(id,"text",{x:Math.max(18,Math.min(494,x+15)),y:Math.max(15,Math.min(500,y-10)),fill:"white",stroke:"#203237","stroke-width":4,"paint-order":"stroke","font-size":16,"font-weight":700,"text-anchor":"middle"},prefix+(i+1));
  });
}
function card(s,c,m,truth){
  const p=pred(scene,m), path=c[$("view").value];
  $("img"+s).src="./"+path.split("/").map(encodeURIComponent).join("/");
  draw("svg"+s,c,p,truth);
  const ok=exact(scene,m), status=$("status"+s);
  status.className="status "+(truth&&ok!==null?(ok?"good":"bad"):"muted");
  status.textContent=!p?"No prediction recorded":truth?(ok?"All assignments correct":"Assignments differ"):"Prediction recorded";
  const table=el("table","","readout"), head=el("tr","");
  for(const t of ["Top","Prediction",...(truth?["Reference"]:[])])head.append(el("th",t));
  const hd=el("thead","");hd.append(head);table.append(hd);
  const body=el("tbody","");
  c.truth.forEach((t,i)=>{const r=el("tr","");r.append(el("td","T"+(i+1)));
    r.append(el("td",label(p?.[i]),truth&&p?(p[i]===t?"good":"bad"):""));
    if(truth)r.append(el("td",label(t)));body.append(r)});
  table.append(body);$("read"+s).replaceChildren(table);
}
function summary(){
  const table=el("table","","summary"), h=el("tr","");
  for(const t of ["Family","Pass","Partial exact","Lone top","Full exact","Missing"])h.append(el("th",t));
  const hd=el("thead","");hd.append(h);table.append(hd);const body=el("tbody",""), score=(a,b)=>b?a+" / "+b:"—";
  const rows=($("slots").checked?report.detected:summaries)[model];
  for(const f of Object.keys(rows))for(const [m,s] of Object.entries(rows[f])){
    const r=el("tr","",f===family?"selected":"");
    for(const v of [familyNames[f]||f,m==="edge"?"One":"Two",score(s.partial_exact,s.partial),score(s.lone_top,s.partial),score(s.full_exact,s.full),s.absent])r.append(el("td",v));
    body.append(r);
  }
  table.append(body);$("summary").replaceChildren(table);
}
function step(delta,kind){
  const list=keys(), start=list.indexOf(scene);
  for(let i=1;i<=list.length;i++){
    const k=list[(start+delta*i+list.length*2)%list.length], a=exact(k,"edge"), b=exact(k,"shift_edge");
    if(!kind||(kind==="rescue"?a===false&&b===true:a===true&&b===false)){scene=k;render();return}
  }
}
function render(){
  $("slots").disabled=!data.models[model].slot_control;
  if($("slots").disabled)$("slots").checked=false;
  $("slotnote").hidden=!$("slots").checked;
  options("model",Object.keys(data.models).map(k=>[k,modelNames[k]||k]),model);
  options("seed",data.seeds.map(s=>[s,String(s)]),seed);
  options("family",[["all","All families"],...Object.keys(summaries[model]).map(k=>[k,familyNames[k]||k])],family);
  const origins=[...new Set(Object.values(data.cases).filter(c=>family==="all"||c.family===family).map(c=>c.origin))].sort();
  if(origin!=="all"&&!origins.includes(origin))origin="all";
  options("origin",[["all","All origins"],...origins.map(k=>[k,k])],origin);
  const list=keys();if(!list.includes(scene))scene=list[0];
  options("scene",list.map(k=>[k,k]),scene);
  const c=data.cases[scene], truth=$("reveal").checked;
  $("context").textContent=(familyNames[c.family]||c.family)+" · "+scene+" · Layout "+c.layout+" · "+($("view").value==="clear"?"Clear reference shown":$("view").value==="opaque"?"Wide cover shown":"Observed frame shown");
  $("truthlegend").hidden=!truth;card("A",c,"edge",truth);card("B",c,"shift_edge",truth);
  $("prev").disabled=$("next").disabled=list.length<2;
  for(const kind of ["rescue","broken"]){
    const found=list.some(k=>kind==="rescue"?exact(k,"edge")===false&&exact(k,"shift_edge")===true:exact(k,"edge")===true&&exact(k,"shift_edge")===false);
    $(kind).disabled=!found;
  }
  summary();
}
$("model").onchange=e=>{model=e.target.value;render()};
$("seed").onchange=e=>{seed=e.target.value;render()};
$("family").onchange=e=>{family=e.target.value;render()};
$("origin").onchange=e=>{origin=e.target.value;render()};
$("scene").onchange=e=>{scene=e.target.value;render()};
for(const id of ["view","reveal","anchors","slots"])$(id).onchange=render;
$("prev").onclick=()=>step(-1);$("next").onclick=()=>step(1);
$("rescue").onclick=()=>step(1,"rescue");$("broken").onclick=()=>step(1,"broken");
render();
</script></body></html>"""


def build(root):
    data = json.loads((root / "results.json").read_text())
    validate(data)
    report = json.dumps(
        {"data": data, "summaries": summarize(data), "detected": summarize(data, "slots_")},
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    (root / "index.html").write_text(PAGE.replace("__REPORT__", report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="directory containing results.json and scene images")
    build(cli.parse_args().root)
