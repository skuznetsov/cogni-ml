#!/usr/bin/env python3
"""Render a self-contained offline viewer for the rotation versus drag probe."""

import base64
import json
import math
import struct
import sys
from pathlib import Path

METRICS = ("attention", "ffn")
SCORES = (*METRICS, "attention_calibrated", "ffn_calibrated")


def vector(value, length):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"Expected a list of length {length}")
    result = [float(x) for x in value]
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Non-finite gallery value")
    return result


def axes(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Expected two input axes")
    result = []
    for axis in value:
        if not isinstance(axis, list) or len(axis) != 64:
            raise ValueError("Expected an 8 by 8 vector field")
        result.append([vector(v, 2) for v in axis])
    return result


def prepare(root):
    rows = json.loads((root / "gallery.json").read_text(encoding="utf-8"))["cases"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate gallery case")
    cases = []
    for c in rows:
        if c["answer"] not in (0, 1):
            raise ValueError("Expected answer 0 or 1")
        if len(c["points"]) != 2 or len(c["fields"]) != 2:
            raise ValueError("Expected two candidate supports")
        if len(c["keep"]) != 64 or any(type(v) is not bool for v in c["keep"]):
            raise ValueError("Expected a boolean mask of 64 cells")
        image = Path(c["image"]).read_bytes()
        if (
            len(image) < 24
            or image[:8] != b"\x89PNG\r\n\x1a\n"
            or struct.unpack(">II", image[16:24]) != (256, 256)
        ):
            raise ValueError("Expected a 256 by 256 PNG")
        profile = {}
        for m in METRICS:
            if len(c["profile"][m]) != 2:
                raise ValueError("Expected two candidate profiles")
            profile[m] = [vector(line, 54) for line in c["profile"][m]]
        cases.append(
            dict(
                id=str(c["id"]),
                group=str(c["group"]),
                pair=str(c["pair"]) if c["pair"] is not None else "",
                key=str(c["key"]),
                answer=c["answer"],
                image="data:image/png;base64,"
                + base64.b64encode(image).decode("ascii"),
                points=[vector(p, 2) for p in c["points"]],
                grab=vector(c["grab"], 2),
                keep=c["keep"],
                flow={m: axes(c["flow"][m]) for m in METRICS},
                fields=[axes(f) for f in c["fields"]],
                scores={m: vector(c["scores"][m], 2) for m in SCORES},
                translation={m: vector(c["translation"][m], 2) for m in METRICS},
                positive={
                    m: [vector(line, 2) for line in c["positive"][m]] for m in METRICS
                },
                profile=profile,
            )
        )
    return cases


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>HyNomas · Rotation and drag</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151d;color:#e6edf5;font:15px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:22px}header,section{background:#19222d;border:1px solid #303c4b;border-radius:14px;padding:18px;margin-bottom:14px}
h1,h2,h3,p{margin:0}h1{font-size:32px;letter-spacing:-1px}h2{font-size:22px}h3{font-size:16px}.muted,small{color:#aab9c9}.eyebrow{color:#80c9e9;font-size:11px;letter-spacing:1.5px;text-transform:uppercase;font-weight:700}
nav,.row,.legend{display:flex;align-items:center;gap:9px;flex-wrap:wrap}nav{margin-top:14px}button,select{font:inherit;color:inherit;background:#243244;border:1px solid #425369;border-radius:8px;padding:7px 11px;cursor:pointer}
button:disabled{opacity:.4;cursor:default}button[aria-pressed=true]{background:#294c60;border-color:#80c9e9}button:focus-visible,select:focus-visible{outline:2px solid #80c9e9;outline-offset:2px}
.views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:12px auto;max-width:760px}.view svg{display:block;width:100%;border-radius:8px;margin-top:5px;overflow:hidden;background:#10151d}
.legend{font-size:12px;color:#aab9c9;margin:10px 0}.swatch{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:5px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}
.controls{margin:10px 0}.control{display:flex;align-items:center;gap:5px;flex-wrap:wrap}.control strong{font-size:13px;color:#aab9c9;margin-right:4px}
table{border-collapse:collapse;width:100%;font-size:14px;margin-top:8px}td,th{text-align:left;padding:8px;border-bottom:1px solid #303c4b}th{color:#aab9c9;font-weight:600}.scroll{overflow-x:auto}.good{color:#85e5b5}.bad{color:#ffab9e}.badge{display:inline-block;border-radius:20px;background:#28384a;padding:3px 10px;font-size:12px;margin:5px 4px 5px 0}
#profile svg{width:100%;max-width:600px;display:block}details{margin-top:12px}summary{cursor:pointer;color:#aab9c9}.spacer{margin-top:12px}
@media(max-width:600px){main{padding:9px}header,section{padding:12px}.views{gap:8px}h1{font-size:26px}}
</style></head><body><main>
<header><div class="eyebrow">HyNomas / scene response</div><h1>Rotation versus drag</h1>
<p class="muted">Compare two possible supports for the same drag. A higher score means closer directional agreement. Compare both rotations with a simple translation.</p>
<nav aria-label="Case navigation"><select id="group" aria-label="Group"></select><select id="case" aria-label="Case"></select><button id="prev">← Previous</button><button id="next">Next →</button><button id="pair">Paired view</button></nav></header>
<section><div class="eyebrow">01 / visual comparison</div><h2 id="title">Source</h2><p id="context" class="muted"></p>
<div class="controls row"><div class="control"><strong>Feature</strong><button data-metric="attention">Attention</button><button data-metric="ffn">FFN</button></div>
<div class="control"><strong>Input drag</strong><button data-axis="0">X</button><button data-axis="1">Y</button></div>
<label class="control"><input type="checkbox" id="keep" checked> Show only scored cells</label></div>
<div class="legend"><span><i class="swatch" style="background:#5de0f0"></i>Estimated screen flow</span><span><i class="swatch" style="background:#ffb26b"></i>Candidate rotation field</span><span><i class="dot" style="background:#ec91ff"></i>Grab</span></div>
<div class="views"><div class="view"><h3>Candidate A</h3><svg id="view0" viewBox="0 0 256 256" role="img" aria-label="Flow and rotation field for candidate A"></svg></div><div class="view"><h3>Candidate B</h3><svg id="view1" viewBox="0 0 256 256" role="img" aria-label="Flow and rotation field for candidate B"></svg></div></div>
<p class="muted">Arrows compare ridge estimates of screen coordinates with candidate fields on the 8 × 8 grid. They are indicative only and do not show physical motion. Each arrow set has its own scale, shared between A and B, using the visible arrows. Ridge estimates exist only in the scored region. Outside it, only the candidate template is shown. A and B mark the candidate points.</p></section>
<section><div class="eyebrow">02 / decision</div><h2>Candidate scores</h2><p class="muted">Primary scores are mean signed cosines in high-dimensional feature space across both input axes. The arrow controls above do not change these scores. A larger value wins. Equal scores are a tie. Calibrated scores use the response to an imposed rotation as the reference. A winning rotation can still be weaker than translation.</p>
<div id="verdict"></div><div class="scroll" id="scores"></div>
<details><summary>Scores by block</summary><div id="profile"></div><p class="muted">Signed cosine by block for the selected feature. A is blue and B is orange.</p></details></section>
<section><div class="eyebrow">03 / positive control</div><h2>When the axis is known</h2>
<p class="muted">These tests impose a small rotation around each pin. They check whether we can read back its center. Either pin can be driven, regardless of the assigned support.</p>
<div id="positive" class="scroll"></div></section>
<section><div class="eyebrow">04 / overview</div><h2>Results by group</h2><p class="muted">A pair counts only when both views choose their respective label. Groups without complete pairs show individual views. For real video, the label is the less-moving point on screen.</p><div class="scroll" id="aggregate"></div></section>
</main><script id="data" type="application/json">__DATA__</script>
<script>
const cases=JSON.parse(document.getElementById("data").textContent);
const $=id=>document.getElementById(id), metrics=["attention","ffn"], names={attention:"Attention",ffn:"FFN",attention_calibrated:"Attention · calibrated",ffn_calibrated:"FFN · calibrated"};
const colors=["#6de1ff","#ffab70"], ns="http://www.w3.org/2000/svg";
function el(tag,attrs={},txt){let e=document.createElementNS(ns,tag);for(let [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(txt!==undefined)e.textContent=txt;return e}
function option(s,v,t){let e=document.createElement("option");e.value=v;e.textContent=t;s.append(e)}
function winner(v){return v[0]===v[1]?-1:v[0]>v[1]?0:1}
function label(i){return i<0?"Tie":i===0?"A":"B"}
function table(target,headers,rows){let t=document.createElement("table");[headers,...rows].forEach((r,i)=>{let tr=document.createElement("tr");r.forEach(v=>{let c=document.createElement(i?"td":"th");c.textContent=v;tr.append(c)});t.append(tr)});$(target).replaceChildren(t)}
const groups=[...new Set(cases.map(c=>c.group))];
let index=0,axis=1,metric="attention",visible=[];
function mate(c){return cases.findIndex(d=>d!==c&&c.pair&&d.group===c.group&&d.pair===c.pair)}
function selectGroup(){let g=$("group").value;visible=cases.map((_,i)=>i).filter(i=>g==="all"||cases[i].group===g);$("case").replaceChildren();visible.forEach(i=>option($("case"),i,cases[i].id));if(!visible.includes(index))index=visible[0]??0;render()}
function arrow(s,x,y,dx,dy,scale,color,width){let n=Math.hypot(dx,dy);if(n<1e-12)return;let ex=x+dx*scale,ey=y+dy*scale,ux=dx/n,uy=dy/n,h=Math.min(4,n*scale*.55);
 s.append(el("path",{d:`M ${x} ${y} L ${ex} ${ey} M ${ex-h*ux+h*.55*uy} ${ey-h*uy-h*.55*ux} L ${ex} ${ey} L ${ex-h*ux-h*.55*uy} ${ey-h*uy+h*.55*ux}`,fill:"none",stroke:color,"stroke-width":width,"stroke-linecap":"round","stroke-linejoin":"round"}))}
function view(c,k,flowScale,fieldScale){let s=$("view"+k);s.replaceChildren(el("image",{href:c.image,width:256,height:256}));
 let flow=c.flow[metric][axis], field=c.fields[k][axis];
 for(let i=0;i<64;i++){if($("keep").checked&&!c.keep[i])continue;let x=16+32*(i%8),y=16+32*Math.floor(i/8);
 arrow(s,x,y,...field[i],fieldScale,"#ffb26b",2.8);if(c.keep[i])arrow(s,x,y,...flow[i],flowScale,"#5de0f0",1.6)}
 c.points.forEach(([x,y],j)=>{s.append(el("circle",{cx:x,cy:y,r:6,fill:"none",stroke:colors[j],"stroke-width":2.5}),el("text",{x:Math.min(242,x+8),y:Math.max(12,y-7),fill:colors[j],stroke:"#10151d","stroke-width":3,"paint-order":"stroke","font-size":12,"font-weight":700},label(j)))});
 let [x,y]=c.grab;s.append(el("path",{d:`M ${x-6} ${y} h12 M ${x} ${y-6} v12`,stroke:"#ec91ff","stroke-width":2.5}))}
function profile(c){let holder=$("profile");let s=el("svg",{viewBox:"0 0 500 160",role:"img","aria-label":"Signed cosine across 54 blocks"});let lines=c.profile[metric],limit=Math.max(1e-12,...lines.flat().map(Math.abs)),x=i=>48+i*437/53,y=v=>75-60*v/limit;
 for(let v of [-limit,0,limit])s.append(el("line",{x1:48,x2:485,y1:y(v),y2:y(v),stroke:"#394d62"}),el("text",{x:43,y:y(v)+4,"text-anchor":"end",fill:"#aab9c9","font-size":11},v.toPrecision(3)));
 lines.forEach((line,k)=>s.append(el("polyline",{points:line.map((v,i)=>x(i)+","+y(v)).join(" "),fill:"none",stroke:colors[k],"stroke-width":2})));
 s.append(el("text",{x:48,y:153,fill:"#aab9c9","font-size":11},"Block 1"),el("text",{x:485,y:153,fill:"#aab9c9","font-size":11,"text-anchor":"end"},"54"));holder.replaceChildren(s)}
function render(){let c=cases[index];if(!c){$("title").textContent="No cases";return}$("case").value=index;$("title").textContent=c.id;
 $("context").textContent=c.group==="real"?"Real video · less-moving point: "+label(c.answer):"Group: "+c.group+" · assigned support: "+label(c.answer);
 let pos=visible.indexOf(index);$("prev").disabled=pos<=0;$("next").disabled=pos>=visible.length-1;$("pair").disabled=mate(c)<0;
 document.querySelectorAll("[data-axis]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.axis)===axis));document.querySelectorAll("[data-metric]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.metric===metric));
 let visibleField=f=>f.filter((_,i)=>!$("keep").checked||c.keep[i]),scale=sets=>{let max=Math.max(0,...sets.flat().map(v=>Math.hypot(...v)));return max?14/max:0};
 let flowScale=scale([c.flow[metric][axis].filter((_,i)=>c.keep[i])]),fieldScale=scale(c.fields.map(f=>visibleField(f[axis])));view(c,0,flowScale,fieldScale);view(c,1,flowScale,fieldScale);
 $("verdict").replaceChildren();metrics.forEach(m=>{let b=document.createElement("span");b.className="badge";b.textContent=names[m]+" → "+label(winner(c.scores[m]));$("verdict").append(b)});
 table("scores",["Score","A","B","Higher rotation","Translation"],Object.keys(names).map(m=>[names[m],...c.scores[m].map(v=>v.toFixed(5)),label(winner(c.scores[m])),c.translation[m.split("_")[0]][Number(m.endsWith("_calibrated"))].toFixed(5)]));
 table("positive",["Feature","Imposed axis","Match A","Match B","Recovered axis"],metrics.flatMap(m=>c.positive[m].map((row,i)=>[names[m],label(i),...row.map(v=>v.toFixed(5)),label(winner(row))])));
 profile(c)}
$("group").onchange=selectGroup;$("case").onchange=e=>{index=Number(e.target.value);render()};$("prev").onclick=()=>{index=visible[visible.indexOf(index)-1];render()};$("next").onclick=()=>{index=visible[visible.indexOf(index)+1];render()};$("pair").onclick=()=>{let j=mate(cases[index]);if(j>=0){index=j;render()}};
document.querySelectorAll("[data-axis]").forEach(b=>b.onclick=()=>{axis=Number(b.dataset.axis);render()});document.querySelectorAll("[data-metric]").forEach(b=>b.onclick=()=>{metric=b.dataset.metric;render()});$("keep").onchange=render;
function aggregate(){let ms=[...metrics,"attention_calibrated","ffn_calibrated"];table("aggregate",["Group","Views","Pairs",...ms.map(m=>names[m]+" · label matches")],groups.map(g=>{let rows=cases.filter(c=>c.group===g),p=new Map();rows.forEach(c=>{if(c.pair){if(!p.has(c.pair))p.set(c.pair,[]);p.get(c.pair).push(c)}});let pairs=[...p.values()].filter(a=>a.length===2&&a[0].answer!==a[1].answer);return [g,rows.length,pairs.length||"—",...ms.map(m=>pairs.length?pairs.filter(a=>a.every(c=>winner(c.scores[m])===c.answer)).length+" / "+pairs.length+" pairs":rows.filter(c=>winner(c.scores[m])===c.answer).length+" / "+rows.length+" views")] }))}
option($("group"),"all","All groups");groups.forEach(g=>option($("group"),g,g));aggregate();selectGroup();
</script></body></html>"""


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: hy_rotation_gallery.py ROOT")
    root = Path(sys.argv[1])
    data = json.dumps(prepare(root), ensure_ascii=True, allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    (root / "gallery.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    main()
