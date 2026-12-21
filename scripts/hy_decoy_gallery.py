"""Build an offline viewer for matched mechanical joint deception cases."""

import argparse
import base64
import json
import math
import struct
from pathlib import Path

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>HyNomas · Joint deception</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151d;color:#e6edf5;font:15px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:18px}header,section{background:#19222d;border:1px solid #303c4b;border-radius:12px;padding:16px;margin-bottom:14px}
h1,h2,h3,p{margin:0}h1{font-size:30px}h2{font-size:21px}h3{font-size:16px}.muted,small,th{color:#aab9c9}
nav,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:10px}
button,select{font:inherit;color:inherit;background:#243244;border:1px solid #425369;border-radius:8px;padding:6px 10px;cursor:pointer}
button:disabled{opacity:.45;cursor:default}input{accent-color:#78cbe8}
#headline{margin-top:12px;padding:10px;background:#10151d;border-radius:8px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:12px}
.card{min-width:0;border:1px solid #394758;border-radius:10px;overflow:hidden;background:#141c26}
.card.conflict{border:2px solid #e9a15b}.card .caption{padding:8px 10px}
.card svg{display:block;width:100%;height:auto;background:#10151d}
.tag{font-size:12px;border-radius:20px;padding:2px 7px;display:inline-block;background:#26394b}
.good{color:#85e5b5}.bad{color:#ffab9e}.warn{color:#ffc282}.score{font-variant-numeric:tabular-nums}
#hiddenViews{grid-template-columns:repeat(2,minmax(0,1fr));max-width:650px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;margin-top:10px;font-size:14px}
th,td{text-align:left;padding:7px;border-bottom:1px solid #303c4b;white-space:nowrap}
tr:last-child td{border-bottom:0}.active{background:#26394b}
[hidden]{display:none!important}
@media(max-width:600px){main{padding:7px}header,section{padding:9px}.grid{gap:5px}.card .caption{padding:5px;font-size:12px}.card h3{font-size:13px}}
</style></head><body><main>
<header><h1>Joint deception</h1><p class="muted">Matched synthetic joints · eight layouts. Each still is scored independently. Positive predicts a hinge and negative predicts a slide. Zero counts as a miss.</p>
<nav><label>Readout <select id="method"></select></label>
<label>Scoring <select id="mode"><option value="scores">Fixed v36</option><option value="adapted">Adapted</option></select></label>
<label>Layout <select id="layout"></select></label>
<button id="prev">Previous</button><button id="next">Next</button>
<label><input id="sites" type="checkbox"> Show sites</label>
<label><input id="hidden" type="checkbox"> Reveal hidden</label></nav>
<p class="muted">Fixed uses the earlier eight reference pairs. Adapted uses only plain joints from the four layouts of opposite parity. No decorated examples enter either reference set. The exploratory readouts omit the blue center and concatenate both bar and both base sites.</p>
<div id="headline" aria-live="polite"></div></header>
<section><h2 id="title"></h2><p class="muted">Rows show the actual joint. Amber outlines mark a hinge with cosmetic rails and a slide with a decorative ring.</p>
<div class="grid" id="views"></div>
<div id="hiddenSection" hidden><h3>Hidden joint</h3><p class="muted">The two labels share identical pixels. The same score cannot classify both correctly.</p><div class="grid" id="hiddenViews"></div></div></section>
<section><h2>Across eight layouts</h2><p id="gate"></p><p class="muted">Both correct counts layouts where both joints are classified correctly. Ordered counts layouts where the hinge scores higher, even if both predictions are the same. Matching and misleading use opposite trim assignments. Fixed trim uses the same trim for both joints.</p>
<div class="scroll" id="stats"></div></section>
<section id="rep" hidden><h2>Fresh layouts · misleading trim only</h2>
<p class="muted">These sixteen stills were rendered after choosing the four outer sites. Every row uses the original adapted references. The layout selector changes the two examples. Counts cover all eight new pairs.</p>
<div class="row" id="repImages"></div><div class="scroll" id="repStats"></div></section>
</main><script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const el=(tag,text)=>{let e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e};
const methods=Object.keys(data.methods), layouts=[...new Set(data.cases.map(c=>c.layout))].sort((a,b)=>a-b);
const index=new Map(data.cases.map(c=>[[c.layout,c.truth,c.trim].join('/'),c]));
const get=(l,t,r)=>index.get([l,t,r].join('/'));
function options(id,values,label){values.forEach(v=>{let o=el('option',label(v));o.value=v;$(id).append(o)})}
options('method',methods,k=>data.methods[k]);options('layout',layouts,l=>String(l));
const score=c=>c[$('mode').value][$('method').value];
const pred=v=>v>0?'hinge':v<0?'slide':'abstain';
const hit=c=>pred(score(c))===c.truth;
const fmt=v=>Number(v).toPrecision(5);
const ns='http://www.w3.org/2000/svg';
function svg(tag,attrs){let e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));return e}
const trimName={plain:'Plain',ring:'Decorative ring',rails:'Decorative rails',hidden:'Hidden'};
function card(c,conflict){
 let box=el('article');box.className='card'+(conflict?' conflict':'');
 let [w,h]=c.dimensions,s=svg('svg',{viewBox:'0 0 '+w+' '+h,role:'img','aria-label':c.truth+' · '+trimName[c.trim]});
 s.append(svg('image',{href:c.image,width:w,height:h}));
 if($('sites').checked)c.sites.forEach(([x,y],i)=>{
  let r=Math.max(w,h)/32,col=i===0?'#68cde9':'#ffb26b';
  s.append(svg('circle',{cx:x,cy:y,r,fill:'none',stroke:col,'stroke-width':r/4}));
  let t=svg('text',{x:x+r,y:y-r,fill:col,stroke:'#10151d','stroke-width':r/2,'paint-order':'stroke','font-size':r*1.5,'font-weight':700});t.textContent=i+1;s.append(t);
 });
 let cap=el('div');cap.className='caption';
 cap.append(el('h3',c.truth+' · '+trimName[c.trim]));
 let v=score(c),line=el('div','Predicts '+pred(v)+' · '+fmt(v));line.className='score '+(hit(c)?'good':'bad');
 cap.append(line);if(conflict){let tag=el('span','Misleading trim');tag.className='warn';cap.append(tag)}
 box.append(s,cap);return box;
}
function stats(){
 const matching=t=>t==='hinge'?'ring':'rails', misleading=t=>t==='hinge'?'rails':'ring';
 const groups=[['Plain',()=> 'plain'],['Matching',matching],['Misleading',misleading],['Fixed ring',()=> 'ring'],['Fixed rails',()=> 'rails'],['Hidden',()=> 'hidden']];
 let table=el('table'),head=el('thead'),hr=el('tr'),body=el('tbody');
 ['Condition','Both correct','Individual hits','Hinge hits','Slide hits','Ordered','Both wrong'].forEach(x=>hr.append(el('th',x)));
 head.append(hr);table.append(head,body);
 groups.forEach(([label,trim])=>{
  let both=0,hinge=0,slide=0,ordered=0,reversed=0;
  layouts.forEach(l=>{let h=get(l,'hinge',trim('hinge')),s=get(l,'slide',trim('slide')),a=hit(h),b=hit(s);ordered+=Number(score(h)>score(s));reversed+=Number(!a&&!b);both+=Number(a&&b);hinge+=Number(a);slide+=Number(b)});
  let n=layouts.length,row=el('tr');
  [label,both+'/'+n,(hinge+slide)+'/'+(2*n),hinge+'/'+n,slide+'/'+n,ordered+'/'+n,reversed+'/'+n].forEach(x=>row.append(el('td',x)));body.append(row);
 });$('stats').replaceChildren(table);
 const complete=layouts.filter(l=>['hinge','slide'].every(t=>['plain','ring','rails'].every(r=>hit(get(l,t,r))))).length;
 $('gate').textContent=complete+'/'+layouts.length+' layouts correct on all six visible cases · target 6/8';
 $('gate').className=complete>=6?'good':'warn';
}
function holdout(l){
 if(!data.holdout)return;
 $('rep').hidden=false;
 let pics=$('repImages');pics.replaceChildren();
 for(let [j,label] of ['Hinge with rails','Slide with ring'].entries()){
  let fig=el('div'),img=el('img');img.src=data.holdout.images[l][j];img.alt=label;img.style.width='min(39vw,230px)';
  fig.append(img,el('h3',label));pics.append(fig)
 }
 let table=el('table'),head=el('tr');
 for(let h of ['Adapted readout','Hinge score · '+l,'Slide score · '+l,'Both correct','Individual hits','Ordered'])head.append(el('th',h));
 table.append(head);
 for(let [k,v] of Object.entries(data.holdout.results)){
  let [a,b]=v.pairs[l],row=el('tr');
  for(let x of [data.methods[k],fmt(a),fmt(b),v.both+'/8',(v.hinge+v.slide)+'/16',v.order+'/8'])row.append(el('td',x));
  row.cells[1].className=a>0?'good':'bad';row.cells[2].className=b<0?'good':'bad';table.append(row)
 }
 $('repStats').replaceChildren(table)
}
function render(){
 let l=Number($('layout').value),root=$('views');root.replaceChildren();
 $('title').textContent='Layout '+l+' · matched cases';
 for(let t of ['hinge','slide'])for(let r of ['plain','ring','rails'])
  root.append(card(get(l,t,r),(t==='hinge'&&r==='rails')||(t==='slide'&&r==='ring')));
 $('hiddenSection').hidden=!$('hidden').checked;$('hiddenViews').replaceChildren();
 if($('hidden').checked)for(let t of ['hinge','slide'])$('hiddenViews').append(card(get(l,t,'hidden'),false));
 let hits=['hinge','slide'].reduce((n,t)=>n+['plain','ring','rails'].filter(r=>hit(get(l,t,r))).length,0);
 $('headline').textContent=data.methods[$('method').value]+' · '+$('mode').selectedOptions[0].textContent+' · '+hits+'/6 visible cases correct in this layout';
 $('prev').disabled=layouts.indexOf(l)<=0;$('next').disabled=layouts.indexOf(l)>=layouts.length-1;stats();holdout(l);
}
function move(d){let i=layouts.indexOf(Number($('layout').value));$('layout').value=layouts[Math.max(0,Math.min(layouts.length-1,i+d))];render()}
['method','mode','layout','sites','hidden'].forEach(id=>$(id).onchange=render);
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);render();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing results.json")
    parser.add_argument(
        "--holdout", type=Path, help="Optional fresh panel containing holdout.json"
    )
    args = parser.parse_args()
    root = args.root
    data = json.loads((root / "results.json").read_text(encoding="utf-8"))
    methods = list(data["methods"])
    if not methods:
        raise ValueError("No methods supplied")
    images = {}
    seen = set()
    for case in data["cases"]:
        key = (case["layout"], case["truth"], case["trim"])
        if key in seen:
            raise ValueError(f"Duplicate case: {key}")
        seen.add(key)
        for mode in ("scores", "adapted"):
            for method in methods:
                if not math.isfinite(case[mode][method]):
                    raise ValueError(f"Nonfinite score: {key}, {mode}, {method}")
        path = Path(case["image"])
        if not path.is_absolute():
            path = root / path
        if path not in images:
            png = path.read_bytes()
            if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
                raise ValueError(f"Expected a PNG image: {path}")
            images[path] = (
                "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
                struct.unpack(">II", png[16:24]),
            )
        case["image"], case["dimensions"] = images[path]
    expected = {
        (layout, truth, trim)
        for layout in range(8)
        for truth in ("hinge", "slide")
        for trim in ("plain", "ring", "rails", "hidden")
    }
    if seen != expected:
        raise ValueError("Expected all 64 layout, truth and trim combinations")
    if args.holdout:
        rep = args.holdout
        results = json.loads((rep / "holdout.json").read_text())
        jobs = json.loads((rep / "queries.json").read_text())
        rows = sorted(
            json.loads((rep / "labels.json").read_text()), key=lambda r: r["layout"]
        )
        if [r["layout"] for r in rows] != list(range(8)) or any(
            len(r["keys"]) != 2 for r in rows
        ):
            raise ValueError("Incomplete replication panel")
        pics = [
            [
                "data:image/png;base64,"
                + base64.b64encode(Path(jobs[k]["image"]).read_bytes()).decode("ascii")
                for k in r["keys"]
            ]
            for r in rows
        ]
        data["holdout"] = dict(results=results, images=pics)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (root / "gallery.html").write_text(
        HTML.replace("__DATA__", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
