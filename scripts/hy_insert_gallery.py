"""Build a self-contained offline gallery for matched HyNomas insert pairs."""

import argparse
import base64
import json
import struct
from pathlib import Path

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>HyNomas joint interventions</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151d;color:#e6edf5;font:15px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:18px}section,header{background:#19222d;border:1px solid #303c4b;border-radius:12px;padding:16px;margin-bottom:14px}
h1,h2,h3,p{margin:0}h1{font-size:30px}h2{font-size:21px}h3{font-size:16px}.muted,small,th{color:#aab9c9}
nav,.row{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-top:10px}
button,select{font:inherit;color:inherit;background:#243244;border:1px solid #425369;border-radius:8px;padding:6px 10px;cursor:pointer;max-width:100%}
button:disabled{opacity:.5;cursor:default}.views{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
svg{display:block;width:100%;background:#10151d;border-radius:8px}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}td,th{text-align:left;padding:6px;border-bottom:1px solid #303c4b;white-space:nowrap}
.good{color:#85e5b5}.bad{color:#ffab9e}.selected{background:#26394b}tbody tr[data-method]{cursor:pointer}
#headline{margin:10px 0 0;padding:10px;background:#10151d;border-radius:8px}
#scores tbody tr:hover{background:#314558}h3{margin-top:10px}
#views svg{max-width:400px}#views>div{justify-items:center}
@media(max-width:550px){main{padding:7px}section,header{padding:9px}.views{gap:5px}}
</style></head><body><main>
<header><h1>HyNomas joint interventions</h1>
<p class="muted">Eight held-out layouts with interchangeable joints. Each image is scored independently using eight reference pairs. Positive predicts a hinge, negative predicts a slide, and zero is a miss.</p>
<nav><label>Group <select id="group"></select></label><label>Layout <select id="layout"></select></label>
<button id="prev">Previous layout</button><button id="next">Next layout</button>
<label><input type="checkbox" id="points" checked> Show five sites</label></nav><div id="headline" aria-live="polite"></div></header>
<section><h2 id="title"></h2><p class="muted" id="note"></p><div class="views" id="views"></div>
<p class="muted">1 · center &nbsp; 2–3 · moving bar &nbsp; 4–5 · fixed base. The model receives a single still. Sites are supplied for measurement.</p>
<h3>Scores for this pair</h3><p class="muted">Select a row to highlight its readout. Both correct requires the hinge score above zero and the slide score below zero. Ordering alone requires the hinge score to exceed the slide score.</p>
<div class="scroll" id="scores"></div>
<h3>Signed intervention by block</h3><p class="muted">Each bar shows hinge minus slide for one block with its own reference scale. Hover for values. The overall decision uses a shared scale across all blocks.</p>
<div class="row"><label>Profile <select id="profileMode"><option value="qk">QK</option><option value="q">Q</option><option value="k">K</option></select></label></div>
<div id="profile"></div></section>
<section><h2>Group comparison</h2><p class="muted">Counts of pairs with both predictions correct, and pairs with correct ordering. Hidden pairs have identical inputs with opposite answers.</p>
<div class="row"><label>Readout <select id="method"></select></label></div><div class="scroll" id="stats"></div>
<h3>Threshold check · exploratory</h3><p class="muted">Complete pairs for the selected readout, out of eight. Only the decision threshold changes. Each layout uses four other layouts of the opposite parity, either from the new chassis group or from its own condition. The scores and plots above keep the original threshold.</p><div class="scroll" id="calibration"></div>
<h3>All readouts</h3><p class="muted">Each cell shows both correct / ordered, out of all pairs in the group.</p><div class="scroll" id="matrix"></div></section>
</main><script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const el=(tag,t)=>{let e=document.createElement(tag);if(t!==undefined)e.textContent=t;return e};
const fmt=n=>Number(n).toPrecision(4);
const groups=[...new Set(data.pairs.map(p=>p.group))];
const notes={
 new:'New chassis. The bar ends and dimensions differ from the reference set.',
 cap:'A square cap surrounds the same central screw on both inserts.',
 finish:'The palette, metal finish, background and light gradient change together.',
 insert:'A split collar and guide shoes replace the original ring and rails.',
 hidden:'The opaque cover makes both input images identical.'
};
const methods=Object.keys(data.methods);
const name=k=>data.methods[k]||k;
let group=groups[0],layout,method=methods[0];
const layouts=g=>data.pairs.filter(p=>p.group===g).map(p=>p.layout).sort((a,b)=>a-b);
const pair=()=>data.pairs.find(p=>p.group===group&&p.layout===layout);
function options(id,values,selected,label=x=>x){
 let s=$(id);s.replaceChildren();values.forEach(v=>{let o=el('option',label(v));o.value=v;s.append(o)});s.value=selected;
}
function table(id,headers,rows){
 let t=el('table'),head=el('thead'),h=el('tr'),body=el('tbody');
 headers.forEach(v=>h.append(el('th',v)));head.append(h);t.append(head,body);
 rows.forEach(row=>{let tr=el('tr');row.forEach(v=>tr.append(el('td',v)));body.append(tr)});$(id).replaceChildren(t);return body;
}
const ns='http://www.w3.org/2000/svg';
function svg(tag,attrs){let e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));return e}
function draw(p){
 let root=$('views');root.replaceChildren();
 p.images.forEach((src,i)=>{
  let box=el('div'),[w,h]=p.dimensions[i],s=svg('svg',{viewBox:'0 0 '+w+' '+h,role:'img','aria-label':i?'Slide image':'Hinge image'});
  s.append(svg('image',{href:src,width:w,height:h}));
  if($('points').checked)p.sites.forEach(([x,y],j)=>{
   let col=j===0?'#68cde9':'#ffb26b';
   s.append(svg('circle',{cx:x,cy:y,r:Math.max(w,h)/32,fill:'none',stroke:col,'stroke-width':Math.max(w,h)/130}));
   let t=svg('text',{x:x+w/28,y:y-h/35,fill:col,stroke:'#10151d','stroke-width':w/100,'paint-order':'stroke','font-size':w/20,'font-weight':700});t.textContent=String(j+1);s.append(t);
  });
  box.append(el('h3',i?'Linear guide':'Hinge'),s);root.append(box);
 });
}
function counts(v){return {both:v[0]>0&&v[1]<0,order:v[0]>v[1],hinge:v[0]>0,slide:v[1]<0}}
function scoreTable(p){
 let keys=methods.filter(k=>Array.isArray(p.scores[k]));
 let body=table('scores',['Readout','Hinge','Slide','Both correct','Ordering'],keys.map(k=>{
  let v=p.scores[k],c=counts(v);return [name(k),fmt(v[0]),fmt(v[1]),c.both?'Yes':'No',c.order?'Correct':'Miss'];
 }));
 [...body.rows].forEach((r,i)=>{let k=keys[i];r.dataset.method=k;r.cells[3].className=counts(p.scores[k]).both?'good':'bad';r.classList.toggle('selected',k===method);r.onclick=()=>{method=k;$('method').value=k;scoreTable(p);stats()}});
}
function profile(p){
 let root=$('profile'),a=p.profile?.[$('profileMode').value];root.replaceChildren();
 if(!Array.isArray(a)||!a.length){root.append(el('p','No profile supplied.'));return}
 let max=Math.max(1e-12,...a.map(Math.abs)),w=720,h=145,s=svg('svg',{viewBox:'0 0 '+w+' '+h,role:'img','aria-label':'Signed intervention by block'});
 s.append(svg('path',{d:'M 0 72 H 720',stroke:'#66788a'}));
 a.forEach((v,i)=>{let b=w/a.length,y=72-v/max*64;
  let r=svg('rect',{x:i*b+1,y:Math.min(72,y),width:Math.max(1,b-2),height:Math.abs(y-72),fill:v>=0?'#68cde9':'#ffb26b'});
  let t=svg('title',{});t.textContent='Block '+(i+1)+': '+fmt(v);r.append(t);s.append(r)
 });
 root.append(s,el('small',a.length+' blocks · symmetric scale ±'+fmt(max)));
}
function stats(){
 let rows=groups.map(g=>{
  let ps=data.pairs.filter(p=>p.group===g&&Array.isArray(p.scores[method]));
  let cs=ps.map(p=>counts(p.scores[method])),n=cs.length;
  return [g,n, ...['both','order','hinge','slide'].map(k=>cs.filter(c=>c[k]).length+'/'+n)]
 });
 let hit=rows.find(r=>r[0]===group);
 $('headline').textContent=name(method)+' · '+hit[2]+' complete pairs · '+hit[3]+' ordered in this group';
 table('stats',['Group','Pairs','Both correct','Ordering','Hinge correct','Slide correct'],rows);
 table('calibration',['Group','Original','Other new layouts','Other matched layouts'],groups.map(g=>{
  const r=data.calibration[method][g];return [g,r.fixed,r.new,r.matched]
 }));
 let matrix=methods.map(k=>[name(k),...groups.map(g=>{
  let cs=data.pairs.filter(p=>p.group===g&&Array.isArray(p.scores[k])).map(p=>counts(p.scores[k]));
  return cs.length?cs.filter(c=>c.both).length+' / '+cs.filter(c=>c.order).length+' ('+cs.length+')':'—'
 })]);
 table('matrix',['Readout',...groups],matrix);
}
function render(){
 let p=pair();if(!p)return;
 $('title').textContent=group+' · layout '+layout;
 $('note').textContent=notes[group];
 draw(p);scoreTable(p);profile(p);stats();
 let ls=layouts(group);$('prev').disabled=ls.indexOf(layout)<=0;$('next').disabled=ls.indexOf(layout)>=ls.length-1;
}
function setGroup(g){group=g;let ls=layouts(g);if(!ls.includes(layout))layout=ls[0];options('layout',ls,layout);render()}
function move(d){let ls=layouts(group);layout=ls[Math.max(0,Math.min(ls.length-1,ls.indexOf(layout)+d))];$('layout').value=layout;render()}
options('group',groups,group);options('method',methods,method,name);
$('group').onchange=()=>setGroup($('group').value);
$('layout').onchange=()=>{layout=Number($('layout').value);render()};
$('method').onchange=()=>{method=$('method').value;scoreTable(pair());stats()};
$('points').onchange=()=>draw(pair());$('profileMode').onchange=()=>profile(pair());
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
if(groups.length)setGroup(group);
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing results.json")
    root = parser.parse_args().root
    data = json.loads((root / "results.json").read_text())
    for pair in data["pairs"]:
        images, dimensions = [], []
        for filename in pair["images"]:
            path = Path(filename)
            if not path.is_absolute():
                path = root / path
            png = path.read_bytes()
            if png[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Expected a PNG image: {path}")
            dimensions.append(struct.unpack(">II", png[16:24]))
            images.append("data:image/png;base64," + base64.b64encode(png).decode())
        pair["images"] = images
        pair["dimensions"] = dimensions
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (root / "gallery.html").write_text(
        HTML.replace("__DATA__", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
