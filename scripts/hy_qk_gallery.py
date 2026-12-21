"""Build an offline gallery from a HyNomas Q/K experiment directory."""

import argparse
import base64
import json
from pathlib import Path

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>HyNomas Q and K</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151d;color:#e6edf5;font:15px/1.5 system-ui,sans-serif}
select{max-width:100%}.active{outline:1px solid #68cde9;border-radius:8px}.views h3{padding:4px 8px}.views .active h3{color:#68cde9}#typeView{grid-template-columns:1fr;max-width:310px}main{max-width:1100px;margin:auto;padding:20px}header,section{background:#19222d;border:1px solid #303c4b;border-radius:14px;padding:18px;margin-bottom:14px}
h1,h2,h3,p{margin:0}h1{font-size:32px}h2{font-size:22px}h3{font-size:16px}.muted,small{color:#aab9c9}
nav,.row{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-top:10px}
button,select{font:inherit;color:inherit;background:#243244;border:1px solid #425369;border-radius:8px;padding:7px 11px;cursor:pointer}
button[aria-pressed=true]{border-color:#80c9e9;background:#294c60}
.views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;max-width:660px;margin:12px auto}
svg{display:block;width:100%;background:#10151d;border-radius:8px}
table{border-collapse:collapse;width:100%;margin:9px 0;font-size:14px}
td,th{text-align:left;padding:7px;border-bottom:1px solid #303c4b}th{color:#aab9c9}
.scroll{overflow:auto}.good{color:#85e5b5}.bad{color:#ffab9e}.q{color:#68cde9}.k{color:#ffb26b}
#profile svg{max-width:720px;margin-top:10px}details{margin-top:10px}summary{cursor:pointer}
@media(max-width:600px){main{padding:8px}header,section{padding:10px}.views{gap:7px}}
</style></head><body><main>
<header><h1>HyNomas Q and K</h1>
<p class="muted">Compare frozen query and key features on support choices and mechanism labels. Each image stands alone. Higher scores win. Ties count as misses.</p>
<nav><select id="mode" aria-label="Experiment"><option value="support">Support comparison</option><option value="type">Mechanism classification</option></select>
<select id="item" aria-label="Example"></select><button id="prev">Previous</button><button id="next">Next</button></nav></header>
<section id="support">
<h2 id="title"></h2><p id="context" class="muted"></p>
<div class="views" id="views"></div>
<p class="muted">A and B mark the supplied candidate coordinates. The grab marker is the supplied interaction coordinate. Squares mark supplied feet in path view. The outlined frame drives the table and chart. In real clips the label tracks the point that later moved less. Mounted objects are photo cutouts. Each pair in hidden, ninja and carton repeats one still with opposite labels.</p>
<div class="row"><strong>Reference</strong><button data-ref="pin">Pins</button><button data-ref="path">Paths</button></div>
<p class="muted">Pin and path scores use signed prototypes from the original near and remote labels. Paths require supplied feet. All points are supplied. Z is the input latent. H is the shared input to the projections.</p>
<div class="scroll" id="scores"></div>
<details open><summary>Q and K score differences by block</summary><p class="muted">Positive favors A. Negative favors B. The chart follows the selected frame from the first block to the last.</p><div id="profile"></div></details>
<details><summary>Other supplied readouts</summary><div class="scroll" id="other"></div></details>
</section>
<section id="types" hidden><h2 id="typeTitle"></h2><div class="views" id="typeView"></div>
<p class="muted">The cross marks the supplied joint. Center scores use the image center. XY uses position alone. Reference examples come from the first renderer.</p>
<div class="scroll" id="typeScores"></div>
<div id="part" hidden><h3>Points on this arm</h3><p class="muted">One independent prediction at each of the three marked locations.</p><div class="scroll" id="partTable"></div></div></section>
<section><h2>Results</h2><p class="muted" id="statNote"></p><div class="scroll" id="stats"></div></section>
<section id="generalize" hidden><h2>Unseen hinge family</h2>
<p class="muted">Use one hinge family and sliders as references. Test the other hinge family alongside new sliders. Both columns matter. A constant prediction passes only one.</p>
<div class="scroll" id="binary"></div><h2>Three roles on the same arm</h2>
<p class="muted">Each image contributes a grounded pivot, a moving elbow and a free tip. All three must be correct to count a complete arm.</p>
<div class="scroll" id="armstats"></div></section>
</main><script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
const el=(tag,t)=>{const e=document.createElement(tag);if(t!==undefined)e.textContent=t;return e};
const fmt=n=>Number(n).toPrecision(4);
const win=a=>{if(!a?.length)return -1;let m=Math.max(...a);return a.filter(x=>x===m).length===1?a.indexOf(m):-1};
const label=i=>i===0?'A':i===1?'B':'Tie';
const names={q_pin:'Q · pin',k_pin:'K · pin',z_pin:'Z · pin',h_pin:'H · pin',
 q_path:'Q · path',k_path:'K · path',z_path:'Z · path',h_path:'H · path',
 q_continuity:'Q · continuity',k_continuity:'K · continuity',
 q_to_k:'Q grab against K pin',k_to_q:'K grab against Q pin',
 q:'Q',k:'K',z:'Z',h:'H',q_center:'Q · center control',k_center:'K · center control',
 z_center:'Z · center control',h_center:'H · center control'};
const name=k=>names[k]||({xy:'XY only',width:'Visible width'}[k])||k.replaceAll('_',' ');
const role=i=>data.roles[i]||'tie';
let mode='support',index=0,ref='pin';
function table(target,head,rows){
 const t=el('table'),h=el('tr');head.forEach(x=>h.append(el('th',x)));t.append(h);
 rows.forEach(row=>{let tr=el('tr');row.forEach(x=>tr.append(el('td',x)));t.append(tr)});$(target).replaceChildren(t)
}
function image(c,marker=true){
 const ns='http://www.w3.org/2000/svg',s=document.createElementNS(ns,'svg');
 s.setAttribute('viewBox','0 0 256 256');
 function add(tag,attrs,txt){let e=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));if(txt!==undefined)e.textContent=txt;s.append(e);return e}
 add('image',{href:c.image,width:256,height:256});
 if(marker){
 (c.points||[]).forEach(([x,y],i)=>{let color=i?'#ffb26b':'#68cde9';add('circle',{cx:x,cy:y,r:5,fill:'none',stroke:color,'stroke-width':2});add('text',{x:x+7,y:y-6,fill:color,stroke:'#111','stroke-width':2,'paint-order':'stroke','font-size':13,'font-weight':700},label(i))});
 }
 if(marker && c.feet && ref==='path'){
 c.feet.forEach(([x,y],i)=>{let color=i?'#ffb26b':'#68cde9';add('rect',{x:x-4,y:y-4,width:8,height:8,fill:'none',stroke:color,'stroke-width':2});add('text',{x:x+7,y:y+14,fill:color,stroke:'#111','stroke-width':2,'paint-order':'stroke','font-size':11},'Foot '+label(i))})
 }
 if(c.sites)c.sites.forEach(([x,y],i)=>{
   add('circle',{cx:x,cy:y,r:8,fill:'none',stroke:'#f4f0aa','stroke-width':1});
   add('text',{x:x+10,y:y-8,fill:'#f4f0aa',stroke:'#111','stroke-width':2,'paint-order':'stroke','font-size':11,'font-weight':600},role(i))
 });
 if(c.grab){let [x,y]=c.grab;add('path',{d:`M ${x-4} ${y} h 8 M ${x} ${y-4} v 8`,stroke:'#f18ef5','stroke-width':2})}
 return s
}
function items(){return mode==='support'?data.cases:data.types}
function options(){
 const s=$('item');s.replaceChildren();items().forEach((c,i)=>{let o=el('option',mode==='support'?`${c.group} / ${c.id}`:`${c.split} / ${c.index} / ${c.kind}`);o.value=i;s.append(o)});s.value=index
}
function profile(c){
 const root=$('profile');root.replaceChildren();
 let a=c.profile?.['q_'+ref],b=c.profile?.['k_'+ref];if(!a||!b){root.append(el('p','No profile supplied.'));return}
 const ns='http://www.w3.org/2000/svg',s=document.createElementNS(ns,'svg');s.setAttribute('viewBox','0 0 600 160');
 const max=Math.max(1e-9,...a.map(Math.abs),...b.map(Math.abs));
 let line=document.createElementNS(ns,'path');line.setAttribute('d','M 10 80 H 590');line.setAttribute('stroke','#66788a');s.append(line);
 [a,b].forEach((v,j)=>{let p=document.createElementNS(ns,'polyline');p.setAttribute('points',v.map((n,i)=>`${10+580*i/Math.max(1,v.length-1)},${80-65*n/max}`).join(' '));p.setAttribute('fill','none');p.setAttribute('stroke',j?'#ffb26b':'#68cde9');p.setAttribute('stroke-width','2');s.append(p)});
 root.append(s,el('small',`Q blue · K orange · ${a.length} blocks · symmetric scale ±${fmt(max)}`))
}
function support(c){
 $('title').textContent=c.id;$('context').textContent=`${c.group} · Pair ${c.pair??'unpaired'} · Label ${label(c.answer)}`;
 const peers=data.cases.filter(x=>x.group===c.group&&x.pair!=null&&x.pair===c.pair);
 const views=$('views');views.replaceChildren();
 (peers.length===2?peers:[c]).forEach(x=>{let d=el('div');if(x.id===c.id)d.className='active';d.append(el('h3',x.id+' · label '+label(x.answer)),image(x));views.append(d)});
 document.querySelectorAll('[data-ref]').forEach(b=>{b.setAttribute('aria-pressed',b.dataset.ref===ref);b.disabled=b.dataset.ref==='path'&&!c.scores.q_path});
 const keys=['q_'+ref,'k_'+ref,'z_'+ref,'h_'+ref];
 table('scores',['Readout','A','B','Winner'],keys.filter(k=>c.scores[k]).map(k=>[name(k), ...c.scores[k].map(fmt),label(win(c.scores[k]))]));
 table('other',['Readout','A','B','Winner'],Object.entries(c.scores).filter(([k,v])=>Array.isArray(v)&&v.length===2&&!keys.includes(k)).map(([k,v])=>[name(k),...v.map(fmt),label(win(v))]));
 profile(c)
}
function typeView(c){
 $('typeTitle').textContent=`${c.kind} · ${c.split} · ${c.index}`;
 $('part').hidden=!c.sites;
 if(c.sites)table('partTable',['Readout',...data.roles],Object.entries(c.predictions).map(([k,v])=>[name(k),...v.map(role)]));
 $('typeView').replaceChildren(image(c));
 table('typeScores',['Readout',...data.kinds,'Closest'],Object.entries(c.scores).map(([k,v])=>[name(k),...v.map(fmt),win(v)<0?'Tie':data.kinds[win(v)]]))
}
function stats(){
 $('generalize').hidden=mode!=='type';
 if(mode==='type'){
  $('statNote').textContent='Correct family predictions. Repeat uses new scenes from the original renderer. Transfer uses a different renderer.';
  let rows=[],binary=[],arms=[];
  for(let split of ['repeat','transfer']){
    for(let [k,v] of Object.entries(data.transfer[split])){
      rows.push([split,name(k),v.correct+'/'+v.total]);
      if(!k.endsWith('_center'))for(let [ref,t] of Object.entries(v.by_reference)){
        binary.push([split,name(k),ref,t.withheld,t.hinge_hits+'/'+t.hinges,t.slide_hits+'/'+t.slides])
      }
    }
    for(let [k,v] of Object.entries(data.within[split]))arms.push([split,name(k),v.correct+'/'+v.total,v.complete+'/'+v.arms])
  }
  table('stats',['Split','Readout','Correct'],rows);
  table('binary',['Split','Readout','Reference','Withheld','Hinges','Sliders'],binary);
  table('armstats',['Split','Readout','Points','Complete arms'],arms);return
 }
 $('statNote').textContent='Both views must be correct. The two real clips are scored individually. A dash means no visible post was supplied.';
 let rows=[],keys=['q_pin','k_pin','q_path','k_path','h_path','z_path','width','q_to_k','k_to_q'];
 for(let [group,ms] of Object.entries(data.support)){
   rows.push([group,...keys.map(k=>{let v=ms[k];return !v?'–':v.pairs==null?v.wins+'/'+v.views:v.both+'/'+v.pairs})])
 }
 table('stats',['Group','Q pin','K pin','Q path','K path','H path','Z path','Width','Grab → pin','Pin → grab'],rows)
}
function render(){
 let c=items()[index];if(!c)return;
 if(mode==='support'){if(!c.scores['q_'+ref])ref='pin';support(c)}else typeView(c);
 $('prev').disabled=index===0;$('next').disabled=index===items().length-1
}
$('mode').onchange=()=>{mode=$('mode').value;index=0;$('support').hidden=mode!=='support';$('types').hidden=mode!=='type';options();render();stats()};
$('item').onchange=()=>{index=Number($('item').value);render()};
function move(d){index=Math.max(0,Math.min(items().length-1,index+d));$('item').value=index;render()}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);
document.querySelectorAll('[data-ref]').forEach(b=>b.onclick=()=>{ref=b.dataset.ref;render()});
options();render();stats();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    data = json.loads((root / "gallery.json").read_text())
    data["support"] = json.loads((root / "summary.json").read_text())
    for item in [*data["cases"], *data["types"]]:
        path = Path(item["image"])
        if not path.is_absolute():
            path = root / path
        item["image"] = (
            "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        )
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    (root / "gallery.html").write_text(HTML.replace("__DATA__", payload))


if __name__ == "__main__":
    main()
