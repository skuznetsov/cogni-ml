"""Build an offline comparison gallery for full-frame Scene Lab search."""

import argparse
import json
from pathlib import Path


def report(root):
    data = json.loads((root / "search.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    keys = {(r["id"], r["flip"]) for r in rows}
    if (
        not rows
        or len(keys) != len(rows)
        or any((i, not f) not in keys for i, f in keys)
    ):
        raise ValueError("Expected distinct normal and mirrored rows per frame")
    fixture = (
        Path(__file__).resolve().parents[1]
        / "spec/fixtures/qwen_image21_scene_arms.json"
    )
    subjects = json.loads(fixture.read_text())
    for row in rows:
        excluded = [arm for arm in subjects[row["id"]]["arms"] if not arm["clear"]]
        row["excluded"] = {
            p: [
                [191 - x if row["flip"] else x, y]
                for arm in excluded
                if arm.get(p)
                for x, y in [arm[p]]
            ]
            for p in ("palm", "elbow", "shoulder")
        }
        if not (root / "frames" / (row["id"] + ".png")).is_file():
            raise ValueError(f"Missing frame: {row['id']}")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    output = root / "search-gallery.html"
    output.write_text(HTML.replace("__DATA__", raw), encoding="utf-8")
    print(output)


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene Lab · Full-frame search</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f3ed;color:#203735;font:15px/1.45 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:24px 30px}
header,.controls,.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:2px solid #29413d;padding-bottom:16px}
h1{font:normal 34px/1.1 Georgia,serif;margin:5px 0}
h2{font:600 21px Georgia,serif;margin:0}
.eyebrow{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:#487068;font-weight:700}
.controls{padding:16px 0;align-items:end}
label{display:grid;gap:4px;font-size:12px;font-weight:650;color:#435b54}
select,button{font:inherit;color:#203735;background:white;border:1px solid #b9c6bd;border-radius:7px;padding:8px 10px;cursor:pointer}
button[aria-pressed=true]{background:#214e44;color:white}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:#435b54}
.legend span{display:flex;align-items:center;gap:6px}
section{border-top:1px solid #b9c6bd;padding:16px 0}
.bar{min-height:38px;justify-content:space-between;margin-bottom:10px}
.pair{display:grid;gap:26px;grid-template-columns:repeat(2,minmax(0,1fr));margin-top:12px}
.views{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
figure{margin:0;min-width:0}
.frame{position:relative;aspect-ratio:1;overflow:hidden;border-radius:9px;background:#d9dfd6}
.frame img{width:100%;height:100%;display:block}
.frame img.flip{transform:scaleX(-1)}
.pin{position:absolute;transform:translate(-50%,-50%);border-radius:50%;pointer-events:none}
.ref{width:16px;height:16px;border:2px solid #ffd76b;box-shadow:0 0 0 1px #342500}
.unclear{width:17px;height:17px;border:2px dashed #fff;box-shadow:0 0 0 1px #342500}
.pred{width:10px;height:10px;background:#48ecd7;border:1px solid #18332e;box-shadow:0 1px 3px #0008}
.prior{width:9px;height:9px;background:#ff8bb0;border:1px solid #462333}
.distilled .prior{width:22px;height:22px;background:none;border:2px solid #ff8bb0;box-shadow:0 0 0 1px #462333}
.unmarked .pin{display:none}
figcaption{padding:7px 2px;font-weight:650}
small,.muted{color:#435b54;font-size:13px;font-weight:400}
small{display:block;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #cbd3c9}
th{font-size:12px;color:#435b54}
tr.active{background:#dbe8df}
details{margin-top:10px}
summary{cursor:pointer;font-weight:600}
footer{font-size:13px;color:#486058;padding:12px 0}
@media(max-width:900px){.pair{grid-template-columns:1fr;gap:0}}
@media(max-width:600px){main{padding:14px}.views{gap:8px}h1{font-size:27px}}
</style>
<main>
<header><div><div class="eyebrow">Scene Lab / Qwen Image 2.1</div><h1>Full-frame search</h1><small>31 held-out views &nbsp;·&nbsp; 7 training frames &nbsp;·&nbsp; 1 toy</small></div>
<button id="marks" aria-pressed="true">Markers</button></header>
<div class="controls">
<label>Part<select id="part"></select></label>
<label>Method<select id="method"></select></label>
<label>Selected frame<select id="frame"></select></label>
</div>
<div class="legend"><span><i class="pin ref" style="position:static;transform:none"></i>Scored target</span><span><i class="pin unclear" style="position:static;transform:none;background:#697a75"></i>Unclear arm · excluded</span>
<span><i class="pin pred" style="position:static;transform:none"></i>Selected peak</span>
<span><i class="pin prior" style="position:static;transform:none"></i><span id="baseline">Position prior</span></span></div>
<div class="pair">
<section><div class="bar"><h2 id="main-title">Selected frame</h2><span class="muted" id="main-delta"></span></div><div class="views" id="main-views"></div></section>
<section><div class="bar"><h2>Comparison</h2><select id="other" aria-label="Comparison case"></select></div><div class="views" id="other-views"></div></section></div>
<section><h2 id="metric">Within 12 px</h2><p class="muted">One prediction per part on the 192 × 192 grid. Joint hits require both palm and elbow within 12 px on the same clear arm.</p>
<table><thead><tr><th>Method</th><th>Normal</th><th>Mirrored</th><th>Joint · normal</th><th>Joint · mirrored</th></tr></thead><tbody id="counts"></tbody></table></section>
<footer>Q layers are linear probes before RoPE. Q mid uses layers 10 and 18, Q all uses 3, 10, 18 and 28. K mid probes K. Attention uses a prototype Q→K softmax over image cells after RoPE. Solo skips all earlier blocks and refits the probe. Frozen reuses the prefix probe. Linked reranks the elbow by forearm length. Errors use original grid pixels.</footer>
</main>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id);
const names={q3:'Q · layer 3',q10:'Q · layer 10',linked3:'Q3 + length',linked10:'Q10 + length',
 vae:'VAE latents',prior:'Position prior',iso0:'Solo · layer 0',iso3:'Solo · layer 3',iso10:'Solo · layer 10',
 frozen3:'Frozen · layer 3',frozen10:'Frozen · layer 10',q18:'Q · layer 18',
 q28:'Q · layer 28',qmid:'Q · mid',qall:'Q · all',kmid:'K · mid',
 attnmid:'Attention · mid',attnall:'Attention · all'};
for(const n of [3,10,18,28]) {
 names['k'+n]='K · layer '+n; names['attn'+n]='Attention · layer '+n;
}
names.kall='K · all';
for(const k of ['vae','iso0','iso3','iso10']) names['linked_'+k]=names[k]+' + length';
const student=data.student, base=student?'q3':'prior', baseLabel=student?'Q3':'prior';
if(student){
 document.querySelector('main').classList.add('distilled');
 document.title=document.querySelector('h1').textContent='Q3 and the latent student';
 document.querySelector('header small').textContent='31 held-out views · 7 training frames · '+student.views+' transforms including originals · seed '+student.seed;
 $('baseline').textContent='Q3 teacher';
 document.querySelector('footer').textContent='The student predicts four maps from cached VAE tokens. Labels only uses the same transforms. Maps adds Q3 landmark targets. Features adds 32 Q3 components during training. Shuffled breaks their spatial correspondence. Linked reranks the elbow by forearm length. Both videos show the same toy.';
 const methods={features:'Student · features',maps:'Student · maps',labels:'Labels only',labels7:'Labels · 7 originals',shuffled:'Shuffled features'};
 for(const k of Object.keys(names))delete names[k];
 Object.assign(names,methods,{q3:'Q3 teacher',vae:'Linear VAE',prior:'Position prior'});
 for(const k of [...Object.keys(methods),'q3','vae'])names['linked_'+k]=names[k]+' + length';
}
const parts=[...new Set(data.rows.flatMap(r=>Object.keys(r.targets)))];
const methods=[...new Set(data.rows.flatMap(r=>Object.values(r.pred).flatMap(p=>Object.keys(p))))];
const order=Object.keys(names).filter(m=>methods.includes(m)).concat(methods.filter(m=>!(m in names)));
const ids=[...new Set(data.rows.map(r=>r.id))].sort();
const label=m=>names[m]||m;
for(const p of parts)$('part').add(new Option(p,p));
if(parts.includes('palm'))$('part').value='palm';
for(const m of order)$('method').add(new Option(label(m),m));
if(order.includes('q3'))$('method').value=student?.primary||'q3';
for(const id of ids){$('frame').add(new Option(id,id));$('other').add(new Option(id,id))}
function error(r,p,m){
 const xy=r.pred[p]?.[m], targets=r.targets[p];
 if(!xy||!targets?.length)return null;
 return Math.min(...targets.map(t=>Math.hypot(xy[0]-t[0],xy[1]-t[1])));
}
const rowsFor=id=>data.rows.filter(r=>r.id===id);
function delta(id,p,m){
 const ds=rowsFor(id).map(r=>[error(r,p,base),error(r,p,m)])
 .filter(([a,b])=>a!=null&&b!=null).map(([a,b])=>a-b);
 return ds.length?ds.reduce((a,b)=>a+b,0)/ds.length:null;
}
function defaults(){
 const p=$('part').value,m=$('method').value;
 const otherClip=ids.filter(id=>id.startsWith('ninja22_'));
 const cases=otherClip.length?otherClip:ids;
 const rank=cases.map(id=>[id,Math.max(...rowsFor(id).map(r=>error(r,p,m)))]).sort((a,b)=>a[1]-b[1]);
 $('frame').value=rank[Math.floor(rank.length/2)][0];
 $('other').value=rank.at(-1)[0];
 update();
}
const fmt=n=>n==null?'—':n.toFixed(1);
function views(id,box){
 const p=$('part').value,m=$('method').value;
 const container=$(box);container.replaceChildren();
 for(const flip of [false,true]){
  const r=rowsFor(id).find(x=>x.flip===flip);
  const fig=document.createElement('figure'), frame=document.createElement('div');
  frame.className='frame';
  if(r){
   const img=document.createElement('img');img.alt=id+(flip?' mirrored':' normal');
   img.src='frames/'+encodeURIComponent(id)+'.png';if(flip)img.className='flip';frame.append(img);
   function pin(xy,kind){
    if(!xy)return;
    const el=document.createElement('i');el.className='pin '+kind;
    el.style.left=(100*(xy[0]+.5)/192)+'%';el.style.top=(100*(xy[1]+.5)/192)+'%';frame.append(el);
   }
   for(const t of r.excluded[p]||[])pin(t,'unclear');
   for(const t of r.targets[p]||[])pin(t,'ref');
   pin(r.pred[p]?.[base],'prior');pin(r.pred[p]?.[m],'pred');
  }
  fig.append(frame);
  const cap=document.createElement('figcaption');cap.textContent=flip?'Mirrored':'Normal';
  const small=document.createElement('small');
  small.textContent=r?'Error '+fmt(error(r,p,m))+' px · '+baseLabel+' '+fmt(error(r,p,base))+' px':'View unavailable';
  cap.append(small);fig.append(cap);container.append(fig);
 }
}
function update(){
 const p=$('part').value,m=$('method').value,id=$('frame').value,d=delta(id,p,m);
 $('main-title').textContent=id;
 $('main-delta').textContent='Mean gain vs '+baseLabel+' '+(d==null?'—':(d>=0?'+':'')+d.toFixed(1)+' px');
 views(id,'main-views');views($('other').value,'other-views');
 $('metric').textContent=p[0].toUpperCase()+p.slice(1)+' within 12 px';
 const body=$('counts');body.replaceChildren();
 for(const method of order){
  const tr=document.createElement('tr');if(method===m)tr.className='active';
  const values=[label(method)];
  for(const flip of [false,true]){
   const es=data.rows.filter(r=>r.flip===flip).map(r=>error(r,p,method)).filter(e=>e!=null);
   values.push(es.filter(e=>e<=12).length+' / '+es.length);
  }
  for(const group of ['normal','mirror'])values.push(data.paired[method][group]+' / '+ids.length);
  for(const v of values){const td=document.createElement('td');td.textContent=v;tr.append(td)}
  body.append(tr);
 }
}
$('part').onchange=$('method').onchange=defaults;
$('frame').onchange=$('other').onchange=update;
$('marks').onclick=()=>{const hidden=document.querySelector('main').classList.toggle('unmarked');
 $('marks').setAttribute('aria-pressed',String(!hidden))};
defaults();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
