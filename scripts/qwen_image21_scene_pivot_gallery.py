"""Build an offline, synchronized wrist-turn comparison gallery."""

import argparse
import json
import struct
from pathlib import Path


def read_size(path):
    """Read the PNG dimensions without requiring an imaging library."""
    with path.open("rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG: {path}")
    return struct.unpack(">II", header[16:24])


def choose(rows, positive):
    """Show one median improvement and one median regression on different clips."""
    candidates = []
    for row in rows:
        methods = row["methods"]
        a = (methods.get("learned_q") or {}).get("placed_edges")
        b = (methods.get("coarse") or {}).get("placed_edges")
        if a is not None and b is not None:
            delta = a - b
            if (positive and delta > 0) or (not positive and delta < 0):
                candidates.append((row, delta))
    for clip in ("21", "22") if positive else ("22", "21"):
        group = [
            pair for pair in candidates if pair[0]["id"].startswith("ninja" + clip)
        ]
        if group:
            group.sort(key=lambda pair: (abs(pair[1]), pair[0]["key"]))
            return group[len(group) // 2][0]["key"]
    return None


def report(root):
    data = json.loads((root / "results.json").read_text())
    rows = data["rows"]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty rows with unique keys")
    size = read_size(root / "source" / (rows[0]["key"] + ".png"))
    data["size"] = size
    data["initial"] = [choose(rows, True), choose(rows, False)]
    # Keep the full diagnostics in results.json. Only embed fields displayed.
    for row in rows:
        for name, m in row["methods"].items():
            if read_size(root / name / (row["key"] + ".png")) != size:
                raise ValueError("inconsistent frame dimensions")
            row["methods"][name] = {
                k: m[k] for k in ("angle_deg", "free_angle_deg", "placed_edges")
            }
    data["arms"] = json.loads((root / "direction_scores.json").read_text())
    control = json.loads((root / "vae_control.json").read_text())
    control = {(r["id"], r["arm"]): r for r in control if r["error_px"] is None}
    for a in data["arms"]:
        a["vae"] = control[a["id"], a["arm"]]
        if read_size(root / "crops" / f"{a['id']}_arm{a['arm']}.png") != (256, 256):
            raise ValueError("incorrect direction crop size")
    raw = json.dumps(
        {k: data[k] for k in ("rows", "size", "initial", "arms")},
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    output = root / "pivot-gallery.html"
    output.write_text(HTML.replace("__DATA__", raw), encoding="utf-8")
    print(output)


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene Lab · Wrist turns</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f3ed;color:#203735;font:15px/1.4 system-ui,sans-serif}
main{max-width:1250px;margin:auto;padding:24px 30px}
header,.bar,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:2px solid #29413d;padding-bottom:15px}
h1{font:normal 34px/1.1 Georgia,serif;margin:4px 0}
.eyebrow{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:#487068;font-weight:700}
nav{justify-content:flex-end;gap:8px}
select,button{font:inherit;color:inherit;background:#fff;border:1px solid #b9c6bd;border-radius:7px;padding:7px 10px;cursor:pointer}
button[aria-pressed=true]{background:#214e44;color:white}
section{margin-top:18px;border-bottom:1px solid #c3cbc2;padding-bottom:16px}
.bar{margin-bottom:10px;justify-content:flex-start}
h2{font:600 18px Georgia,serif;margin:0;min-width:110px}
.delta{font-size:13px;font-variant-numeric:tabular-nums;color:#48645c}
.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}
figure{margin:0;min-width:0}
.frame{position:relative;overflow:hidden;aspect-ratio:1;background:#d9dfd6;border-radius:8px}
.frame img{position:absolute;max-width:none}
figcaption{padding:6px 2px 0;font-weight:650}
small{display:block;font-size:12px;font-weight:400;color:#435b54;font-variant-numeric:tabular-nums}
.pin{position:absolute;border-radius:50%;background:#48ecd7;border:1.5px solid #15312e;width:10px;height:10px;transform:translate(-50%,-50%);box-shadow:0 1px 3px #0007}
.pin.ref{background:transparent;border:2px solid #ffd76b;width:17px;height:17px;box-shadow:0 0 0 1px #33230088}
.pin.off{background:#ff8bb0}
.unmarked .pin{display:none}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;line-height:1.5;margin-top:14px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend .pin{position:static;transform:none;display:inline-block;box-shadow:none}
.legend .ref{border-color:#c7931d;width:13px;height:13px}
details{margin-top:14px}
summary{cursor:pointer;color:#264944;font-weight:600}
details p{max-width:900px;font-size:14px}
#arms{display:grid;grid-template-columns:repeat(auto-fill,minmax(178px,1fr));gap:14px}
#arms img,#arms svg{width:100%;position:absolute;inset:0}
#arms figcaption{font-size:13px}
.unmarked svg{display:none}
footer{padding-top:12px;color:#486058;font-size:13px}
@media(max-width:760px){main{padding:14px}.grid{grid-template-columns:repeat(5,145px);overflow-x:auto}}
</style>
<main>
<header><div><div class="eyebrow">Scene Lab / Qwen Image 2.1</div><h1>Locating the wrist</h1></div>
<nav><label>Final column <select id="alternative" aria-label="Final column">
<option value="learned_q">Learned Q</option>
<option value="learned_k">Learned K</option>
<option value="oriented">Q after alignment</option>

<option value="pivot">Heatmap CNN</option>
<option value="attention">Per-head Q→K</option>
<option value="raw_qk">Raw Q→K</option>
<option value="post_qq">Q similarity after RoPE</option>
<option value="qq">Q similarity</option>
<option value="qk">Q to K</option>
<option value="hard">Hard hinge</option>
<option value="aux">Pivot + local FFN</option>
<option value="ffn">Previous FFN draft</option>
<option value="joint">Joint local, no FFN</option>
<option value="shuffle">Shuffled control</option>
</select></label><button id="marks" aria-pressed="true">Markers</button><button id="zoom" aria-pressed="false">Full frame</button></nav>
</header>
<div class="legend"><span><i class="pin ref"></i>Labelled wrist</span><span><i class="pin"></i>Estimated pivot</span><span><i class="pin off"></i>Q trained 8 px toward palm</span></div>
<section id="success"></section><section id="failure"></section>
<details><summary id="more">Direction check</summary>
<p><label>Features <select id="features"><option value="q">Qwen queries</option><option value="vae">Cached VAE features</option></select></label></p>
<p>These additional views have elbow and palm labels only. The gold line ends at the palm. The white line connects the wrist estimate (teal) to the second prediction (pink). The angle compares their directions. Above 90° the two predictions point away from the palm.</p>
<div id="arms"></div></details>
<footer>The known turn is a synthetic rotation of the rigid toy. Angles show the fit with ±1 px and ±8 px of translation. Higher edge similarity means a closer match at the requested position. A dash marks an ambiguous fit.</footer>
</main>
<script>
const data=__DATA__;
const labels={source:'Original',target:'Known turn',coarse:'Midpoint',pivot:'Heatmap CNN',learned_q:'Learned Q',learned_k:'Learned K',
 oriented:'Q after alignment',blend:'Midpoint + aligned Q',post_qq:'Q after RoPE',raw_qk:'Raw Q→K',attention:'Per-head Q→K',
 qq:'Q similarity',qk:'Q to K',hard:'Hard hinge',aux:'Pivot + local FFN',
 ffn:'Previous FFN draft',joint:'Joint local, no FFN',shuffle:'Shuffled control'};
const more=document.querySelector('#more');
const details=document.querySelector('details'), features=document.querySelector('#features');
function showDirections(){
 const box=document.querySelector('#arms'), useVAE=features.value==='vae';
 const arms=data.arms.map(r=>useVAE?{...r,...r.vae}:r);
 more.textContent='Direction on unseen views · '+(useVAE?'VAE':'Q')+' · '+arms.filter(a=>a.along>0).length+' of '+arms.length+' point toward the palm';
 if(!details.open)return;
 box.replaceChildren();
 for(const a of arms){
  const fig=document.createElement('figure'), tray=document.createElement('div'), img=document.createElement('img');
  tray.className='frame';img.alt=a.id+' arm '+(a.arm+1);
  img.src='crops/'+encodeURIComponent(a.id)+'_arm'+a.arm+'.png';tray.append(img);
  const xy=p=>p.map((x,k)=>x-a.center[k]+32.5);
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 64 64');
  function shape(tag,attrs){
    const el=document.createElementNS(svg.namespaceURI,tag);
    for(const [key,value] of Object.entries(attrs))el.setAttribute(key,value);svg.append(el)
  }
  function dot(p,r,fill){const [cx,cy]=xy(p);shape('circle',{cx,cy,r,fill,stroke:'#222','stroke-width':.3})}
  function line(p,q,stroke){const [x1,y1]=xy(p),[x2,y2]=xy(q);shape('line',{x1,y1,x2,y2,stroke,'stroke-width':.8})}
  line(a.elbow,a.palm,'#ffd76b');dot(a.palm,1.6,'#ffd76b');
  line(a.wrist,a.decoy,'white');dot(a.wrist,1.55,'#48ecd7');dot(a.decoy,1.4,'#ff8bb0');
  tray.append(svg);fig.append(tray);
  const caption=document.createElement('figcaption');
  const angle=Math.acos(Math.max(-1,Math.min(1,a.cosine)))*180/Math.PI;
  caption.textContent=img.alt+' · '+angle.toFixed(1)+'°';fig.append(caption);box.append(fig);
 }
};
details.ontoggle=features.onchange=showDirections;showDirections();
const rows=data.rows, byKey=new Map(rows.map(r=>[r.key,r]));
const alt=document.querySelector('#alternative'), zoom=document.querySelector('#zoom');
let full=false;
const deg=n=>n==null?'—':(n>0?'+':'')+n+'°';
const score=n=>n==null?'—':Number(n).toFixed(3);
function setup(id,title,key){
 const section=document.getElementById(id);
 const bar=document.createElement('div');bar.className='bar';
 const heading=document.createElement('h2');heading.textContent=title;bar.append(heading);
 const select=document.createElement('select');select.setAttribute('aria-label',title+' command');
 for(const row of rows)select.add(new Option(row.id+' / '+deg(row.angle),row.key));
 select.value=byKey.has(key)?key:rows[0].key;bar.append(select);
 const delta=document.createElement('span');delta.className='delta';bar.append(delta);
 const grid=document.createElement('div');grid.className='grid';section.append(bar,grid);
 function update(){
  const row=byKey.get(select.value), a=row.methods[alt.value]?.placed_edges, b=row.methods.coarse?.placed_edges;
  const diff=a==null||b==null?null:a-b;
  delta.textContent=labels[alt.value]+' vs midpoint · edge '+(diff==null?'—':(diff>=0?'+':'')+diff.toFixed(3));
  grid.replaceChildren();
  for(const method of ['source','target','coarse','blend',alt.value]){
   const figure=document.createElement('figure'), frame=document.createElement('div');
   frame.className='frame';
   const img=document.createElement('img');img.alt=labels[method];
   img.src=method+'/'+encodeURIComponent(row.key)+'.png';
   const [w,h]=data.size, size=full?Math.max(w,h):Math.min(72,w,h);
   const [cx,cy]=row.center;
   const x=Math.max(0,Math.min(w-size,cx-size/2)), y=Math.max(0,Math.min(h-size,cy-size/2));
   img.style.width=(100*w/size)+'%';img.style.left=(-100*x/size)+'%';
   img.style.top=(-100*y/size)+'%';
   frame.append(img);figure.append(frame);
   function mark(name,kind){
    const pt=row.points[name];if(!pt)return;
    const pin=document.createElement('i');pin.className='pin '+kind;
    pin.style.left=(100*(pt[0]+.5-x)/size)+'%';pin.style.top=(100*(pt[1]+.5-y)/size)+'%';
    frame.append(pin);
   }
   mark('target','ref');
   if(method==='source'){mark('learned_q','');mark('decoy','off')}
   else if(method!=='target')mark(['joint','aux','shuffle','hard'].includes(method)?'pivot':method,'');
   const caption=document.createElement('figcaption');caption.textContent=labels[method];
   const metric=document.createElement('small'), r=row.methods[method];
   metric.textContent=method==='source'?'Two Q predictions on the source':r?
    deg(r.angle_deg)+' / '+deg(r.free_angle_deg)+' · edge '+score(r.placed_edges):'Unavailable';
   caption.append(metric);figure.append(caption);grid.append(figure);
  }
 }
 select.onchange=update;return update;
}
const first=setup('success','View A',data.initial[0]);
const second=setup('failure','View B',data.initial[1]);


function update(){first();second()}
alt.onchange=update;
const marks=document.querySelector('#marks');
marks.onclick=()=>{const hidden=document.querySelector('main').classList.toggle('unmarked');
 marks.setAttribute('aria-pressed',String(!hidden))};
zoom.onclick=()=>{full=!full;zoom.textContent=full?'Wrist crops':'Full frame';
 zoom.setAttribute('aria-pressed',String(full));update()};
update();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    report(parser.parse_args().output_root)
