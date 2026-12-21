#!/usr/bin/env python3
"""Build a self-contained, offline gallery of joint predictions.

Usage: python qwen_image21_scene_heads_gallery.py INPUT_JSON FRAMES_DIR OUTPUT_HTML
Coordinates are in the original 192-pixel image space. Heatmaps are 16 by 16.
"""

import argparse
import base64
import json
from pathlib import Path


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen Image · Joint predictions</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151d;color:#e7edf5;font:14px/1.45 system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:28px 24px 48px}h1,h2,p{margin:0}h1{font-size:clamp(25px,4vw,40px);letter-spacing:-.045em;line-height:1.12}
.kicker{color:#80c9ff;font-size:11px;font-weight:700;letter-spacing:.15em;text-transform:uppercase;margin-bottom:7px}
.sub{color:#a5b2c3;margin-top:8px}.toolbar,.legend{display:flex;flex-wrap:wrap;gap:12px 20px;align-items:center}
.toolbar{margin:22px 0 10px;padding:12px 14px;border:1px solid #303c4b;border-radius:12px;background:#19222e}
label{display:flex;align-items:center;gap:7px}select{background:#111923;color:inherit;border:1px solid #445365;border-radius:6px;padding:6px 9px;font:inherit}
input{accent-color:#70c3ff}.legend{color:#b6c3d1;font-size:12px;margin:12px 0 22px}
.swatch{display:inline-block;width:11px;height:11px;border:2px solid currentColor;margin-right:5px;vertical-align:-1px}
.truth{color:#62e6ad}.pred{color:#ffcf63}.click{color:#f58ce4}.ring{border-radius:50%}.diamond{transform:rotate(45deg)}
.frame{border:1px solid #303c4b;background:#18212c;border-radius:15px;margin:0 0 18px;padding:15px}
.framehead{display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:12px}
h2{font-size:19px;letter-spacing:-.025em}.muted{color:#a5b2c3;font-size:12px}
.grid{display:grid;grid-template-columns:minmax(135px,.75fr) repeat(2,minmax(210px,1fr));gap:12px;align-items:start}
.panel{min-width:0;background:#111923;border:1px solid #303c4b;border-radius:10px;overflow:hidden}
.caption{padding:8px 10px;color:#c9d5e2;font-size:12px;font-weight:650;display:flex;justify-content:space-between;gap:5px}
canvas{display:block;width:100%;aspect-ratio:1;background:#0b1017;image-rendering:auto}
.metrics{padding:8px 10px;display:grid;gap:5px;font-size:12px}
.metric{display:flex;justify-content:space-between;gap:5px;align-items:center}.value{font-variant-numeric:tabular-nums;font-weight:650}
.good{color:#62e6ad}.bad{color:#ff997c}.note{color:#a5b2c3;font-size:12px;margin-top:14px}
.cross{color:#ff7891}.warning{color:#ff7891;font-size:11px;font-weight:650}
@media(max-width:680px){main{padding:18px 10px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.original{grid-column:1/-1;max-width:220px}.frame{padding:10px}}
.sweep{display:grid;grid-template-columns:repeat(auto-fit,minmax(29px,1fr));gap:4px;margin:8px 0 15px}
.sweep button{border:1px solid #3b4c5e;border-radius:5px;background:#18212c;color:#d4dfeb;font:12px/1.5 system-ui;cursor:pointer;padding:3px}
.sweep button[aria-pressed=true]{border-color:#80c9ff;box-shadow:0 0 0 1px #80c9ff}
.sweep strong{display:block;border-radius:3px;color:#e8f6ff;font-variant-numeric:tabular-nums}
</style></head><body><main>
<div class="kicker">Qwen Image · one-pass analysis</div><h1>Joint prediction gallery</h1>
<p class="sub">Compare both arms against the annotated joints. Errors are measured in original image pixels.</p>
<p class="note" id="heads"></p>
<div class="toolbar">
<label>Method <select id="method"></select></label>
<label>Heatmap <select id="map"><option value="none">Off</option><option value="elbow">Elbow</option><option value="shoulder">Shoulder</option></select></label>
<label><input id="truth" type="checkbox" checked>Annotations</label>
<label><input id="pred" type="checkbox" checked>Predictions</label>
<label><input id="click" type="checkbox" checked>Palm clicks</label>
</div>
<div id="blocks" hidden><div id="score" class="muted"></div><div class="sweep"></div></div>
<div class="legend">
<span><i class="swatch truth ring"></i>Annotation</span>
<span><i class="swatch pred diamond"></i>Prediction</span>
<span><i class="swatch click ring"></i>Palm click</span>
<span class="cross">✕ Cross-arm warning</span>
<span>E · elbow / S · shoulder</span>
<span>Green ≤ 12 px · coral &gt; 12 px</span>
</div><div id="gallery"></div>
<p class="note">Heatmaps use each panel’s own minimum and maximum, including negative scores. Colors show relative intensity within a map and cannot be compared across panels. The image is repeated for each arm.</p>
<p class="note">A cross-arm warning means the prediction is closer to the other arm’s annotation for the same joint than to its own. This can occur within the 12 px threshold.</p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent);
const byId=id=>document.getElementById(id);
if(data.title){
 document.title=data.title+' · Joint predictions';
 document.querySelector('.kicker').textContent=data.title+' · one-pass analysis';
}
if(data.subtitle)document.querySelector('.sub').textContent=data.subtitle;
if(data.heads?.length)byId('heads').textContent='Selected heads · '+data.heads.join('  /  ');
else byId('heads').hidden=true;
const methods=[...new Set(data.frames.flatMap(f=>f.arms.flatMap(a=>Object.keys(a.methods||{}))))];
const select=byId('method');
for(const name of methods){const opt=document.createElement('option');opt.textContent=name;select.append(opt)}
if(methods.includes(data.preferred))select.value=data.preferred;
else if(methods.includes('Paired rank 8'))select.value='Paired rank 8';
const colors={truth:'#62e6ad',pred:'#ffcf63',click:'#f58ce4'};
const images=new Map();
function el(tag,cls,txt){const e=document.createElement(tag);if(cls)e.className=cls;if(txt!==undefined)e.textContent=txt;return e}
function mark(ctx,pt,type,joint){
 if(!pt||pt.length!==2)return;
 const x=pt[0]+.5,y=pt[1]+.5;ctx.save();ctx.strokeStyle=colors[type];ctx.lineWidth=1.8;ctx.shadowColor='#000';ctx.shadowBlur=2;
 ctx.beginPath();
 if(type==='pred'){ctx.moveTo(x,y-4);ctx.lineTo(x+4,y);ctx.lineTo(x,y+4);ctx.lineTo(x-4,y);ctx.closePath()}
 else{ctx.arc(x,y,type==='click'?5:3.5,0,Math.PI*2)}
 ctx.stroke();
 if(joint){ctx.shadowBlur=2;ctx.font='bold 7px system-ui';ctx.fillStyle=colors[type];ctx.fillText(joint==='elbow'?'E':'S',x+5,y-4)}
 ctx.restore();
}
function heat(ctx,arr){
 if(!Array.isArray(arr)||arr.length!==256)return;
 const vals=arr.map(Number),lo=Math.min(...vals),hi=Math.max(...vals);
 if(!Number.isFinite(lo)||!Number.isFinite(hi))return;
 const tmp=document.createElement('canvas');tmp.width=tmp.height=16;
 const t=tmp.getContext('2d'),im=t.createImageData(16,16);
 vals.forEach((v,i)=>{const q=hi===lo?0.5:(v-lo)/(hi-lo);const j=i*4;
 im.data[j]=Math.round(255*q);im.data[j+1]=Math.round(180*q);im.data[j+2]=Math.round(255*(1-q));im.data[j+3]=Math.round(150*q+20)});
 t.putImageData(im,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(tmp,0,0,192,192);
}
function paint(canvas,img,arm,method,others){
 const ctx=canvas.getContext('2d');ctx.setTransform(canvas.width/192,0,0,canvas.height/192,0,0);
 ctx.clearRect(0,0,192,192);if(img.complete&&img.naturalWidth)ctx.drawImage(img,0,0,192,192);
 if(!arm)return;
 const map=byId('map').value;
 if(map!=='none')heat(ctx,method?.[map+'_map']);
 if(byId('truth').checked)for(const joint of ['elbow','shoulder'])mark(ctx,arm[joint],'truth',joint);
 if(byId('pred').checked&&method)for(const joint of ['elbow','shoulder'])mark(ctx,method[joint],'pred',joint);
 if(byId('pred').checked&&method&&others)for(const joint of ['elbow','shoulder']){
  if(crossArm(arm,method,joint,others)){
   const [x,y]=method[joint];ctx.save();ctx.strokeStyle='#ff7891';ctx.lineWidth=2;ctx.shadowColor='#000';ctx.shadowBlur=2;
   ctx.beginPath();ctx.moveTo(x+6,y+2);ctx.lineTo(x+12,y+8);ctx.moveTo(x+12,y+2);ctx.lineTo(x+6,y+8);ctx.stroke();ctx.restore();
  }
 }
 if(byId('click').checked)mark(ctx,arm.palm,'click');
}
function distance(a,b){return a&&b?Math.hypot(a[0]-b[0],a[1]-b[1]):null}
function crossArm(arm,method,joint,others){
 const own=distance(method?.[joint],arm[joint]);
 return own!==null&&others.some(a=>{const d=distance(method?.[joint],a[joint]);return d!==null&&d<own});
}
function canvas(){const c=el('canvas');c.width=c.height=576;return c}
function layerSweep(){
 if(!data.blocks?.length)return;
 const root=byId('blocks'),list=root.querySelector('.sweep');
 root.hidden=false;list.replaceChildren();
 const prefix=select.value.startsWith('Paired ')?'Paired ':'Block ';
 for(const n of data.blocks){
  const name=prefix+n,button=el('button','',String(n));
  let hits=0,count=0;
  for(const frame of data.frames)for(const arm of frame.arms){
   const pred=arm.methods[name];
   if(!pred)continue;
   count++;
   if(['elbow','shoulder'].every(j=>{
    const d=distance(pred[j],arm[j]);
    return d!==null&&d<=12&&frame.arms.every(other=>other===arm||d<distance(pred[j],other[j]));
   }))hits++;
  }
  const value=el('strong','',String(hits));
  value.style.background='rgba(35,160,125,'+(hits/Math.max(1,count))+')';
  button.append(value);button.title=name+' · '+hits+' / '+count+' arms';
  button.setAttribute('aria-label',button.title);
  button.setAttribute('aria-pressed',String(name===select.value));
  button.onclick=()=>{select.value=name;render()};
  list.append(button);
  if(name===select.value)byId('score').textContent='Strict hits on displayed arms · '+hits+' / '+count+'   •   Top row shows block index, bottom row shows hits';
 }
}
function render(){
 layerSweep();
 const root=byId('gallery');root.replaceChildren();
 for(const f of data.frames){
  let img=images.get(f.id);
  if(!img){img=new Image();images.set(f.id,img);img.onload=render;img.src=f.image}
  const section=el('section','frame'),head=el('div','framehead');
  head.append(el('h2','',f.id),el('span','muted',f.arms.length+' arm predictions'));section.append(head);
  const grid=el('div','grid'),orig=el('div','panel original'),c=canvas();
  orig.append(el('div','caption','Source frame'),c);grid.append(orig);paint(c,img);
  [...f.arms].sort((a,b)=>(a.palm?.[1]??0)-(b.palm?.[1]??0)).forEach((a,i)=>{
   const m=a.methods?.[select.value],panel=el('div','panel'),cap=el('div','caption');
   cap.append(el('span','',f.arms.length===2?(i===0?'Upper palm':'Lower palm'):'Arm '+(i+1)),el('span','muted',m?'Joint overlay':'No prediction'));
   const others=f.arms.filter(other=>other!==a);
   const cv=canvas();panel.append(cap,cv);paint(cv,img,a,m,others);
   const metrics=el('div','metrics');
   for(const j of ['elbow','shoulder']){
    const d=distance(a[j],m?.[j]),row=el('div','metric');
    row.append(el('span','',j[0].toUpperCase()+j.slice(1)),el('span','value '+(d===null?'muted':d<=12?'good':'bad'),d===null?'—':d.toFixed(1)+' px'));metrics.append(row);
    if(crossArm(a,m,j,others))metrics.append(el('div','warning','✕ '+j[0].toUpperCase()+j.slice(1)+' closer to other arm'));
   }
   panel.append(metrics);grid.append(panel);
  });
  section.append(grid);root.append(section);
 }
}
for(const id of ['method','map','truth','pred','click'])byId(id).addEventListener('change',render);
render();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path)
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("output_html", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input_json.read_text())
    for frame in data["frames"]:
        path = args.frames_dir / (frame["id"] + ".png")
        frame["image"] = "data:image/png;base64," + base64.b64encode(
            path.read_bytes()
        ).decode("ascii")
    # Escape HTML delimiters so input cannot terminate the JSON script element.
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    args.output_html.write_text(PAGE.replace("__DATA__", payload))


if __name__ == "__main__":
    main()
