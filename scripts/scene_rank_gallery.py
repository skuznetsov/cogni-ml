"""Build a self-contained viewer for paired lever motion rankings."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageChops

MOTIONS = ("near", "far", "translate", "bend")
TILE = 32


def build(root):
    cases = json.loads((root / "cases.json").read_text())
    scores_path = root / "scores.json"
    scores = json.loads(scores_path.read_text())
    models = {**scores["models"], "rigid_gap": scores["controls"]["rigid_gap"]}
    ids = {c["id"] for c in cases}
    if len(ids) != len(cases) or any(set(values) != ids for values in models.values()):
        raise ValueError("Trial IDs in gallery and scores disagree")
    assets = {}

    def store(raw):
        key = hashlib.sha256(raw).hexdigest()
        if key not in assets:
            assets[key] = base64.b64encode(raw).decode("ascii")
        return key

    def png(image):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    sources = {}
    frames = {}

    def source_image(path):
        if path not in sources:
            raw = Path(path).read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (512, 512) or im.format != "PNG":
                    raise ValueError(f"Expected 512 × 512 PNG: {path}")
                rgb = im.convert("RGB")
            sources[path] = (store(raw), rgb)
        return sources[path]

    def patch(source_path, frame_path):
        key = (source_path, frame_path)
        if key in frames:
            return frames[key]
        _, source = source_image(source_path)
        with Image.open(frame_path) as im:
            if im.size != (512, 512) or im.format != "PNG":
                raise ValueError(f"Expected 512 × 512 PNG: {frame_path}")
            frame = im.convert("RGB")
        diff = ImageChops.difference(source, frame)
        tiles = []
        for y in range(0, 512, TILE):
            for x in range(0, 512, TILE):
                box = (x, y, x + TILE, y + TILE)
                if diff.crop(box).getbbox():
                    tiles.append((x, y))
        if not tiles:
            result = None
        else:
            atlas = Image.new("RGB", (512, ((len(tiles) + 15) // 16) * TILE))
            mapping = []
            for i, (x, y) in enumerate(tiles):
                ax, ay = (i % 16) * TILE, (i // 16) * TILE
                atlas.paste(frame.crop((x, y, x + TILE, y + TILE)), (ax, ay))
                mapping.append([x, y, ax, ay])
            result = [store(png(atlas)), mapping]
        frames[key] = result
        return result

    pairs = {}
    for case in cases:
        pair, support, motion = case["pair"], case["support"], case["motion"]
        if (
            support not in MOTIONS[:2]
            or motion not in MOTIONS
            or len(case["frames"]) != 4
        ):
            raise ValueError(f"Invalid case: {case['id']}")
        row = pairs.setdefault(pair, {}).setdefault(support, {})
        if motion in row:
            raise ValueError(f"Duplicate candidate: {pair} {support} {motion}")
        source, _ = source_image(case["source"])
        row[motion] = dict(
            id=case["id"],
            source=source,
            point=case["point"],
            drag=case["drag"],
            frames=[patch(case["source"], p) for p in case["frames"]],
        )
    data = json.dumps(
        dict(
            pairs=pairs,
            models=models,
            summary={m: scores["summary"][m] for m in models},
            assets=assets,
        ),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    (root / "gallery.html").write_text(HTML.replace("__DATA__", data), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Scene Lab · Lever ranking</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f2ec;color:#213630;font:15px/1.45 system-ui,sans-serif}
main{max-width:1600px;margin:auto;padding:30px 3%}h1{font:500 clamp(34px,4vw,60px)/1.05 Georgia,serif;letter-spacing:-.045em;margin:9px 0 12px}
.eyebrow{font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#426d5d;font-weight:700}
p{max-width:90ch;margin:0 0 18px;color:#465c52}button,select{font:inherit;color:inherit;background:white;border:1px solid #aebbb1;border-radius:8px;padding:8px 12px}
button{cursor:pointer}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #328d79;outline-offset:2px}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:22px 0 16px;padding:12px;background:#e4e9df;border-radius:12px}
input[type=range]{accent-color:#226752;flex:1;min-width:100px}#frame{font-variant-numeric:tabular-nums;min-width:86px}
#summary{display:flex;gap:10px;flex-wrap:wrap;margin:0 0 22px}.summary{background:#fff;border:1px solid #d3dcd2;border-radius:10px;padding:10px 14px;flex:1;min-width:190px}
.total{margin-top:8px;padding-top:6px;border-top:1px solid #dde2de;font-variant-numeric:tabular-nums}.summary b,.summary small{display:block}.summary small{color:#4e6358}.good{color:#176344}.bad{color:#a23e30}.neutral{color:#596359}
.row{margin:16px 0 24px;border:1px solid #cbd5ca;border-radius:14px;overflow:hidden;background:#fff}
.rowhead{display:flex;gap:12px;align-items:baseline;justify-content:space-between;padding:12px 16px;background:#e7ebe2}
h2{font:500 24px Georgia,serif;margin:0}.rowhead span,small{color:#53665b}
.scroll{overflow-x:auto}.grid{display:grid;grid-template-columns:repeat(5,minmax(135px,1fr));min-width:740px;gap:10px;padding:12px}
.card{min-width:0;border:1px solid #dbe1d8;border-radius:9px;overflow:hidden;background:#fff}
.card h3{font-size:14px;margin:0;padding:8px 10px;text-transform:capitalize}.picture{position:relative;aspect-ratio:1;background:#273630}
canvas,svg{width:100%;height:100%;display:block}svg{position:absolute;inset:0;pointer-events:none}
.score{padding:5px 9px;border-top:1px solid #e3e8e0;font-size:12px;display:flex;justify-content:space-between;gap:5px;flex-wrap:wrap}
.score b{font-variant-numeric:tabular-nums}.winner{background:#e5f4e8}.miss{background:#fcefe8}.badge{font-size:11px;font-weight:700;padding:2px 6px;border-radius:10px;background:#edf0e9}
footer{border-top:1px solid #cbd5ca;padding-top:12px;color:#506156;font-size:13px}
main.compare{padding:8px 2%;max-width:clamp(750px,calc(250vh - 540px),1500px)}
.compare :is(.eyebrow,h1,p,#summary,.score,footer){display:none}
.compare .controls{margin:0 0 8px;padding:6px 10px}
.compare .row{margin:6px 0}.compare .grid{padding:6px;gap:6px}
.compare .rowhead{padding:4px 12px}.compare h2{font-size:18px}
.compare .card h3{padding:3px 8px;font-size:13px}
@media(max-width:750px){main.compare{max-width:100%}.compare .grid{min-width:650px}}
</style><main>
<div class="eyebrow">Scene Lab / Frozen networks / Motion ranking</div>
<h1>Which motion fits the support?</h1>
<p>Each lever appears with its support near or far. Compare four candidate motions against the same source. The tiles show proposed paths. Scores below each tile rank all four paths, with lower values winning. A correct switch requires choosing the right axis in both rows when comparing just the two rotations.</p>
<div class="controls">
<label for="pick">Lever pair</label><select id="pick"></select>
<button id="prev" aria-label="Previous pair">←</button><button id="next" aria-label="Next pair">→</button>
<button id="play">Play</button><input id="scrub" type="range" min="0" max="4" step="1" value="4" aria-label="Motion frame">
<label><input id="compare" type="checkbox"> Motion only</label>
<label><input id="ghost" type="checkbox"> Overlay start</label>
<span id="frame">Frame 4 / 4</span>
</div>
<div id="summary"></div><div id="rows"></div>
<footer>Qwen and Ideogram score the last frame. HyNomas scores the future latent given four still frames. Rigid fit counts mismatched mask pixels after rotation around a detected gap. Compare values only within a method. Ties earn no win. Scrubbing and the starting overlay affect the preview only.</footer>
</main><script>
const data=__DATA__, motions=['near','far','translate','bend'];
const names={qwen:'Qwen Image 2.1',ideo:'Ideogram 4.6 Dev',hy:'HyNomas',rigid_gap:'Rigid fit'};
const models=Object.keys(data.models).filter(m=>Object.keys(data.models[m]).length), pairs=Object.keys(data.pairs).sort((a,b)=>+a-+b);
const get=id=>document.getElementById(id), pick=get('pick'), scrub=get('scrub');
let ix=0,timer=null,revision=0,shown=-1,views=[];
const cache=new Map();
function load(key){
 if(!cache.has(key)) cache.set(key,new Promise((resolve,reject)=>{
  const im=new Image();im.onload=()=>resolve(im);im.onerror=reject;im.src='data:image/png;base64,'+data.assets[key];
 }));
 return cache.get(key);
}
function el(tag,cls,txt){const n=document.createElement(tag);if(cls)n.className=cls;if(txt!=null)n.textContent=txt;return n}
function loss(model,c){const v=data.models[model][c?.id];return typeof v==='number'&&Number.isFinite(v)?v:null}
function rank(model,row,choices=motions){
 const values=choices.map(m=>[m,loss(model,row?.[m])]);
 if(values.some(v=>v[1]===null))return null;
 const min=Math.min(...values.map(v=>v[1])), best=values.filter(v=>v[1]===min);
 return best.length===1?best[0][0]:'tie';
}
function title(m){return (names[m]||m)+(m==='hy'?' · with history':m==='rigid_gap'?' · geometry':' · endpoint')}
function marker(c){
 const [x,y]=c.point,[dx,dy]=c.drag, angle=Math.atan2(dy,dx)*180/Math.PI;
 const ns='http://www.w3.org/2000/svg',s=document.createElementNS(ns,'svg');
 s.setAttribute('viewBox','0 0 512 512');
 s.innerHTML='<g transform="translate('+Number(x)+' '+Number(y)+') rotate('+angle+')">'+
 ['#173129','#fff'].map((color,i)=>'<g stroke="'+color+'" stroke-width="'+(i?3:6)+'" fill="none"><circle r="40" stroke-dasharray="7 5"/><path d="M0 0 H34 M22 -9 L34 0 L22 9"/></g>').join('')+'</g>';
 return s;
}
async function paint(canvas,c,step,version){
 const g=canvas.getContext('2d'), patch=step?c.frames[step-1]:null;
 const [base,atlas]=await Promise.all([load(c.source),patch?load(patch[0]):Promise.resolve(null)]);
 if(version!==revision)return;
 g.drawImage(base,0,0);
 if(atlas)for(const [x,y,ax,ay] of patch[1])g.drawImage(atlas,ax,ay,32,32,x,y,32,32);
 if(step&&get('ghost').checked){g.save();g.globalAlpha=.32;g.drawImage(base,0,0);g.restore()}
}
function modelSummary(pair){
 const target=get('summary');target.replaceChildren();
 for(const m of models){
  const near=rank(m,pair.near,['near','far']),far=rank(m,pair.far,['near','far']);
  const verdict=!near||!far?'Incomplete':near==='near'&&far==='far'?'Correct switch':near==='far'&&far==='near'?'Reversed switch':near==='tie'||far==='tie'?'Tie in comparison':'No switch';
  const box=el('div','summary');box.append(el('b','',title(m)),el('div',verdict==='Correct switch'?'good':verdict==='Incomplete'?'neutral':'bad',verdict),
   el('small','', 'Near support → '+(near||'—')+' · Far support → '+(far||'—')));
  const all=data.summary[m];box.append(el('small','total',all.switch+'/'+pairs.length+' switches · '+all.wins+'/'+(2*pairs.length)+' four-way wins'));target.append(box);
 }
}
function show(){
 if(!pairs.length)return;
 const version=++revision,pair=data.pairs[pairs[ix]],step=+scrub.value;
 pick.value=ix;get('frame').textContent=step?'Frame '+step+' / 4':'Source · 0 / 4';
 if(shown===ix){for(const [canvas,c,isSource] of views)paint(canvas,c,isSource?0:step,version).catch(()=>{canvas.parentNode.textContent='Frame unavailable'});return}
 shown=ix;views=[];
 modelSummary(pair);const rows=get('rows');rows.replaceChildren();
 for(const support of ['near','far']){
  const row=pair[support];if(!row)continue;
  const section=el('section','row'), head=el('div','rowhead');
  head.append(el('h2','',support==='near'?'Near support':'Far support'),el('span','','Correct motion · '+support));
  section.append(head);const scroll=el('div','scroll'),grid=el('div','grid');scroll.append(grid);section.append(scroll);rows.append(section);
  const winners=Object.fromEntries(models.map(m=>[m,rank(m,row)]));
  for(const motion of ['source',...motions]){
   const c=motion==='source'?Object.values(row)[0]:row[motion],card=el('article','card');
   card.append(el('h3','',({source:'Source · drag',near:'Rotate near',far:'Rotate far',translate:'Translate',bend:'Bend'})[motion]));
   const pic=el('div','picture'),canvas=el('canvas');canvas.width=canvas.height=512;pic.append(canvas);
   if(c){paint(canvas,c,motion==='source'?0:step,version).catch(()=>{canvas.parentNode.textContent='Frame unavailable'});if(motion==='source')pic.append(marker(c));views.push([canvas,c,motion==='source'])}
   card.append(pic);
   if(motion!=='source')for(const m of models){
    const value=loss(m,c),win=winners[m]===motion;
   const line=el('div','score'+(win?(motion===support?' winner':' miss'):''));
    line.append(el('span','',names[m]||m),el('b','',value===null?'—':Number(value.toPrecision(6)).toString()));
    if(win)line.append(el('span','badge '+(motion===support?'good':'bad'),'Winner · '+(motion===support?'correct':'wrong')));
    else if(winners[m]==='tie'&&value!==null&&value===Math.min(...motions.map(k=>loss(m,row[k]))))line.append(el('span','badge','Tied for first'));
    card.append(line);
   }
   grid.append(card);
  }
 }
}
function stop(){if(timer!==null){clearInterval(timer);timer=null}get('play').textContent='Play'}
pairs.forEach((p,i)=>pick.add(new Option('Pair '+p,i)));
pick.onchange=()=>{ix=+pick.value;stop();show()};
get('prev').onclick=()=>{ix=(ix+pairs.length-1)%pairs.length;stop();show()};
get('next').onclick=()=>{ix=(ix+1)%pairs.length;stop();show()};
get('compare').onchange=()=>{document.querySelector('main').classList.toggle('compare',get('compare').checked);window.scrollTo(0,0)};
get('ghost').onchange=show;
scrub.oninput=()=>{stop();show()};
get('play').onclick=()=>{
 if(timer!==null){stop();return}
 if(+scrub.value>=4)scrub.value=0;
 get('play').textContent='Pause';show();
 timer=setInterval(()=>{scrub.value=Math.min(4,+scrub.value+1);show();if(+scrub.value===4)stop()},650);
};
show();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
