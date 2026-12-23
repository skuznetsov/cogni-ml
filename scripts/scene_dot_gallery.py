"""Generate a self-contained local inspector over the decoded comparisons and scores."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scene_dot_probe import FACTORS, SOURCE, key
from scene_dot_transfer import load_mask, occupancy, pixels, toggle
from scene_pivot_trace import read, save


def spill(root, prior):
    """Check the distant unedited region against each native source reconstruction."""
    if not np.array_equal(
        pixels(root / "frames/original.png"), pixels(prior / "generation/image.png")
    ):
        raise ValueError("Different source scene")
    bag = np.asarray(Image.open(prior / "regions/masks/009.png"), bool)
    if not bag.any() or (occupancy(bag) * occupancy(load_mask(root, 0))).any():
        raise ValueError("The control must occupy separate packed cells")
    results = {}
    for kind in ("qwen", "ideo"):
        folder = root / kind / "decoded"
        base = pixels(folder / "original.png")
        results[kind] = {}
        for factor in FACTORS:
            delta = abs(pixels(folder / f"original-{factor}-local.png") - base)[bag]
            results[kind][factor] = dict(
                mae=float(delta.mean()),
                maximum=int(delta.max()),
                changed=int((delta > 0).any(-1).sum()),
                area=int(bag.sum()),
            )
    save(root / "spill.json", results)
    return results


def build(root, prior):
    data = {}
    for kind in ("qwen", "ideo"):
        folder = root / kind
        data[kind] = {label: read(folder / (label + ".json")) for label in ("transfer", "patch")}
        features = {**read(folder / "encoding.json"), **read(folder / "attention.json")}
        data[kind]["features"] = {
            label: {k: r[k] for k in ("rank", "correct", "matched_order", "original")}
            for label, r in features.items()
            if label.endswith("_mean")
        }
    targets = {
        key(i, SOURCE): {attr: key(i, toggle(SOURCE, j)) for j, attr in enumerate(FACTORS)}
        for i in (2, 3)
    }
    payload = json.dumps(
        dict(models=data, targets=targets, spill=spill(root, prior)), allow_nan=False
    ).replace("<", "\\u003c")
    (root / "index.html").write_text(PAGE.replace("__DATA__", payload))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene Lab · Reading and editing dots</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f2;color:#192d32;font:15px/1.5 system-ui,sans-serif}
main{max-width:1340px;margin:auto;padding:28px}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.04em;line-height:1.1;margin:12px 0}
h2{font-size:20px;margin:24px 0 10px}p{max-width:88ch;margin:8px 0}a{color:#146861}
header,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{font-size:14px;color:#365c61}header strong{letter-spacing:.09em}
nav{justify-content:flex-start;margin:22px 0 14px}
label{display:grid;gap:5px;font-size:12px;font-weight:600;color:#475960}
select{font:500 15px system-ui;color:#123f43;background:white;padding:11px 12px;border-radius:8px;border:1px solid #bccbc9;min-width:204px;max-width:100%}
#views{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(218px,100%),1fr));gap:12px}
figure{margin:0;background:white;border:1px solid #dae1df;border-radius:10px;overflow:hidden;min-width:0}
figure img{display:block;width:100%;height:auto}figcaption{padding:12px}figcaption span,small{display:block;font-size:13px;color:#546368}
#note{border-left:3px solid #278079;background:#e1eeea;padding:10px 14px;margin:16px 0;max-width:none}
.table{overflow:auto;border-radius:10px;background:white;border:1px solid #dae1df}
table{font-size:14px;border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:10px 13px;border-bottom:1px solid #edf0f0}th{font-weight:600}td:first-child,th:first-child{text-align:left}
#files{margin-top:20px;display:flex;flex-wrap:wrap;gap:12px} @media(max-width:600px){main{padding:16px}select,label{width:100%}}
</style><main>
<header><strong>SCENE LAB / 62</strong><a href="bag/index.html">Inspect the handbag and hanger captions →</a></header>
<h1>Can we edit what we can read?</h1>
<p>Two unseen silhouettes, one generated scene. The edit receives the source encoding and a mask. Paired targets are reserved for scoring. Select an image to inspect its native 512 × 512 pixels.</p>
<nav><label>Native model<select id="model"><option value="qwen">Qwen Image 2.1</option><option value="ideo">Ideogram 4.6 Dev</option></select></label>
<label>Source<select id="source"><option value="l2-0001">Sleeveless · held out</option><option value="l3-0001">Long sleeves · held out</option><option value="original">Generated dress · exploratory</option></select></label>
<label>Requested change<select id="factor"><option value="fabric">Red fabric → blue</option><option value="ink">White dots → yellow</option><option value="radius">Larger dots</option><option value="density">Sparser dots</option></select></label></nav>
<div id="views"></div>
<p id="note"></p>
<small>Gain = reduction in RGB distance to the decoded target inside the silhouette. Negative values mean greater error. Exterior MAE is measured against the source decode in 8-bit intensity units. Shuffled channels match the norm of the local update.</small>
<div id="branch"></div>
<h2>Readout on 32 held-out controls</h2>
<p>All rows use 48 interior tokens. The last two columns compare eight pairs with identical RGB histograms, swapping small dense dots for large sparse dots. Ties earn no credit.</p>
<div class="table"><table><thead><tr><th>Mean feature</th><th>Rank</th><th>Fabric</th><th>Ink</th><th>Size</th><th>Density</th><th>Size order</th><th>Density order</th></tr></thead><tbody id="scores"></tbody></table></div>
<p id="original"></p>
<div id="files"></div></main>
<script>
const {models,targets,spill}=__DATA__;
const el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(Math.abs(x)<0.01 ? 3 : 1)+'%';
function update(){
 const m=el('model').value,s=el('source').value,k=el('factor').value,r=models[m],z=r.transfer[s][k],target=targets[s]?.[k];
 function image(file,name,text){
   const url=m+'/decoded/'+file+'.png';
   return '<figure><a href="'+url+'"><img src="'+url+'" alt="'+name+'"></a><figcaption><b>'+name+'</b><span>'+text+'</span></figcaption></figure>';
 }
 let views=image(s,'Source','Unedited VAE decode');
 if(target)views+=image(target,'Paired target','Reference for scoring only');
 for(const [mode,label] of [['mean','One direction'],['local','Local map'],['shuffle','Shuffled control']]){
   const a=z[mode];views+=image(s+'-'+k+'-'+mode,label,(target?'Gain '+pct(a.rgb_gain)+' · ':'')+'Exterior MAE '+a.outside_mae.toFixed(2));
 }
 el('views').innerHTML=views;
 const white=z.local.white,bag=spill[m][k];
 el('note').textContent=!target?'No paired target for the generated image. The starting size and density are assumed. The local map also changed '+bag.changed+' of '+bag.area+' decoded bag pixels (MAE '+bag.mae.toFixed(2)+') despite disjoint latent cells.':
 white?'White coverage on newly required ink pixels was '+pct(white.before.new.white)+' before the edit, '+pct(white.edit.new.white)+' with the local map and '+pct(white.target.new.white)+' in the target. Check placement even when RGB error falls.':
 'The local map uses a rank-32 fit per edit learned on the calibration outline. It may change the other color or spill beyond the mask.';
 const a=r.patch[s]?.[k];
 el('branch').innerHTML=a?'<h2>Separate attention intervention · block '+a.mean.site+'</h2><p>One denoiser evaluation. Latent distance gain on the 48 patched tokens was <b>'+pct(a.mean.gain)+'</b> for the mean direction and '+pct(a.shuffle.gain)+' for the shuffled control. These are separate from the VAE images above.</p>':'';
 const labels={rgb_mean:'RGB',vae_mean:'Packed VAE',input_mean:'Noisy input',attn18_mean:'Attention 18',attn0_mean:'Attention 0',attn5_mean:'Attention 5'};
 el('scores').innerHTML=Object.entries(r.features).map(([key,x])=>'<tr><td>'+labels[key]+'</td><td>'+x.rank+'</td>'+x.correct.map(v=>'<td>'+v+'/32</td>').join('')+x.matched_order.map(v=>'<td>'+v+'/8</td>').join('')+'</tr>').join('');
 el('original').textContent='Generated scene · packed VAE sign prediction: '+(r.features.vae_mean.original[0]>0?'blue':'red')+' fabric, '+(r.features.vae_mean.original[1]>0?'yellow':'white')+' dots. Visible source: red and white.';
 el('files').innerHTML='<a href="frames/'+s+'.png">Source pixels</a>'+['encoding','attention','transfer','patch'].map(t=>'<a href="'+m+'/'+t+'.json">'+t+'.json</a>').join('');
}
document.querySelectorAll('select').forEach(e=>e.onchange=update);update();
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("prior", type=Path)
    args = cli.parse_args()
    build(args.root, args.prior)
