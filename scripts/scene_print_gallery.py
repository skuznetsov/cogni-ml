"""Build a local comparison sheet from the scored native runs."""

import argparse
import json
from pathlib import Path

from scene_pivot_trace import read

PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scene Lab · Cloth &amp; print</title>
<style>
*{box-sizing:border-box}body{background:#f7f5ef;color:#192f32;margin:0;font:16px/1.5 -apple-system,BlinkMacSystemFont,sans-serif}
main{width:min(1100px,92vw);margin:2rem auto 4rem}header,.row,.stats,.tools{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #c4ceca;padding-bottom:14px}
.mark{color:#0e6861;font-weight:760;font-size:13px;letter-spacing:2px;text-transform:uppercase}
.mark:before{content:"";display:inline-block;border-radius:50%;background:#c92b38;width:11px;height:11px;margin-right:9px}
h1,h2{font:500 clamp(32px,4vw,48px)/1.1 Georgia,serif;letter-spacing:-1px;margin:26px 0 12px}h2{font-size:32px}
p{color:#4b6060;margin:.5rem 0 1.1rem;max-width:86ch}a{color:#12675e;text-underline-offset:3px}
button,select{font:inherit;color:inherit;background:#fff;border:1px solid #c5ceca;border-radius:9px;padding:8px 12px;max-width:100%}
button{cursor:pointer}button[aria-pressed=true]{color:#fff;background:#155c55;border-color:#155c55}
.tools{justify-content:space-between;margin:20px 0 12px} .row{gap:5px}
.pair,.three,.four{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.three{grid-template-columns:repeat(3,minmax(0,1fr))}.four{grid-template-columns:repeat(4,minmax(0,1fr))}
figure{margin:0;min-width:0}figure a{display:block}img{display:block;width:100%;border-radius:12px;background:#e7ebe7}
figcaption{display:flex;justify-content:space-between;gap:6px;padding:7px 0;font-size:14px;font-weight:600}
small,figcaption span{font-weight:400;color:#586b6a;font-size:13px}.stats{margin:12px 0 0;padding:14px 0;gap:12px 30px;border-block:1px solid #c4ceca}
.stats b{font-size:22px;display:block;font-variant-numeric:tabular-nums}.stats div{font-size:13px}.stats .bad{color:#b33136}
section{border-top:1px solid #c4ceca;margin-top:30px;padding-top:2px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
td,th{text-align:right;padding:9px 4px;border-bottom:1px solid #d7dcd8}td:first-child,th:first-child{text-align:left}
footer{margin-top:30px;font-size:14px}#method{max-width:100%}.table{overflow:auto}
@media(max-width:640px){main{margin-top:1rem}.pair,.three,.four{gap:8px}.three,.four{grid-template-columns:repeat(2,minmax(0,1fr))}figcaption{display:block}figcaption span{display:block}.tools{gap:9px}button,select{font-size:14px;padding:8px} .stats{gap:14px}small{font-size:12px}}
</style><main>
<header><div class="mark">Scene Lab &nbsp; / &nbsp; 63</div><div class="row" id="model"></div></header>
<h1>Cloth, print &amp; ownership</h1>
<p>Compare a single native VAE reconstruction with a local edit. Open a tile for its 512 × 512 PNG. No diffusion step or RGB compositing is used for these edits.</p>
<div class="tools"><select aria-label="Scene" id="scene"><option value="original">Original dress</option><option value="l2-source">Sleeveless control</option><option value="l3-source">Long sleeves</option><option value="challenge">Bag + matching swatch</option></select>
<div class="row" id="action"></div><select id="method" aria-label="Edit method"></select></div>
<div class="pair" id="images"></div><div class="stats" id="stats"></div><p id="note"></p>
<small>Exterior and bag counts compare RGB bytes against the unedited VAE decode. Reconstruction itself changes the input. Dot counts estimate small bright islands. Shadows and merged dots affect them.</small>
<section><h2>Read the field</h2><div id="fields" class="three"></div><p id="fieldnote"></p>
<div id="outlines" class="four"></div><div id="outdata" class="table"></div>
<p id="boundnote"></p></section>
<section><h2>Which skirt belongs to the click?</h2><p>The two candidate patches below the screen have byte-identical input tokens. The torso query must select the connected skirt over a loose patch. Removing the torso tests whether the head prefers the skirt regardless of the click.</p>
<div class="three" id="links"></div><div id="attdata" class="table"></div>
<p id="attnote"></p><div class="pair" id="twins"></div><div id="twdata" class="table"></div>
<p id="revised"></p><p>Each twin scene requires two different decisions. The center click is equidistant from both hems. The two-hop readout routes attention through four candidate waist sites. Covered scenes have ambiguous hidden connections.</p><p id="swap"></p></section>
<section><h2>Same endpoints, different connections</h2>
<p>Only the middle ten token rows change within each triplet. Clicks and both hems stay in place. Both copies share the print. The crossing reverses which skirt belongs to each top.</p>
<div id="cross" class="three"></div><div class="table" id="crossdata"></div>
<p>Each set contains two straight scenes and four crossings. Independent choices must both be right. Joint assignment chooses the higher-scoring of two one-to-one matchings. A constant preference for crossing gets 4/6 while missing every straight scene. The repeat changes only noise.</p>
<p id="crossnote"></p></section>
<footer><a href="scores.json">Edit measurements</a> · <a id="br">Boundary measurements</a> · <a id="ar">Head selection</a> · <a id="tr">Twins</a> · <a id="cr">Crossings</a> · <a id="rr">Repeat</a></footer>
</main><script>
const data=__REPORT__, $=s=>document.getElementById(s);
let k="qwen", op="denser", method="consensus";
function buttons(id,items,selected,run){$(id).replaceChildren();for(const [key,label] of Object.entries(items)){
 let b=document.createElement("button");b.textContent=label;b.setAttribute("aria-pressed",key===selected);b.onclick=()=>{run(key);render()};$(id).append(b)}}
function tile(file,label,extra=""){return '<figure><a href="'+file+'"><img alt="'+label+'" src="'+file+'"></a><figcaption>'+label+'<span>'+extra+'</span></figcaption></figure>'}
function stat(title,val,bad=false){return '<div>'+title+'<b class="'+(bad?'bad':'')+'">'+val+'</b></div>'}
function table(rows){return '<table>'+rows.map((r,i)=>'<tr>'+r.map(s=>i?'<td>'+s+'</td>':'<th>'+s+'</th>').join('')+'</tr>').join('')+'</table>'}
const pct=x=>(100*x).toFixed(1)+'%', hit=v=>v.correct+' / '+v.total;
function render(){
 const n=$("scene").value, orig=n==="original", challenge=n==="challenge", item=data[k], s=item.edits;
 buttons("model",{qwen:"Qwen Image 2.1",ideo:"Ideogram 4.6 Dev"},k,v=>k=v);
 buttons("action",{larger:"Larger",denser:"Denser",sparser:"Sparser"},op,v=>op=v);
 let choices={consensus:"Two latent masks",transport:"Decoder mask only"};
 if(orig)choices.protected="SAM guard";
 if(!challenge){choices.decoded="Learned feature update"; if(op!=="sparser")choices.packed="Compressed write"; if(op==="denser")choices.midpoint="Straight midpoint"}
 if(!(method in choices))method="consensus";
 $("method").replaceChildren(...Object.entries(choices).map(([v,l])=>new Option(l,v,false,v===method)));
 let path=(["packed","midpoint"].includes(method)?"decoded":method)+"/"+n+"-"+(method==="midpoint"?"midpoint":op)+(method==="packed"?"-packed":"");
 let r=s.outputs[path], changed=r.changes, a=s.baselines[n].print["115"], b=r.print["115"];
 $("images").innerHTML=tile(k+"/features/"+n+".png","Unedited decode",a.dots+" islands")+tile(k+"/"+path+".png",choices[method],b.dots+" islands");
 $("stats").innerHTML=stat("Bright area",a.white_area+" → "+b.white_area)+stat("Outside dress",changed.outside_dress,changed.outside_dress>0)+stat("Bag",changed.bag,changed.bag>0)+(challenge?stat("Swatch",changed.swatch,changed.swatch>0):"")+(b.new?stat("New print F1",pct(b.new.f1))+stat("Skirt F1",pct(b.skirt.new.f1)):"");
 $("note").textContent=({consensus:"Transfer local features only where both latent readouts agree on the clicked object. A four-pixel safety margin protects uncertain edges.",transport:"A single click selects a connected component in the final decoder features. Check the neckline against the prior mask.",protected:"The earlier SAM outline limits the feature transfer before the last convolution.",decoded:"The learned update uses a supplied outline. A fixed pigment shift can look too bright in dark folds.",midpoint:"Same supplied outline and update. Insert round marks halfway between neighbors, ignoring local distortion.",packed:"The packed write keeps inactive cells fixed. The full decoder can still change distant pixels."})[method];
 let ref=orig?"original":challenge?"challenge":n.slice(0,2), f=s.readout[n];
 $("fields").innerHTML=tile("frames/"+n+".png","Source input")+(f?tile(k+"/edits/"+n+"-packed.png","Compressed field",pct(f.packed.f1)+" F1")+tile(k+"/edits/"+n+"-field.png","Decoder field",pct(f.feature.f1)+" F1"):tile("masks/challenge-swatch.png","Detached swatch")+tile("masks/challenge-bag.png","Overlapping bag"));
 $("fieldnote").textContent=orig?"The print reference is a brightness proxy inside the earlier SAM outline. No true cloth coordinates are available for this scene.":challenge?"The swatch is copied from the same fabric. Its color and print are insufficient to infer ownership.":"Synthetic targets have known print coordinates. New print F1 excludes the original dots. Skirt F1 covers rows 290 and below.";
 let arms={packed:"Compressed",features:"Decoder",rgb:"RGB control"};
 $("outlines").innerHTML=tile("masks/"+ref+".png",orig?"SAM reference":"True outline")+Object.keys(arms).map(v=>tile(k+"/boundary/"+n+"-"+v+"-clicked.png",arms[v])).join("");
 $("outdata").innerHTML=table([["Click mask","Dress IoU","Edge F1 ±1 px","Bag in dress (px)","Bag IoU"],...Object.keys(arms).map(v=>{let r=item.boundary.arms[v][n];return [arms[v],pct(r.clicked.iou),pct(r.clicked.boundary_f1),r.clicked_bag_pixels,pct(r.metrics.bag.iou)]})]);
 $("boundnote").textContent="Click at (256, 160). Dress scores include dots. Bag IoU uses a separate class. The reference for the original is an estimate. The RGB classifier sees the source, whereas the latent classifiers use the VAE.";
 let att=item.att, site=att.sites[0];
 $("links").innerHTML=tile("links/frames/original-left.png","Skirt left")+tile("links/frames/original-right.png","Skirt right")+tile("links/frames/original-left-blank.png","Top removed");
 $("attdata").innerHTML=table([["Skirt vs swatch","All heads · same query","Chosen head","Top eight"],...[["intact","Held-out pairs"],["blank","Top removed"],["blank_q","Only Q replaced"],["blank_k","Only K replaced"]].map(([key,label])=>[label,hit(att[key].global_selected_query),hit(att[key].single),hit(att[key].top8)])]);
 $("attnote").textContent="Frozen choice from 12 calibration scenes · layer "+site.layer+", head "+site.head+", query "+site.query.replaceAll("_"," ")+". Q/K replacements rescore recorded vectors offline. A correct choice with the top removed can reflect a preference for size or context.";
 $("twins").innerHTML=tile("twins/frames/twins-l2-source-clear-left.png","Two visible paths")+tile("twins/frames/twins-l2-source-covered-left.png","Paths behind screen");
 let t=item.twins;
 $("twdata").innerHTML=table([["Both clicks correct","All heads · bodice","Chosen head","Top eight","Two hops · eight"],...["clear","covered"].map((g,i)=>[i?"Covered":"Visible",...["global_bodice","single","top8","two_hop_top8"].map(key=>t[g][key].both+" / "+t[g][key].count)])]);
 let u=t.recalibrated, q=u.sites[0];
 $("revised").textContent="Re-selecting for two correct clicks on the visible sleeveless pair instead chooses layer "+q.layer+", head "+q.head+". On the long-sleeved pair it gets both clicks right on "+u.clear.single.both+"/2 visible and "+u.covered.single.both+"/2 covered scenes. The examples share the same layout.";
 let z=Object.values(t.swaps), wins=(role,probe)=>z.filter(v=>v[role][probe]>0).length+"/8";
 $("swap").textContent="Center click only, all heads · "+wins("intact","global_bodice")+" intact, "+wins("opposite_q","global_bodice")+" after swapping Q, "+wins("opposite_k","global_bodice")+" after swapping K. An empty wall query at the same x coordinate still gets "+wins("intact","wall")+". The layout gives away the answer.";
 $("cross").innerHTML=["straight","over","under"].map((v,i)=>tile("cross/frames/cross-l3-source-"+v+".png",["Straight","Left top in front","Right top in front"][i])).join("");
 const count=(a,s,m)=>["sleeveless","long_sleeved"].reduce((n,key)=>n+a[key][s][m],0)+" / 6";
 $("crossdata").innerHTML=table([["Same positions","Both correct","Joint","Both · repeat","Joint · repeat"],...[["global_bodice","All heads"],["wall","Wall control"],["first","Chosen head"],["first_top8","First eight"],["minus_wall","All minus wall"],["revised","Twins head"]].map(([s,label])=>[label,...[item.cross,item.repeat].flatMap(a=>["both","ordered"].map(m=>count(a,s,m)))])]);
 $("crossnote").textContent="The first eight heads were selected on skirt versus swatch. The wall subtraction uses each top’s x coordinate at the upper edge. The joint score assumes exactly one skirt per top. Routes and objects repeat across noise draws.";
 $("cr").href="cross/"+k+"/attention.json";$("rr").href="cross/"+k+"/attention-repeat.json";
 $("br").href=k+"/boundary/results.json";$("ar").href="links/"+k+"/attention.json";$("tr").href="twins/"+k+"/attention.json";
}
$("scene").onchange=render;$("method").onchange=e=>{method=e.target.value;render()};render();
</script></html>"""


def build(root):
    scores = read(root / "scores.json")["models"]
    info = {
        k: dict(
            edits=scores[k],
            boundary=read(root / k / "boundary/results.json"),
            att=read(root / "links" / k / "attention.json"),
            twins=read(root / "twins" / k / "attention.json"),
            cross=read(root / "cross" / k / "attention.json"),
            repeat=read(root / "cross" / k / "attention-repeat.json"),
        )
        for k in ("qwen", "ideo")
    }
    (root / "index.html").write_text(
        PAGE.replace(
            "__REPORT__",
            json.dumps(info, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    build(cli.parse_args().root)
