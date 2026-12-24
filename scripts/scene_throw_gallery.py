"""Build an offline Russian-language scene-throw comparison gallery."""

import argparse
import hashlib
import json
from pathlib import Path

MODELS = ("qwen", "ideo")
PHASES = ("held", "release", "rising", "apex", "falling", "impact")
SWAPS = tuple(
    f"{b}-{p}" for b in ("attn", "ffn", "stream") for p in (*PHASES[1:], "random")
) + ("replay", "attn-self", "ffn-self", "stream-held")
IMAGES = ("roundtrip", *PHASES, *SWAPS)


def extract_stills(root, clip, frames):
    """Recover review frames sequentially from the published MP4, never a sampler preview."""
    import cv2

    folder = root / "stills"
    folder.mkdir(exist_ok=True)
    selected = {n for n, _ in frames}
    pictures = {}
    reader = cv2.VideoCapture(str(root / clip))
    try:
        for i in range(max(selected, default=-1) + 1):
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Missing frame {i} in {clip}")
            if i in selected:
                stem = clip.split("/")[0].split(".")[0]
                dest = folder / f"{stem}-{i:03}.png"
                if not cv2.imwrite(str(dest), frame):
                    raise OSError(f"Cannot save {dest}")
                pictures[i] = dest.relative_to(root).as_posix()
    finally:
        reader.release()
    return pictures


def load(root):
    data = {}
    for model in MODELS:
        folder = root / model
        profile = json.loads((folder / "profile.json").read_text())
        sites = json.loads((folder / "sites.json").read_text())
        metrics = json.loads((folder / "metrics.json").read_text())
        if tuple(profile["phases"]) != PHASES:
            raise ValueError(f"{model}: unexpected phases")
        for branch in ("attn", "ffn"):
            rows = profile["branches"][branch]["sites"]
            if len(rows) != profile["layers"] or any(
                r["layer"] != i for i, r in enumerate(rows)
            ):
                raise ValueError(f"{model}: incomplete {branch} layers")
        data[model] = {
            "profile": profile,
            "spatial": json.loads((folder / "spatial.json").read_text()),
            "order": json.loads((folder / "order.json").read_text()),
            "sites": sites,
            "metrics": metrics,
            "source": (folder / "source.png").is_file(),
            "images": [
                s for s in IMAGES if (folder / "decoded" / (s + ".png")).is_file()
            ],
        }
    data["videos"] = [
        p
        for p in ("hy/throw.mp4", "film/throw.mp4", "reference.mp4")
        if (root / p).is_file()
    ]
    # Notes belong to a reviewed render only. Never reuse them on a new seed.
    data["review"] = {}
    review = root / "review.json"
    if review.exists():
        for clip, note in json.loads(review.read_text()).items():
            if clip not in data["videos"]:
                raise ValueError("Unknown reviewed clip")
            with (root / clip).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != note["sha256"]:
                    raise ValueError("Review belongs to another render")
            last = 149 if clip == "reference.mp4" else 119
            for frame, label in note["frames"]:
                if type(frame) is not int or not 0 <= frame <= last or not label:
                    raise ValueError("Invalid frame bookmark")
            note["stills"] = extract_stills(root, clip, note["frames"])
            data["review"][clip] = note
    return data


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><title>Бросок камня · Scene Lab</title>
<style>
:root{color-scheme:light;--ink:#203139;--muted:#53646b;--paper:#f4f1e9;--card:#fffefa;--line:#ccd3ca;--accent:#185e59;--soft:#e4f0e9;--orange:#ae571c}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1440px;margin:auto;padding:24px clamp(14px,3vw,42px) 64px}
header{border-bottom:1px solid var(--line);padding:8px 0 18px}.eyebrow{font-size:12px;letter-spacing:.16em;text-transform:uppercase;font-weight:750;color:var(--accent)}
h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.12;letter-spacing:-.025em}
h1{font-size:clamp(36px,5.5vw,68px);margin:12px 0 8px}h2{font-size:clamp(27px,3.4vw,42px);margin:0 0 8px}
h3{font-size:18px;margin:0 0 8px}p{margin:6px 0 12px;color:var(--muted)}section{margin-top:32px}
nav,.toolbar,.chips{display:flex;align-items:center;flex-wrap:wrap;gap:8px}.toolbar{margin:15px 0}.label{font-size:12px;font-weight:700;color:var(--muted)}
button,select,input{font:inherit;color:inherit}button,select{border:1px solid var(--line);border-radius:9px;background:var(--card);padding:7px 12px}
button{cursor:pointer}button:hover,select:hover{border-color:var(--accent)}button[aria-pressed=true]{background:var(--accent);color:white;border-color:var(--accent)}
button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid #c56b20;outline-offset:2px}
a{color:var(--accent)}.panel,.card{background:var(--card);border:1px solid var(--line);border-radius:16px;min-width:0}
.panel{padding:clamp(12px,2vw,22px)}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:12px}
.compare{grid-template-columns:repeat(auto-fit,minmax(min(275px,100%),1fr))}
.card{padding:9px;overflow:hidden}.card button.image{display:block;width:100%;border:0;padding:0;overflow:hidden;border-radius:10px;background:#e1e3dc}
.card img{width:100%;height:auto;display:block;aspect-ratio:1;object-fit:contain}.caption{padding:8px 3px 2px;font-weight:650}
.small{font-size:12px;color:var(--muted)}.metric{display:grid;grid-template-columns:1fr auto;gap:2px 10px;padding:7px 3px 0;font-size:12px;font-variant-numeric:tabular-nums;color:var(--muted)}
.metric b{color:var(--ink);font-weight:650}.note{border-left:4px solid var(--orange);padding:7px 12px;margin:14px 0;background:#fff6e8;border-radius:0 8px 8px 0}
.branches{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:14px}
.chart{width:100%;display:block;overflow:visible}.chart text{font-family:inherit;font-size:11px;fill:var(--muted)}
.chart .point{cursor:pointer}.chart .point:focus{outline:none;stroke:#c56b20;stroke-width:3}
.scroll{overflow-x:auto}.heat{border-collapse:separate;border-spacing:3px;width:100%;font-size:11px;font-variant-numeric:tabular-nums}
.heat td,.heat th{text-align:center;padding:4px 3px;white-space:nowrap}.heat td{border-radius:4px;min-width:28px}
.heat button{border:0;background:transparent;padding:0 2px;border-radius:3px;color:inherit;font-size:inherit}
.heat tr.active th{color:var(--accent);font-weight:800}.legend{display:flex;gap:7px;align-items:center;color:var(--muted);font-size:11px;margin:6px 0}
.ramp{width:90px;height:8px;border-radius:8px;background:linear-gradient(90deg,#f1f2e9,#17635b)}
.ramp.div{background:linear-gradient(90deg,#a24e35,#f4f2e9,#17635b)}
.detail{border-top:1px solid var(--line);padding-top:12px;margin-top:12px}.matrices{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(190px,100%),1fr));gap:10px}
.pill{display:inline-block;background:var(--soft);color:var(--accent);border-radius:20px;padding:3px 9px;font-size:12px}
dialog{border:1px solid var(--line);border-radius:14px;background:var(--card);color:var(--ink);width:min(96vw,1200px);max-width:96vw;max-height:94vh;padding:14px}
dialog::backdrop{background:#15242ac9}.modalbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px}.modalbar strong{margin-right:auto}
.zoomarea{overflow:auto;max-height:75vh;background:#dfe3db;text-align:center}.zoomarea img{display:block;max-width:none;margin:auto}
video{width:min(100%,450px);border-radius:10px;background:#1e2b31}.video-grid{display:flex;gap:15px;flex-wrap:wrap}.video-grid>div{flex:1;min-width:min(270px,100%)}.video-grid .toolbar{margin:8px 0}
.video-grid>div{border-top:4px solid var(--accent);padding-top:12px}.video-grid>div.real{border-color:var(--orange)}
.real .eyebrow{color:#924513}.story{margin-top:18px;padding-top:15px;border-top:1px solid var(--line)}
.stills{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
.stills button{border:0;display:block;padding:0;width:100%;background:#1a262c;overflow:hidden}
.stills img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain}
.stills .square img{aspect-ratio:1}
.stills a{display:inline-block;margin-top:5px;font-size:13px}
@media(max-width:650px){.stills{grid-template-columns:repeat(2,minmax(0,1fr))}}
.video-grid button{font-size:13px;padding:5px 8px}
.video-grid output{font-variant-numeric:tabular-nums;font-size:13px}
.video-grid video{display:block;aspect-ratio:16/9;object-fit:contain;width:100%;background:#18262b}
button:disabled{opacity:.45;cursor:default}
.field{position:relative;background:#193439;aspect-ratio:1;overflow:hidden;border-radius:9px}
.field img{opacity:.83}.field canvas{position:absolute;inset:0;width:100%;height:100%}.mapTitle{min-height:40px;display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:5px;flex-wrap:wrap}
[hidden]{display:none!important}
</style></head><body><main>
<header><div class="eyebrow">Scene Lab · исследование движения</div>
<h1>Бросок камня</h1><p>Шесть фаз, один исходный кадр. Сравнение внутренних ответов и подстановок выходов attention и FFN.</p>
<div class="chips"><span class="pill">σ 0,35</span><span class="pill">seed 9017</span><span class="pill">1024 токена изображения</span><span class="pill">Один вызов денойзера на фазу</span><a id="filmLink" class="pill" href="#videoSection" hidden>К видео ↓</a></div></header>
<div class="toolbar"><span class="label">Модель</span><nav id="models" aria-label="Модель"></nav></div>
<section><h2>Исходный кадр и фазы</h2><p>Выберите фазу для просмотра. Нажмите на изображение для увеличения.</p>
<div class="toolbar"><span class="label">Фаза</span><nav id="phases" aria-label="Фаза"></nav></div><div class="cards compare" id="phaseCards"></div></section>
<section id="videoSection" hidden><h2>Бросок в движении</h2><p>В исходной съёмке камень скачет по воде. HyNomas получил только один кадр в первом опыте и только текст во втором. Для обеих генераций заданы высота 1,5 м и скорость 6 м/с вправо и 7,5 м/с вверх. В описании второго ролика камень оранжевый. Исходная съёмка замедлена.</p>
<p>Если виден отрыв, остановите ролик и отметьте этот кадр. Время до вершины и удара рассчитано для полёта без сопротивления воздуха. Кнопки переходят к расчётным кадрам. Они не подтверждают, что камень там появился.</p><div class="video-grid" id="videos"></div><div id="stories"></div></section>
<section><h2>Где изменился отклик</h2>
<p>Цвет показывает длину изменения вектора каждого токена относительно удержания. Шкала у каждой карты своя. Белая рамка отмечает максимум. Он может приходиться на фон, кисть или блик.</p>
<div class="toolbar" id="mapPhases"></div><div class="cards compare" id="maps"></div>
<p id="pathNote"></p></section>
<section><h2>Подстановки и контроль</h2>
<p>Удержание служит базой. Подстановка берёт ответ выбранной ветви из другой фазы. Случайный контроль сохраняет величину изменения по строкам с учётом округления.</p>
<div class="note">Проекция показывает коэффициент вдоль вектора «удержание → вершина». Она не измеряет движение камня. Различия на изображении требуют отдельной оценки.</div>
<div class="toolbar"><label class="label" for="swap">Сравнить с удержанием</label><select id="swap"></select></div>
<div class="cards compare" id="patchCards"></div>
<details style="margin-top:14px"><summary>Все подстановки и контроли</summary><div class="cards compare" id="allPatches"></div></details></section>
<section><h2>Ответ по слоям</h2><p>Выберите слой на графике или в списке. Индексы слоёв начинаются с нуля.</p>
<div class="branches" id="branchCards"></div><div class="panel" style="margin-top:14px" id="cleanCard"></div></section>
<section><h2>Как читать</h2>
<p>RMS-контраст усредняет квадраты отклонений от среднего по шести фазам. Косинусы фаз вычислены после центрирования по фазам. Расстояния и переходы используют исходные разности. Пустой косинус означает нулевую норму. Выбор слоя основан на отношении нормы разности «вершина − удержание» к сумме норм двух ответов.</p>
<p>MAE измеряет среднюю абсолютную ошибку относительно удержания, фоновая MAE — в верхних 150 строках кадра. RMS латента относится к разности с удержанием. Эти показатели описывают ответ данной пробы. Каждая фаза рассчитана независимо. Один кадр и один seed ограничивают обобщение.</p>
<p>Источник и адаптации — <a href="https://commons.wikimedia.org/wiki/File:Rock_skipping_in_slow_motion2.webm">Rock skipping in slow motion2</a>, TonyRaccoon, <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>. Кадр обрезан и преобразован.</p></section>
</main>
<dialog id="viewer" aria-label="Увеличенный просмотр"><div class="modalbar"><strong id="zoomTitle"></strong>
<label>Масштаб <input type="range" id="zoom" min="1" max="4" step=".25" value="1"></label>
<span id="zoomValue">1×</span><a id="original" target="_blank" rel="noopener">Оригинал ↗</a><button id="close">Закрыть</button></div>
<div class="zoomarea"><img id="zoomImg" alt=""></div></dialog>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("data").textContent);
const phases=["held","release","rising","apex","falling","impact"];
const phaseNames=["Удержание","Отпускание","Подъём","Вершина","Падение","Удар"];
const models={qwen:"Qwen Image 2.1",ideo:"Ideogram 4.6 Dev"};
const labels={source:"Исходный кадр",roundtrip:"Проход VAE",
 ...Object.fromEntries(phases.map((p,i)=>[p,phaseNames[i]]))};
for (const [b,caption] of [["attn","Attention"],["ffn","FFN"],["stream","Все слои"]]) {
 for (let i=1;i<6;i++) labels[b+"-"+phases[i]]=caption+" · "+phaseNames[i].toLowerCase();
 labels[b+"-random"]=caption+" · случайные знаки";
 labels[b+"-"+(b==="stream"?"held":"self")]=caption+" · замена на себя";
}
labels.replay="Повтор без вмешательства";
let model="qwen",phase=3,swap="attn-apex";
const layer={attn:data.qwen.sites.attn,ffn:data.qwen.sites.ffn};
const metric={attn:"normalized_response",ffn:"normalized_response"};
const heatMode={attn:"held_distance",ffn:"held_distance"};
const $=id=>document.getElementById(id);
function el(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e}
function button(text,action,pressed){const b=el("button",text);b.type="button";if(pressed!==undefined)b.setAttribute("aria-pressed",String(pressed));b.onclick=action;return b}
function fmt(x){return typeof x==="number"&&Number.isFinite(x)?(x===0?"0":Math.abs(x)<.001?x.toExponential(2):x.toPrecision(4)):"—"}
function path(stem){return stem==="source"?model+"/source.png":model+"/decoded/"+stem+".png"}
function available(stem){return stem==="source"?data[model].source:data[model].images.includes(stem)}
function zoomOpen(stem){
 const img=$("zoomImg");img.src=path(stem);img.alt=labels[stem];$("zoomTitle").textContent=models[model]+" · "+labels[stem];
 $("original").href=path(stem);$("zoom").value=1;$("viewer").showModal();resizeZoom();
}
function resizeZoom(){const z=Number($("zoom").value),img=$("zoomImg");
 const base=Math.min($("viewer").clientWidth-32,window.innerHeight*.72,img.naturalWidth||1024);
 img.style.width=(base*z)+"px";$("zoomValue").textContent=z+"×";
}
$("zoom").oninput=resizeZoom;$("zoomImg").onload=resizeZoom;$("close").onclick=()=>$("viewer").close();
function imageCard(stem){
 const c=el("article",undefined,"card");
 if(!available(stem)){c.append(el("div",labels[stem]+" · недоступно","small"));return c}
 const b=button("",()=>zoomOpen(stem));b.className="image";b.setAttribute("aria-label","Увеличить · "+labels[stem]);
 const img=el("img");img.src=path(stem);img.alt=labels[stem];img.loading="lazy";b.append(img);c.append(b,el("div",labels[stem],"caption"));
 const m=data[model].metrics[stem];
 if(m){const box=el("div",undefined,"metric");
  for(const [key,name] of [["projection","Проекция"],["mae","MAE"],["background_mae","MAE фона"],["latent_rms","RMS латента"]]){
   box.append(el("span",name),el("b",fmt(m[key])));
  }if(m.identical!==undefined)box.append(el("span","Латент как при удержании"),el("b",m.identical?"Да":"Нет"));
  if(stem.includes("-")&&m.donor_identical!==undefined){
   box.append(el("span","Латент совпал с донором"),el("b",m.donor_identical?"Да":"Нет"));
   box.append(el("span","PNG совпал с донором"),el("b",m.donor_png_identical?"Да":"Нет"));
  }
  c.append(box);
 }return c;
}
function renderCards(){
 $("phaseCards").replaceChildren(...["source","roundtrip",phases[phase]].map(imageCard));
 const candidates=["apex",...data[model].images.filter(s=>s.includes("-")||s==="replay")];
 if(!candidates.includes(swap))swap=candidates[0];
 const pick=$("swap");pick.replaceChildren(...candidates.map(s=>{const o=el("option",labels[s]);o.value=s;return o}));
 pick.value=swap;pick.onchange=()=>{swap=pick.value;renderCards()};
 $("patchCards").replaceChildren(...["held",swap].filter(Boolean).map(imageCard));
 $("allPatches").replaceChildren(...["held",...candidates].filter(available).map(imageCard));
}
function svg(tag,attrs,text){const e=document.createElementNS("http://www.w3.org/2000/svg",tag);
 for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e}
function linePlot(values,active,onSelect){
 const s=svg("svg",{viewBox:"0 0 500 155",class:"chart",role:"img","aria-label":"Кривая по слоям"});
 const max=Math.max(...values.filter(v=>Number.isFinite(v)),1e-20),x=i=>42+442*i/Math.max(1,values.length-1),y=v=>121-103*v/max;
 for(let i=0;i<4;i++){let v=max*i/3,Y=y(v);s.append(svg("line",{x1:42,x2:484,y1:Y,y2:Y,stroke:"#dce1d9"}),svg("text",{x:37,y:Y+4,"text-anchor":"end"},fmt(v)))}
 s.append(svg("polyline",{points:values.map((v,i)=>x(i)+","+y(v||0)).join(" "),fill:"none",stroke:"#185e59","stroke-width":2}));
 values.forEach((v,i)=>{const p=svg("circle",{cx:x(i),cy:y(v||0),r:i===active?5.5:3.2,fill:i===active?"#ae571c":"#185e59",class:"point",tabindex:0,role:"button","aria-label":"Слой "+i+" "+fmt(v)});
 p.onclick=()=>onSelect(i);p.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();onSelect(i)}};s.append(p);
 if(i%4===0||i===values.length-1)s.append(svg("text",{x:x(i),y:143,"text-anchor":"middle"},i));});return s;
}
function color(t,div){t=Math.max(0,Math.min(1,t));let a,b,u;
 if(div){a=t<.5?[162,78,53]:[244,242,233];b=t<.5?[244,242,233]:[23,99,91];u=t<.5?t*2:(t-.5)*2}
 else{a=[241,242,233];b=[23,99,91];u=t}
 return "rgb("+a.map((n,i)=>Math.round(n+(b[i]-n)*u)).join(",")+")";
}
function matrix(rows,rowNames,colNames,opts={}){
 const vals=rows.flat().filter(v=>typeof v==="number"&&Number.isFinite(v));
 const lo=opts.div?-1:0,hi=opts.div?1:Math.max(...vals,1e-20);
 const wrap=el("div",undefined,"scroll"),tbl=el("table",undefined,"heat"),head=el("tr");
 head.append(el("th",""));colNames.forEach(n=>head.append(el("th",n)));tbl.append(head);
 rows.forEach((row,i)=>{const tr=el("tr");if(i===opts.active)tr.className="active";
 const th=el("th",rowNames[i]);if(opts.select)th.replaceChildren(button(rowNames[i],()=>opts.select(i)));
 tr.append(th);row.forEach((v,j)=>{const td=el("td",fmt(v));if(typeof v==="number"){
  const t=(v-lo)/(hi-lo);td.style.background=color(t,opts.div);
  td.style.color=(t>.72||(opts.div&&t<.18))?"white":"#203139";
 }else td.style.background="#e5e6df";
 td.title=rowNames[i]+" · "+colNames[j]+": "+fmt(v);tr.append(td)});tbl.append(tr)});wrap.append(tbl);return wrap;
}
function legend(div){const e=el("div",undefined,"legend");e.append(el("span",div?"−1":"0"),el("span","","ramp"+(div?" div":"")),el("span",div?"+1":"макс."));return e}
function details(s){
 const group=el("div",undefined,"matrices");
 for(const [name,field,div,names] of [
  ["Косинус фаз","phase_cosine",true,phaseNames],
  ["RMS-расстояние","phase_distance",false,phaseNames],
  ["Косинус переходов","transition_cosine",true,phaseNames.slice(0,-1).map((n,i)=>String(i+1))]
 ]){
  const pane=el("div");pane.append(el("h3",name),legend(div),matrix(s[field],names,names,{div}));group.append(pane);
 }
 const curve=el("div");curve.append(el("h3","RMS по фазам"),linePlot(s.phase_rms,phase,i=>{phase=i;render()}),
  el("p","Соседние переходы · "+s.adjacent_rms.map(fmt).join(" / "),"small"));group.append(curve);return group;
}
function selectBox(options,value,change){
 const s=el("select");for(const [v,n] of options){const o=el("option",n);o.value=v;s.append(o)}
 s.value=value;s.onchange=()=>change(s.value);return s;
}
function branchCard(branch){
 const sites=data[model].profile.branches[branch].sites,card=el("article",undefined,"panel");
 card.append(el("h3",branch==="attn"?"Внимание":"FFN"),el("span","Слой подстановки "+data[model].sites[branch],"pill"));
 const bar=el("div",undefined,"toolbar");
 bar.append(selectBox([["normalized_response","Нормированный ответ"],["rms_contrast","RMS-контраст"],
  ["held_apex_rms","RMS: удержание → вершина"]],metric[branch],v=>{metric[branch]=v;renderBranches()}));card.append(bar);
 card.append(linePlot(sites.map(s=>s[metric[branch]]),layer[branch],i=>{layer[branch]=i;renderBranches()}));
 const hb=el("div",undefined,"toolbar");
 hb.append(el("span","Карта по слоям","label"),selectBox([["held_distance","Расстояние от удержания"],
  ["phase_rms","RMS каждой фазы"]],heatMode[branch],v=>{heatMode[branch]=v;renderBranches()}));card.append(hb,legend(false));
 card.append(matrix(sites.map(s=>s[heatMode[branch]]),sites.map(s=>String(s.layer)),phaseNames,
  {active:layer[branch],select:i=>{layer[branch]=i;renderBranches()}}));
 const detail=el("div",undefined,"detail"),lt=el("div",undefined,"toolbar");
 lt.append(el("span","Подробности","label"),selectBox(sites.map(s=>[s.layer,"Слой "+s.layer]),layer[branch],
  v=>{layer[branch]=Number(v);renderBranches()}));detail.append(lt,details(sites[layer[branch]]));card.append(detail);return card;
}
function fieldCard(b,shown){
 const d=data[model],response=d.spatial[phases[shown]][b],m=b==="clean"?response:response[layer[b]];
 const card=el("article",undefined,"card"),title=el("div",undefined,"mapTitle");
 title.append(el("strong",b==="attn"?"Attention":b==="ffn"?"FFN":"Выход денойзера"));
 if(b!=="clean")title.append(selectBox(response.map((_,i)=>[i,"Слой "+i]),layer[b],v=>{layer[b]=Number(v);renderBranches()}));
 const map=el("div",undefined,"field"),img=el("img"),canvas=el("canvas");
 img.src=path("source");img.alt="Исходный кадр";canvas.width=512;canvas.height=512;
 const ctx=canvas.getContext("2d");
 for(let i=0;i<m.level.length;i++){
  const c=m.level[i]/255;
  ctx.fillStyle="rgba(255,"+Math.floor(85+160*c)+",16,"+(c**.82*.9)+")";
  ctx.fillRect(16*(i%32),16*Math.floor(i/32),16,16);
 }
 if(m.token!==null){
  const x=16*(m.token%32),y=16*Math.floor(m.token/32);
  ctx.lineWidth=4;ctx.strokeStyle="#122634";ctx.strokeRect(x,y,16,16);
  ctx.lineWidth=2;ctx.strokeStyle="#fff";ctx.strokeRect(x,y,16,16);
 }
 map.append(img,canvas);
 const info=el("div","Максимум "+fmt(m.peak)+"  ·  среднее "+fmt(m.mean),"caption");
 const extra=el("div","Наведите курсор на карту для просмотра ячейки.","small");
 canvas.onpointermove=e=>{
   const r=canvas.getBoundingClientRect(),x=Math.floor(32*(e.clientX-r.left)/r.width),y=Math.floor(32*(e.clientY-r.top)/r.height);
   if(x>=0&&x<32&&y>=0&&y<32)extra.textContent="Ячейка ("+x+", "+y+")  ·  "+Math.round(100*m.level[32*y+x]/255)+"% от максимума";
 };
 card.append(title,map,info,extra);return card;
}
function renderFields(){
 const shown=phase||3;
 $("mapPhases").replaceChildren(...phaseNames.slice(1).map((n,i)=>button(n,()=>{phase=i+1;render()},shown===i+1)));
 $("maps").replaceChildren(...["attn","ffn","clean"].map(b=>fieldCard(b,shown)));
 const o=data[model].order;
 const a=o.attn[layer.attn], f=o.ffn[layer.ffn];
 $("pathNote").textContent="Считаем длину пути по шести фазам в порядке броска и сравниваем со всеми 720 перестановками. Столько путей оказались короче или той же длины — attention "+a.at_most+", FFN "+f.at_most+", средний текстовый эмбеддинг "+o.mean_text.at_most+". После вычитания среднего по изображению в каждой фазе — attention "+a.residual_at_most+", FFN "+f.residual_at_most+". Обратный порядок всегда даёт ту же длину. Близость описаний фаз сама по себе не доказывает, что модель вычислила траекторию.";
}

function renderBranches(){
 renderFields();
 $("branchCards").replaceChildren(branchCard("attn"),branchCard("ffn"));
 const c=$("cleanCard"),s=data[model].profile.clean_latent;c.replaceChildren(el("h3","Чистый латент · шесть фаз"),
  el("p","Матрицы и соседние переходы на выходе нативной оценки."),details(s));
}
function render(){
 $("models").replaceChildren(...Object.entries(models).map(([k,n])=>button(n,()=>{
  model=k;layer.attn=data[k].sites.attn;layer.ffn=data[k].sites.ffn;render();
 },model===k)));
 $("phases").replaceChildren(...phaseNames.map((n,i)=>button(n,()=>{phase=i;render()},phase===i)));
 renderCards();renderBranches();
}
function film(path){
 const real=path==="reference.mp4", photo=path==="hy/throw.mp4";
 const name=real?"Камень скачет по воде":photo?"HyNomas · из фотографии":"HyNomas · по тексту";
 const info=real?"150 кадров · замедленная съёмка":photo?"416 × 416 · 8 шагов · 24 кадра/с":"512 × 288 · 4 шага · 24 кадра/с";
 const fps=real?30000/1001:24, last=real?149:119;
 const video=el("video"),box=el("div"),toolbar=el("div",undefined,"toolbar"),out=el("output");
 video.controls=true;video.playsInline=true;video.preload="auto";video.src=path;video.setAttribute("aria-label",name);
 let origin=null;
 const frame=()=>Math.min(last,Math.floor(video.currentTime*fps+.0001));
 function go(n){video.pause();video.currentTime=(Math.min(last,Math.max(0,n))+.25)/fps}
 const prev=button("−1 кадр",()=>go(frame()-1)),next=button("+1 кадр",()=>go(frame()+1));
 toolbar.append(prev,next);
 const mark=button("Отметить отрыв",()=>{video.pause();origin=frame();refresh()});
 const reset=button("Сбросить",()=>{origin=null;refresh()});
 const apex=button("Вершина · +0,76 с",()=>go(origin+18)),impact=button("Вода · +1,71 с",()=>go(origin+41));
 function refresh(){
  const n=frame(),delta=(n-origin)/fps;
  out.textContent="Кадр "+n+" / "+last+(origin===null?"":"  ·  отрыв "+origin+"  ·  Δt "+(delta>0?"+":"")+delta.toFixed(3)+" с");
  prev.disabled=!video.readyState||n===0;next.disabled=!video.readyState||n===last;
  mark.disabled=!video.readyState;
  reset.disabled=origin===null;
  apex.disabled=origin===null||origin+18>last;
  impact.disabled=origin===null||origin+41>last;
 }
 for(const event of ["loadeddata","timeupdate","pause","seeked","canplay","loadedmetadata"])video.addEventListener(event,refresh);
 const originLabel=real?"Оригинал · реальная съёмка":"Генерация · HyNomas";
 if(real)box.classList.add("real");
 refresh();box.append(el("p",originLabel,"eyebrow"),el("h3",name),el("p",info,"small"),video,toolbar,out);
 if(!real){
  toolbar.append(mark,reset);
  const jump=el("div",undefined,"toolbar");jump.append(apex,impact);box.append(jump);
 }
 const review=data.review[path];
 if(review){
  const marks=el("div",undefined,"toolbar"),story=el("div",undefined,real?"story real":"story"),strip=el("div",undefined,"stills");
  story.append(el("p",originLabel,"eyebrow"),el("h3",name),el("p","Стоп-кадры из "+path+". Нажмите на кадр для перехода в ролике или откройте PNG в полном размере.","small"),strip);
  for(const [n,label] of review.frames){
   const link=button(n+" · "+label,()=>go(n));link.dataset.bookmark=n;marks.append(link);
   const card=el("div",undefined,photo?"square":""),thumb=el("img"),full=el("a");
   thumb.src=review.stills[n];thumb.alt=name+" · кадр "+n+" · "+label;
   const seek=button("",()=>{go(n);video.scrollIntoView({block:"center"})});seek.append(thumb);
   full.href=thumb.src;full.target="_blank";full.rel="noopener";full.textContent=n+" · "+label+" ↗";
   card.append(seek,full);strip.append(card);
  }
  $("stories").append(story);
  box.append(marks,el("p",review.note,"small"));
 }
 return box;
}
for(const p of data.videos){$("videos").append(film(p));$("videoSection").hidden=false;$("filmLink").hidden=false}
render();
</script></body></html>"""


def build(root):
    root = Path(root)
    data = load(root)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = PAGE.replace("__DATA__", payload)
    target = root / "index.html"
    temporary = target.with_suffix(".html.tmp")
    temporary.write_text(page, encoding="utf-8")
    temporary.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(build(args.root))


if __name__ == "__main__":
    main()
