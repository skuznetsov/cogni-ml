"""Offline comparison of independent motion vectors on registered photographs."""

import json
from pathlib import Path


def write(out: Path, payload: dict) -> None:
    """Write the viewer beside the supplied relative photograph paths."""
    out.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    (out / "index.html").write_text(
        HTML.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8"
    )


HTML = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>Движение по токенам</title>
<style>
:root{color-scheme:light;--bg:#f3f1e9;--paper:#fffefa;--ink:#21332d;--muted:#52665e;--line:#d3dcd2;--green:#087763;--stone:#bc5125;--joint:#087b70;--wrist:#5665a5}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.48 system-ui,-apple-system,sans-serif}
main{width:min(1150px,94vw);margin:20px auto 40px}header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line);padding-bottom:10px;color:var(--muted);font-size:12px}
.brand{color:var(--green);font-weight:800;letter-spacing:1.4px;text-transform:uppercase}
h1{font:normal clamp(34px,5.7vw,64px)/1.06 Georgia,serif;letter-spacing:-1.5px;margin:20px 0 7px}h2,h3,p{margin:0}h2{font-size:20px}h3{font-size:15px}
.intro,.note{color:var(--muted)}.intro{max-width:830px;margin-bottom:16px}.note{font-size:13px}
.panel,.card,.reference{background:var(--paper);border:1px solid var(--line);border-radius:15px;box-shadow:0 3px 12px #21392e0a}
.panel,.reference{padding:15px 17px;margin:14px 0}.controls{display:flex;gap:12px;align-items:end;flex-wrap:wrap}
label.control{display:grid;gap:4px;color:var(--muted);font-size:12px;font-weight:700}
select,button{font:inherit;font-weight:650;color:var(--ink);background:white;border:1px solid #b9c9be;border-radius:8px;min-height:39px;padding:7px 11px}
button{cursor:pointer}button:hover,select:hover{border-color:var(--green)}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #65ac96;outline-offset:2px}
button[aria-pressed=true]{border-color:var(--green);background:#e0efe7;color:#075d4c}
.segment{display:flex;gap:4px;flex-wrap:wrap}.timeline{display:grid;grid-template-columns:auto minmax(60px,1fr) auto;gap:12px;align-items:center;margin-top:14px}
#play{background:#204037;color:white;border-color:#204037}input[type=range]{width:100%;accent-color:var(--green)}output,.delta{font-variant-numeric:tabular-nums}
#time{min-width:65px;text-align:right;font-size:13px;color:var(--muted)}.status{min-height:2.96em;margin-top:7px;color:var(--muted);font-size:13px}
.legend{display:flex;gap:8px 17px;flex-wrap:wrap;margin:12px 1px;color:var(--muted);font-size:13px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}.stone{background:var(--stone)}.joint{background:var(--joint)}.wrist{background:var(--wrist)}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{padding:12px;min-width:0}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:9px}.badge{color:var(--muted);font-size:11px;font-weight:700}
.stage{position:relative;aspect-ratio:1;background:#dce4da;overflow:hidden;border-radius:9px}
.card .stage{cursor:grab;touch-action:none;user-select:none}.card .stage:active{cursor:grabbing}
.stage img,.stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block}.stage canvas{pointer-events:none}
.detail{display:grid;grid-template-columns:minmax(120px,160px) minmax(0,1fr);gap:12px;align-items:start;margin-top:11px}
.tile{display:block;width:100%;aspect-ratio:1;image-rendering:pixelated;border:1px solid var(--line);border-radius:5px;background:#e2e8de}
.tile-label{font-size:11px;color:var(--muted);margin-top:3px}.vectors{display:grid;gap:5px}
.vector{border:1px solid var(--line);border-radius:8px;background:#f5f7f0;padding:6px 8px;font-size:12px;overflow-wrap:anywhere}
.vector strong{display:block}.delta{font-weight:650}.ref-layout{display:grid;grid-template-columns:minmax(160px,300px) 1fr;gap:15px;align-items:start;margin-top:8px}
.ref-layout .stage{max-width:300px}.credits{margin-top:11px;display:flex;flex-wrap:wrap;gap:8px 16px;font-size:12px;overflow-wrap:anywhere}
.credits a{color:var(--green)}[hidden]{display:none!important}
@media(max-width:720px){.grid{grid-template-columns:1fr}.ref-layout{grid-template-columns:1fr}.panel,.reference{padding:12px}.controls{gap:8px}.detail{grid-template-columns:120px 1fr}}
.edge-grid{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:10px 0;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:7px 4px}th:first-child,td:first-child{text-align:left}
</style>
</head>
<body>
<main>
<header><span class="brand">Scene Lab · движение</span><span>Локальный просмотр</span></header>
<h1>Независимые векторы</h1>
<p class="intro">Линии показывают рассчитанное движение поверх исходного фото. Потяните мышью на любом фото, чтобы задать движение кисти обеим моделям. В сцене броска отпустите кнопку для запуска камня.</p>
<section class="panel" aria-label="Управление">
<div class="controls">
<label class="control">Сцена<select id="scene"></select></label>
<label class="control">Способ<select id="mode"></select></label>
<label class="control" id="pair-control" hidden>Две точки на камне<select id="pair"></select></label>
<label class="control" id="release-control" hidden>Контакт<select id="contact"><option value="release">Отпускание</option><option value="hold">Удержание</option></select></label>
<label class="control">Увеличить ячейку<select id="focus"></select></label>
</div>
<button id="reset" hidden>Вернуть запись</button>
<div class="timeline"><button type="button" id="play">▶ Пуск</button><input id="scrub" aria-label="Время" type="range" min="0" max="1" step="0.001" value="0"><output id="time"></output></div>
<p class="status" id="status" aria-live="polite"></p>
</section>
<div class="legend"><span><i class="dot stone"></i>Камень</span><span><i class="dot joint"></i>Сустав</span><span><i class="dot wrist"></i>Кисть</span><span>○ Исходная точка · ● Прогноз</span></div>
<section class="grid" aria-label="Сравнение моделей">
<article class="card" data-model="Qwen"><div class="card-head"><h2>Qwen Image 2.1</h2><span class="badge">Исходное фото</span></div>
<div class="stage"><img alt="Исходная фотография для Qwen"><canvas width="512" height="512" aria-label="Расчётные траектории Qwen"></canvas></div>
<div class="detail"><div><canvas class="tile" width="160" height="160"></canvas><p class="tile-label"></p></div><div class="vectors"></div></div></article>
<article class="card" data-model="Ideogram"><div class="card-head"><h2>Ideogram 4.6 Dev</h2><span class="badge">Исходное фото</span></div>
<div class="stage"><img alt="Исходная фотография для Ideogram"><canvas width="512" height="512" aria-label="Расчётные траектории Ideogram"></canvas></div>
<div class="detail"><div><canvas class="tile" width="160" height="160"></canvas><p class="tile-label"></p></div><div class="vectors"></div></div></article>
</section>
<section id="edges" class="panel" hidden>
<h2>Где проходит край камня</h2>
<p class="note">Проверка засчитывается, когда обе точки по разные стороны края определены верно. Для каждого участка взяты 4 пары точек и 16 вариантов выбора камня на одном фото.</p>
<div class="edge-grid"><table><thead><tr><th>Признаки</th><th>Голень</th><th>Бедро</th><th>Предплечье</th></tr></thead><tbody id="edge-results"></tbody></table></div>
<p class="note">Вариант 2 × 2 усредняет четыре соседних вектора Ideogram. Вверху показаны исходные признаки. Контроль без фото использует только расстояние до отметок.</p>
</section>
<section class="reference">
<h2>Реальное конечное фото</h2>
<div class="ref-layout"><div class="stage"><img id="after" alt="Зарегистрированная конечная фотография"><canvas id="reference" width="512" height="512"></canvas></div>
<div><p class="note">Синие контуры отмечают конечные координаты на конечном фото. В сцене у ноги центр камня скрыт и оценён по геометрии. Прогнозы не создают новые изображения.</p><div id="observed" class="vectors"></div><p class="note" style="margin-top:8px"><a id="full-photo" target="_blank" rel="noreferrer">Открыть конечное фото</a></p></div></div>
<div id="credits" class="credits"></div>
</section>
<section class="panel"><h2>Как читать</h2>
<p class="note">Увеличение показывает исходную ячейку 16 × 16 пикселей выбранной точки. Окружности отмечают точки, попавшие в эту ячейку. Одна ячейка может содержать несколько отметок. В режиме «Общий прогноз» используется общий прогноз, «Автоматический» опирается на исходное фото без меток, «Слои заданы вручную» задаёт принадлежность явно, «Перестановка» меняет принадлежность местами.</p>
<p class="note">Траектории нанесены на исходное фото. Положение скрытого центра является оценкой, а движение между кадрами условно. На сценах с отдельными снимками шкала показывает долю жеста, на броске — время воспроизведения.</p>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("data").textContent);
const $=id=>document.getElementById(id);
const names={Stone:"Камень",Knee:"Колено",Elbow:"Локоть",Wrist:"Кисть"};
const scenes={atlas:"Камень у ноги",lift:"Подъём камня",late:"Бросок"};
const modes={shared:"Общий прогноз",auto:"Автоматический",owner:"Слои заданы вручную",swap:"Перестановка",stroke:"Линия между точками",behind:"Камень за ногой"};
const color=n=>n==="Stone"?"#bc5125":n==="Wrist"?"#5665a5":"#087b70";
const cards=[...document.querySelectorAll("[data-model]")];
let custom=null,dragging=null;
function track(){return custom||scene}
let scene,mode="owner",focus="Stone",contact="release",fraction=0,playing=false,frame=0,last=0;
function option(select,value,label){const o=document.createElement("option");o.value=value;o.textContent=label;select.append(o)}
function name(n){return names[n]||n}
function sample(path,t){
  if(!path||!path.length)return [0,0];
  const ts=track().times;
  if(path.length===1||t<=ts[0])return path[0];
  for(let i=1;i<path.length;i++){
    if(t<=ts[i]){
      const f=(t-ts[i-1])/Math.max(1e-9,ts[i]-ts[i-1]);
      return [path[i-1][0]+f*(path[i][0]-path[i-1][0]),path[i-1][1]+f*(path[i][1]-path[i-1][1])];
    }
  }
  return path[path.length-1];
}
function duration(){return track().times.at(-1)||1}
function currentMode(){return scene.release!=null&&mode==="owner"&&contact==="hold"?"hold":mode}
function pairFor(model){return scene.surfaces[model].pairs[Number($("pair").value)]}
function pathFor(model,n){if(custom)return custom.paths[model][n];return mode==="behind"?pairFor(model).paths[n]:scene.models[model][currentMode()][n]}
function points(){return Object.keys(scene.points)}
function base(n){return n==="Wrist"?scene.grip:pathFor("Qwen",n)[0]}
function marker(ctx,p,c,r,fill){ctx.beginPath();ctx.arc(p[0],p[1],r,0,2*Math.PI);ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=c;ctx.lineWidth=2.5;ctx.stroke()}
function trail(ctx,path,t,c){
  if(!path||!path.length)return;
  const end=sample(path,t);
  ctx.save();ctx.strokeStyle=c;ctx.lineWidth=3;ctx.lineCap="round";ctx.shadowColor="#16251d";ctx.shadowBlur=3;
  ctx.beginPath();ctx.moveTo(...path[0]);
  for(let i=1;i<path.length&&track().times[i]<t;i++)ctx.lineTo(...path[i]);
  ctx.lineTo(...end);ctx.stroke();ctx.restore();
}
function textLabel(ctx,p,s,c){
  ctx.save();ctx.font="700 14px system-ui";const w=ctx.measureText(s).width+12;
  const x=Math.max(2,Math.min(510-w,p[0]+9)),y=Math.max(2,Math.min(490,p[1]-24));
  ctx.fillStyle="#fffefa";ctx.fillRect(x,y,w,20);ctx.strokeStyle=c;ctx.strokeRect(x,y,w,20);
  ctx.fillStyle=c;ctx.fillText(s,x+6,y+15);ctx.restore();
}
function drawCard(card,t){
  const model=card.dataset.model,ctx=card.querySelector(".stage canvas").getContext("2d");
  ctx.clearRect(0,0,512,512);
  const badge=card.querySelector(".badge");
  badge.textContent="Исходное фото";
  if(mode==="stroke"||mode==="behind"){
    const surface=scene.surfaces[model], guided=mode==="behind", pair=guided?pairFor(model):null;
    const anchors=guided?pair.handles:scene.handles;
    const xy=guided?pair.xy:surface.xy, routes=guided?pair.slots:surface.stroke;
    ctx.save();ctx.setLineDash([4,5]);ctx.strokeStyle="#fff";ctx.lineWidth=2;
    ctx.beginPath();ctx.moveTo(...anchors[0]);ctx.lineTo(...anchors[1]);ctx.stroke();ctx.restore();
    for(const p of anchors)marker(ctx,p,"#fff",5,"#35280e");
    let correct=0;
    xy.forEach((p,i)=>{
      const ok=routes[i]===surface.expected[i];
      if(ok)correct++;
      const col=ok?"#087b70":"#d22840";
      marker(ctx,p,"#fff",ok?3:5,col);
    });
    badge.textContent="Верно на поверхности "+correct+" из "+xy.length;
  }
  const hand=sample(track().wrist,t);
  trail(ctx,track().wrist,t,color("Wrist"));marker(ctx,scene.grip,color("Wrist"),4,"#fffefa");marker(ctx,hand,color("Wrist"),6,color("Wrist"));
  for(const n of points()){
    const path=pathFor(model,n);if(!path||!path.length)continue;
    const p=sample(path,t),c=color(n);
    if(!custom&&fraction===1)marker(ctx,scene.points[n].end,"#9cc9ff",9,"transparent");
    trail(ctx,path,t,c);marker(ctx,base(n),c,5,"#fffefa");marker(ctx,p,c,n===focus?8:6,c);
    if(n===focus)textLabel(ctx,p,name(n)+(p.some(v=>v<0||v>=512)?" · вне кадра":""),c);
  }
  const tile=card.querySelector(".tile"),g=tile.getContext("2d"),img=card.querySelector(".stage img");
  g.clearRect(0,0,160,160);
  const p=base(focus),tx=Math.floor(p[0]/16)*16,ty=Math.floor(p[1]/16)*16;
  if(img.complete&&img.naturalWidth){
    g.imageSmoothingEnabled=false;g.drawImage(img,tx,ty,16,16,0,0,160,160);
  }
  g.strokeStyle="#fffefa";g.lineWidth=3;g.strokeRect(1.5,1.5,157,157);
  let inCell=[];
  for(const n of [...points(),"Wrist"]){
    const q=base(n);
    if(q[0]>=tx&&q[0]<tx+16&&q[1]>=ty&&q[1]<ty+16){
      inCell.push(name(n));marker(g,[(q[0]-tx)*10,(q[1]-ty)*10],color(n),n===focus?7:5,"#fffefa");
    }
  }
  card.querySelector(".tile-label").textContent="Ячейка "+(tx/16)+", "+(ty/16)+" · "+inCell.join(" / ");
  const list=card.querySelector(".vectors");list.replaceChildren();
  for(const n of [...points(),"Wrist"]){
    const path=n==="Wrist"?track().wrist:pathFor(model,n);if(!path||!path.length)continue;
    const p=sample(path,t),q=base(n),row=document.createElement("div");row.className="vector";
    const title=document.createElement("strong");title.textContent=name(n);title.style.color=color(n);
    const d=document.createElement("span");d.className="delta";d.textContent="Δ "+(p[0]-q[0]).toFixed(1)+", "+(p[1]-q[1]).toFixed(1)+" px";
    row.append(title,d);list.append(row);
  }
}
function drawReference(){
  const ctx=$("reference").getContext("2d");ctx.clearRect(0,0,512,512);
  const list=$("observed");list.replaceChildren();
  for(const n of points()){
    const p=scene.points[n].end;marker(ctx,p,"#426baf",7,"#fffefa");
    const row=document.createElement("div");row.className="vector";
    row.textContent=name(n)+" · "+p.map(v=>Math.round(v)).join(", ")+" px";list.append(row);
  }
}
function render(){
  const t=fraction*duration();
  $("scrub").value=String(fraction);
  $("time").textContent=scene.id==="late"?t.toFixed(2)+" с":Math.round(fraction*100)+" %";
  const details={
    shared:"У всех точек одной ячейки одно движение.",
    auto:"Выбор по исходному фото и положению кисти. Имена точек используются только для проверки.",
    owner:scene.id==="atlas"?"Вручную заданы подвижный камень и неподвижное колено. В реальном кадре колено сместилось на 27 пикселей.":"Камню и локтю явно назначены разные движения.",
    swap:"Проверка ошибки выбора. Камень и сустав поменялись ролями.",
    behind:"Два клика по камню, между ними видна нога. Пунктир соединяет клики. Зелёные точки показывают верный выбор слоя, красные — ошибку. Центр за ногой оценён по кликам.",
    stroke:"Захвачена полоса шириной 16 пикселей. Красные точки показывают ошибку выбора слоя на поверхности."
  };
  let note=details[mode];
  if(scene.release!=null){
    if(mode==="owner"&&contact==="hold")note+=" Камень остаётся в руке.";
    else note+=" Отпускание задано на кадре 29. "+(t>=scene.release?"После отпускания.":"До отпускания.");
  }
  if(custom)note="Ваш жест. "+(dragging?"Перемещайте кисть, затем отпустите кнопку.":custom.release!=null&&currentMode()!=="hold"?"Момент отпускания задан мышью.":"Груз остаётся в контакте.");
  $("status").textContent=note;
  $("reset").hidden=!custom;
  cards.forEach(c=>drawCard(c,t));
}
function stop(){playing=false;cancelAnimationFrame(frame);$("play").textContent="▶ Пуск";last=0}
function tick(now){
  if(!playing)return;
  if(last)fraction=Math.min(1,fraction+(now-last)/1000/Math.max(1.8,duration()));
  last=now;render();
  if(fraction>=1){stop();return}frame=requestAnimationFrame(tick);
}
function choose(id){
  stop();custom=dragging=null;scene=data.cases.find(c=>c.id===id)||data.cases[0];fraction=0;focus="Stone";contact="release";
  $("edges").hidden=scene.id!=="atlas"||!data.edges;
  $("pair").replaceChildren();
  if(scene.surfaces){
    scene.surfaces.Qwen.pairs.forEach((p,i)=>option($("pair"),i,p.handles.map(h=>h.join(", ")).join(" · ")));
    $("pair").value=String(scene.surfaces.Qwen.pairs.length-1);
  }
  $("focus").replaceChildren();for(const n of [...points(),"Wrist"])option($("focus"),n,name(n));
  $("focus").value=focus;$("contact").value=contact;
  $("mode").replaceChildren();for(const [k,v] of Object.entries(modes))if(scene.models.Qwen[k])option($("mode"),k,v);
  mode=scene.models.Qwen.owner?"owner":$("mode").value;$("mode").value=mode;
  cards.forEach(c=>{const img=c.querySelector(".stage img");img.onload=render;img.src=scene.source});
  $("after").src=scene.after;$("full-photo").href=scene.after;drawReference();updateMode();
}
function updateMode(){
  if(custom)rebuild();
  $("pair-control").hidden=mode!=="behind";
  $("release-control").hidden=!(scene.release!=null&&mode==="owner"&&scene.models.Qwen.hold);
  render();
}
// Linear drag and continuation bases are exported by the numerical replay.
function add(a,b){return [a[0]+b[0],a[1]+b[1]]}
function diff(a,b){return [a[0]-b[0],a[1]-b[1]]}
function apply(m,v){return m.map(r=>r[0]*v[0]+r[1]*v[1])}
function rebuild(){
  for(const model of ["Qwen","Ideogram"]){
    for(const n of points()){
      const behind=mode==="behind", pair=behind?pairFor(model):null;
      const start=behind?pair.paths[n][0]:scene.points[n].xy;
      const op=behind?null:scene.operators[model][currentMode()][n];
      custom.paths[model][n]=custom.wrist.map((w,i)=>{
        const delta=diff(w,scene.grip);
        if(behind)return n==="Knee"&&pair.pinned?start:add(start,delta);
        const p=add(start,apply(op.drag,delta));
        if(custom.release==null||custom.times[i]<=custom.release)return p;
        const elapsed=custom.times[i]-custom.release;
        return add(p,apply(op.coast,custom.velocity.map(v=>v*elapsed)));
      });
    }
  }
}
function resetGesture(){stop();dragging=custom=null;fraction=1;render()}
function pointer(e,r){
  return [(e.clientX-r.left)*512/r.width,(e.clientY-r.top)*512/r.height];
}
function move(e,finish){
  if(!dragging||dragging.id!==e.pointerId)return;
  const xy=add(scene.grip,diff(pointer(e,dragging.rect),dragging.start));
  const t=Math.max(custom.times.at(-1)+1e-6,(e.timeStamp-dragging.time)/1000);
  custom.times.push(t);custom.wrist.push(xy.map(v=>Math.max(0,Math.min(511,v))));
  fraction=1;
  if(finish){
    dragging=null;
    if(scene.release!=null){
      const h=custom.times.length===2?t:Math.min(.1,t/2);
      const v=diff(custom.wrist.at(-1),sample(custom.wrist,t-h));
      custom.velocity=v.map(x=>t<.002?0:x/h);custom.release=t;
      custom.times.push(t+1.2);custom.wrist.push(custom.wrist.at(-1));
      fraction=t/duration();playing=true;$("play").textContent="Ⅱ Пауза";frame=requestAnimationFrame(tick);
    }
  }
  rebuild();render();
}
for(const card of cards){
  const el=card.querySelector(".stage");
  el.addEventListener("pointerdown",e=>{
    if(dragging||e.button!==0)return;
    e.preventDefault();stop();fraction=0;
    const rect=el.getBoundingClientRect();
    dragging={id:e.pointerId,rect,start:pointer(e,rect),time:e.timeStamp};
    custom={times:[0],wrist:[scene.grip],paths:{Qwen:{},Ideogram:{}},release:null};
    el.setPointerCapture(e.pointerId);rebuild();render();
  });
  el.addEventListener("pointermove",e=>move(e,false));
  el.addEventListener("pointerup",e=>move(e,true));
  for(const type of ["pointercancel","lostpointercapture"]){
    el.addEventListener(type,e=>{if(dragging?.id===e.pointerId)resetGesture()});
  }
}
$("reset").addEventListener("click",resetGesture);
for(const c of data.cases)option($("scene"),c.id,scenes[c.id]||c.id);
$("scene").addEventListener("change",e=>choose(e.target.value));
$("pair").addEventListener("change",updateMode);
$("mode").addEventListener("change",e=>{mode=e.target.value;updateMode()});
$("contact").addEventListener("change",e=>{contact=e.target.value;updateMode()});
$("focus").addEventListener("change",e=>{focus=e.target.value;render()});
$("scrub").addEventListener("input",e=>{stop();fraction=Number(e.target.value);render()});
$("play").addEventListener("click",()=>{if(playing){stop();return}if(fraction>=1)fraction=0;playing=true;$("play").textContent="Ⅱ Пауза";frame=requestAnimationFrame(tick)});
for(const [label,regions] of Object.entries(data.edges||{})){
  const row=document.createElement("tr");
  for(const text of [label==="Geometry"?"Без фото":label,...["shin","thigh","arm"].map(k=>regions[k].both+" / 64")]){
    const cell=document.createElement("td");cell.textContent=text;row.append(cell);
  }
  $("edge-results").append(row);
}
for(const item of data.credits||[]){
  const el=document.createElement("span");
  if(typeof item==="string")el.textContent=item;
  else if(item&&typeof item==="object"){
    const title=item.title||item.name||item.label||item.source||"Источник";
    const url=item.url||item.href;
    if(url&&/^https?:\/\//i.test(url)){const a=document.createElement("a");a.href=url;a.textContent=title;a.rel="noreferrer";el.append(a)}
    else el.textContent=title;
    if(item.author)el.append(" · "+item.author);
    if(item.license && /^https?:\/\//i.test(item.license_url||"")){
      const license=document.createElement("a");license.href=item.license_url;license.textContent=item.license;
      license.rel="noreferrer";el.append(" · ",license);
    }else if(item.license)el.append(" · "+item.license);
  }
  $("credits").append(el);
}
choose(data.cases.find(c=>c.id==="atlas")?.id||data.cases[0].id);fraction=1;render();
</script>
</body>
</html>"""
