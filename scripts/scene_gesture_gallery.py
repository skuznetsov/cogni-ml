"""Write an offline, interactive viewer for the gesture probe."""

import json
from pathlib import Path


def write(out: Path, payload: dict) -> None:
    """Embed the probe data in a page beside the relative frame files."""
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
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Лаборатория движения</title>
<style>
:root{color-scheme:light;--bg:#f3f2eb;--paper:#fffefa;--ink:#182e2b;--muted:#546862;--line:#d3dcd3;--green:#087865;--blue:#426baf;--orange:#d66537;--dark:#203b34}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{width:min(1120px,94vw);margin:22px auto 44px}header{display:flex;justify-content:space-between;align-items:center;gap:12px;border-bottom:1px solid var(--line);padding-bottom:12px}
.brand,.tag,.kicker{font-size:11px;font-weight:750;letter-spacing:1.3px;text-transform:uppercase}.brand{color:var(--green)}.tag{color:var(--muted);letter-spacing:.7px}
h1,h2{margin:0}h1{font:normal clamp(36px,6vw,66px)/1.06 Georgia,serif;letter-spacing:-1.7px;margin:23px 0 8px}h2{font-size:19px;line-height:1.25}.intro{max-width:760px;margin:0 0 18px;color:var(--muted)}
.panel,.card,.notes{background:var(--paper);border:1px solid var(--line);border-radius:15px;box-shadow:0 3px 12px #21392e0a}
.panel{padding:17px 18px;margin:16px 0}.controls{display:flex;gap:12px;align-items:end;flex-wrap:wrap}.control{display:grid;gap:4px;color:var(--muted);font-size:12px;font-weight:700}
select,button{border:1px solid #b9c9be;background:white;border-radius:8px;color:var(--ink);font:inherit;font-weight:600;min-height:40px;padding:8px 12px}button{cursor:pointer}button:hover,select:hover{border-color:var(--green)}button:focus-visible,select:focus-visible,input:focus-visible,.stage:focus-visible{outline:3px solid #69ad97;outline-offset:2px}
button.primary{background:var(--dark);color:white;border-color:var(--dark)}.segments{display:flex;gap:4px}.segments button[aria-pressed="true"]{background:#e2f1e9;border-color:var(--green);color:#075a49}
.timeline{display:grid;grid-template-columns:auto minmax(70px,1fr) auto;gap:12px;align-items:center;margin:15px 0 9px}.timeline input{width:100%;accent-color:var(--green)}.time,.number{font-variant-numeric:tabular-nums}.time{min-width:92px;text-align:right;color:var(--muted);font-size:13px}
.readings{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.reading{background:#f0f4ed;border:1px solid #dce5da;border-radius:9px;padding:8px 11px}.reading span{display:block;color:var(--muted);font-size:11px;font-weight:700}.number{font-size:17px;font-weight:700}
.hint,.caption,.notes p{color:var(--muted);font-size:13px}.hint{margin:9px 0 0}.mode{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.mode label{display:flex;gap:7px;align-items:center;font-size:14px;font-weight:600;min-height:40px}.mode input{accent-color:var(--green);width:18px;height:18px}
.legend{display:flex;gap:8px 17px;flex-wrap:wrap;align-items:center;margin:14px 0;color:var(--muted);font-size:13px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;background:var(--green)}.dot.grip{background:var(--orange)}.dot.ref{background:var(--blue)}.dot.old{background:#8470a5}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{padding:12px;min-width:0}.card.active{border-color:var(--green);box-shadow:0 0 0 2px #08786525}
.card-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin:1px 1px 9px}.card-head .tag{font-size:10px;white-space:nowrap}.stage{position:relative;aspect-ratio:1;overflow:hidden;border-radius:9px;background:#e1e6dc;touch-action:none}
.stage img,.stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block}.stage img{object-fit:fill}.stage canvas{pointer-events:none}.stage.drag{cursor:grab}.stage.drag:active{cursor:grabbing}.stage:not(.drag){touch-action:auto}
.caption{margin:8px 2px 1px;min-height:2.8em}.notes{padding:16px 18px;margin-top:16px}.notes p{margin:5px 0}.credits{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px;margin-top:10px}.credit{border:1px solid var(--line);padding:9px;border-radius:8px;font-size:12px;overflow-wrap:anywhere}.credit a{color:var(--green);text-underline-offset:2px}
@media(max-width:650px){main{margin-top:12px}.grid{grid-template-columns:1fr}.panel{padding:12px}.controls{gap:8px}.control:first-child{width:100%}.control select{width:100%}.readings{grid-template-columns:1fr 1fr}.reading:last-child{grid-column:1/-1}.tag{letter-spacing:.4px}.card{padding:9px}.caption{min-height:0}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style>
</head>
<body>
<main>
<header><div class="brand">Scene Lab · движение</div><div class="tag">Локальный просмотр</div></header>
<h1>Контакт и инерция</h1>
<p class="intro">Сравните прогнозы с реальной фотографией. Перетащите кисть на одном из прогнозов, остановите её или отпустите предмет. Все линии и точки нанесены поверх исходных фотографий.</p>
<section class="panel" aria-label="Управление движением">
  <div class="controls">
    <label class="control">Сцена<select id="scene"></select></label>
    <div class="control">Прежний прогноз<div class="segments" id="models"><button type="button" data-model="Qwen" aria-pressed="true">Qwen</button><button type="button" data-model="Ideogram" aria-pressed="false">Ideogram</button></div></div>
    <div class="mode"><label><input type="checkbox" id="release"> Отпустить</label>
    <label><input type="checkbox" id="use-accel"> Учесть ускорение</label>
    <label><input type="checkbox" id="smooth"> Сгладить скорость</label>
    <label id="arc-label"><input type="checkbox" id="arc"> Учесть дугу кисти</label>
    <select id="when" aria-label="Кадр отпускания"></select><button type="button" id="reset">Записанный жест</button></div>
  </div>
  <div class="timeline">
    <button type="button" class="primary" id="play">▶ Пуск</button>
    <input type="range" id="scrub" min="0" max="1" step="0.001" aria-label="Время жеста">
    <output class="time" id="time"></output>
  </div>
  <div class="readings">
    <div class="reading"><span id="speed-label">Скорость кисти</span><div class="number" id="speed"></div></div>
    <div class="reading"><span id="accel-label">Ускорение кисти</span><div class="number" id="accel"></div></div>
    <div class="reading"><span>Состояние контакта</span><div class="number" id="state"></div></div>
  </div>
  <p class="hint" id="hint"></p>
</section>
<div class="legend"><span><i class="dot grip"></i>Кисть</span><span><i class="dot"></i>Прогноз</span><span><i class="dot ref"></i>Отметка на фото</span><span><i class="dot old"></i>Прежний вектор</span></div>
<section class="grid" aria-label="Сравнение прогнозов">
  <article class="card" id="qwen-card">
    <div class="card-head"><h2>Qwen</h2><span class="tag">Прогноз движения</span></div>
    <div class="stage drag" id="qwen-stage" tabindex="0" aria-label="Перетащите кисть на фото"><img alt="Исходная фотография для Qwen"><canvas width="512" height="512"></canvas></div>
    <p class="caption" id="qwen-caption"></p>
  </article>
  <article class="card">
    <div class="card-head"><h2>Реальное фото</h2><span class="tag">Конец жеста</span></div>
    <div class="stage" id="real-stage"><img alt="Реальная фотография в конце жеста"><canvas width="512" height="512"></canvas></div>
    <p class="caption">Наблюдаемые отметки на конечном фото. При перемотке фото остаётся конечным.</p>
  </article>
  <article class="card" id="ideo-card">
    <div class="card-head"><h2>Ideogram</h2><span class="tag">Прогноз движения</span></div>
    <div class="stage drag" id="ideo-stage" tabindex="0" aria-label="Перетащите кисть на фото"><img alt="Исходная фотография для Ideogram"><canvas width="512" height="512"></canvas></div>
    <p class="caption" id="ideo-caption"></p>
  </article>
  <article class="card">
    <div class="card-head"><h2>Прежний вектор</h2><span class="tag" id="old-label"></span></div>
    <div class="stage" id="old-stage"><img alt="Исходное фото для прежнего вектора"><canvas width="512" height="512"></canvas></div>
    <p class="caption" id="old-caption">Прогноз прежнего вектора для записанного жеста в конечной точке.</p>
  </article>
</section>
<section class="notes">
  <h2>Как читать сравнение</h2>
  <p>Для подъёмов доступны отдельные снимки, поэтому их время условно. В броске и сгибании руки роль курсора играет запястье на видео. Время соответствует воспроизведению ролика. У броска можно менять предполагаемый кадр отрыва. В своём жесте включите «Отпустить» и отпустите кнопку мыши на ходу. Для оценки скорости при отпускании можно выбрать поправку на ускорение или сглаживание по пяти точкам. Затем движение прямолинейное, без гравитации.</p>
  <p>В сцене сгибания руки можно учесть дугу кисти. Центр дуги оценивается по всей записи, поэтому поправка видна только в конце жеста.</p>
  <p>Отметки нанесены поверх фотографий. Изображения не синтезируются. При свободном жесте реальное фото и прежний вектор остаются ориентирами для записанного жеста.</p>
  <div class="credits" id="credits"></div>
</section>
</main>
<script id="probe-data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("probe-data").textContent);
const byId = id => document.getElementById(id);
const names = {arm:"Сгибание руки",atlas:"Подъём круглого камня",lift:"Подъём и поворот",late:"Бросок · полёт"};
const labels = {Elbow:"Локоть",Stone:"Камень",Shoulder:"Плечо",Wrist:"Кисть"};
const stages = {Qwen:byId("qwen-stage"),Ideogram:byId("ideo-stage"),real:byId("real-stage"),old:byId("old-stage")};
let scene, model = "Qwen", samples, releaseTime, launch, acceleration, duration, time, live = false;
let playing = false, dragging = null, lastTick = 0, frame = 0, moveCount = 0;
const norm = v => Math.hypot(v[0],v[1]);
const sub = (a,b) => [a[0]-b[0],a[1]-b[1]];
const add = (a,b) => [a[0]+b[0],a[1]+b[1]];
const mul = (a,s) => [a[0]*s,a[1]*s];
const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
const zero = () => [0,0];
function wrist(t) {
  if (t <= samples[0][0]) return samples[0].slice(1);
  for (let i=1;i<samples.length;i++) {
    const a=samples[i-1], b=samples[i];
    if (t<=b[0]) {
      const f=clamp((t-a[0])/Math.max(1e-6,b[0]-a[0]),0,1);
      return [a[1]+f*(b[1]-a[1]),a[2]+f*(b[2]-a[2])];
    }
  }
  return samples[samples.length-1].slice(1);
}
function derivatives(t, enough) {
  if (t<0.002 || samples.length<2) return {v:zero(),a:zero(),launch:zero()};
  if (!enough) {
    const v=mul(sub(wrist(t),wrist(0)),1/t);
    return {v,a:zero(),launch:v};
  }
  const h=Math.min(0.1,t/2), q0=wrist(t-2*h), q1=wrist(t-h), q2=wrist(t);
  const v=mul(sub(q2,q1),1/h);
  const a=mul(sub(sub(q2,mul(q1,2)),mul(q0,-1)),1/(h*h));
  let correction=mul(a,0.5*h);
  const limit=0.5*norm(v), size=norm(correction);
  if(size>limit && size>0) correction=mul(correction,limit/size);
  return {v,a,launch:add(v,correction)};
}
function matrix(m,v) {return [m[0]*v[0]+m[1]*v[1],m[2]*v[0]+m[3]*v[1]]}
function launchSpeed(){
  if(byId("use-accel").checked)return launch;
  const t=releaseTime, v=derivatives(t,live?moveCount>=2:samples.length>=3).v;
  if(!byId("smooth").checked || !norm(v))return v;
  const h=Math.min(0.1,t/2);
  let slope=zero();
  for(let i=-2;i<=2;i++)slope=add(slope,mul(sub(wrist(t-h+i*h/2),wrist(t)),i/(5*h)));
  return slope;
}
function released(t) {return byId("release").checked && releaseTime!==null && t>=releaseTime}
function prediction(point, which, t) {
  const p=point.models[which], free=released(t) && p.free;
  const grip=free?wrist(releaseTime):wrist(t);
  let delta=sub(grip,scene.grip);
  if(free) delta=add(delta,mul(launchSpeed(),t-releaseTime));
  // The fitted pivot uses the complete recorded path. Show it only at the endpoint.
  const arc=!live && t===duration && byId("arc").checked && p.arc;
  return add(point.xy,matrix(arc||p.matrix,delta));
}
function setModel(m) {
  model=m;
  document.querySelectorAll("[data-model]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.model===m)));
  byId("qwen-card").classList.toggle("active",m==="Qwen");
  byId("ideo-card").classList.toggle("active",m==="Ideogram");
}
function stop() {playing=false;cancelAnimationFrame(frame);byId("play").textContent="▶ Пуск"}
function recorded() {
  stop(); dragging=null; live=false;
  samples=scene.samples.map(s=>s.slice()); releaseTime=scene.release;
  launch=scene.velocity.slice(); acceleration=scene.acceleration.slice();
  duration=samples[samples.length-1][0]; time=duration;
  byId("release").checked=releaseTime!==null;
  byId("smooth").checked=false;byId("arc").checked=false;byId("use-accel").checked=false;
  byId("when").replaceChildren();
  for(const option of scene.window||[]){
    const item=document.createElement("option");
    item.value=String(option.time);
    item.textContent="Кадр "+option.frame;
    item.selected=option.time===releaseTime;
    byId("when").append(item);
  }
  render();
}
function choose(id) {
  scene=DATA.cases.find(c=>c.id===id) || DATA.cases[0];
  Object.entries(stages).forEach(([key,el])=>el.querySelector("img").src=key==="real"?scene.after:scene.source);
  recorded();
}
function circle(ctx,p,r,color,fill) {
  ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();
  ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.stroke();
}
function line(ctx,a,b,color,dash=[]) {
  if(norm(sub(a,b))<0.8)return;
  ctx.save();ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.lineCap="round";ctx.setLineDash(dash);
  ctx.shadowColor="#183129";ctx.shadowBlur=3;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();ctx.restore();
}
function label(ctx,p,text,color) {
  ctx.save();ctx.font="700 13px system-ui,sans-serif";ctx.textBaseline="middle";
  const w=ctx.measureText(text).width+12, x=clamp(p[0]+10,2,510-w), y=clamp(p[1]-21,2,490);
  ctx.fillStyle="#fffefa";ctx.fillRect(x,y,w,20);ctx.strokeStyle=color;ctx.lineWidth=1.6;ctx.strokeRect(x,y,w,20);
  ctx.fillStyle=color;ctx.fillText(text,x+6,y+10);ctx.restore();
}
function draw(key) {
  const ctx=stages[key].querySelector("canvas").getContext("2d");
  ctx.clearRect(0,0,512,512);
  const green="#087865",blue="#426baf",orange="#d66537",purple="#715593";
  const target=scene.target;
  if(key==="real" || key==="old") {
    Object.entries(scene.points).forEach(([name,p])=>{
      const end=key==="real"?p.end:p.models[model].old, color=key==="real"?blue:purple;
      if(key==="old")line(ctx,p.xy,end,color,[5,4]);
      circle(ctx,end,name===target?7:4,color,"#fffefa");
      if(name===target)label(ctx,end,labels[name]||name,color);
    });
    return;
  }
  const grip=wrist(time);
  ctx.save();ctx.strokeStyle=orange;ctx.lineWidth=2;ctx.setLineDash([4,4]);ctx.beginPath();
  ctx.moveTo(...scene.grip);
  for(const [t,x,y] of samples){if(t>=time)break;ctx.lineTo(x,y)}
  ctx.lineTo(...grip);ctx.stroke();ctx.restore();
  circle(ctx,scene.grip,4,orange,"#fffefa");circle(ctx,grip,8,orange,orange);
  Object.entries(scene.points).forEach(([name,p])=>{
    const end=prediction(p,key,time);
    if(released(time) && p.models[key].free){
      const origin=prediction(p,key,releaseTime);
      line(ctx,p.xy,origin,green);line(ctx,origin,end,green,[7,4]);
      circle(ctx,origin,5,green,"#fffefa");
    }else{
      line(ctx,p.xy,end,green);
    }
    circle(ctx,p.xy,3,green,"#fffefa");
    circle(ctx,end,name===target?7:4,green,green);
    if(name===target){
      if(!live && time===duration){
        line(ctx,end,p.end,"#c7dafa",[3,5]);circle(ctx,p.end,6,blue,"#fffefa");
      }
      const outside=end.some(val=>val<0||val>512);
      label(ctx,end,(labels[name]||name)+(outside?" за кадром":""),green);
    }
  });
}
function render() {
  time=clamp(time,0,duration);
  byId("scrub").value=String(time/duration);
  byId("time").textContent=time.toFixed(2)+" / "+duration.toFixed(2)+" с";
  const d=derivatives(time,live?moveCount>=2:samples.length>=3);
  const afterRelease=released(time);
  const v=afterRelease?launchSpeed():d.v;
  const still=!live && (scene.id==="atlas"||scene.id==="lift");
  if(still)byId("time").textContent=Math.round(100*time/duration)+" %";
  byId("when").hidden=live||!scene.window;
  byId("release").parentElement.title=(!live&&!scene.window)?"Для этой записи отрыв не задан. Включите для своего жеста.":"";
  byId("arc-label").style.display=(!live && scene.id==="arm")?"flex":"none";
  byId("arc").disabled=time!==duration;
  byId("when").disabled=!byId("release").checked;
  byId("use-accel").disabled=!byId("release").checked||releaseTime===null;
  byId("smooth").disabled=byId("use-accel").disabled;
  const a=afterRelease?acceleration:d.a;
  byId("speed-label").textContent=afterRelease?"Скорость при отпускании":"Скорость кисти";
  byId("accel-label").textContent=afterRelease?"Ускорение при отпускании":"Ускорение кисти";
  byId("speed").textContent=still?"Нет данных":norm(v).toFixed(0)+" пикс/с";
  byId("accel").textContent=still?"Нет данных":norm(a).toFixed(0)+" пикс/с²";
  byId("state").textContent=afterRelease?"После отпускания":"В контакте";
  byId("old-label").textContent=model+" · конец";
  const scored=!live && Math.abs(time-duration)<0.001;
  const target=scene.points[scene.target];
  const error=p=>norm(sub(p,target.end)).toFixed(1)+" пкс";
  const targetName=(labels[scene.target]||scene.target).toLowerCase();
  ["Qwen","Ideogram"].forEach(which=>{
    byId(which==="Qwen"?"qwen-caption":"ideo-caption").textContent=scored
      ?"Ошибка для отметки «"+targetName+"» · "+error(prediction(target,which,time))+" относительно реального фото."
      :"Исходное фото · перетащите кисть, чтобы изменить жест.";
  });
  byId("old-caption").textContent="Прежний прогноз "+model+" для записанного жеста"+
    (scored?" · ошибка для отметки «"+targetName+"» · "+error(target.models[model].old)+".":". При смене модели меняется и этот ориентир.");
  byId("hint").textContent=live
    ?(dragging?"Ваш жест. Отпустите кнопку мыши, чтобы завершить.":"Ваш жест. Перематывайте запись или вернитесь к записанному жесту.")
    :(!scene.window&&byId("release").checked)?"На этой записи отрыва нет. Для своего броска потяните за кисть, затем отпустите кнопку мыши.":"Записанный жест · "+(still?"два фото без времени":(!byId("release").checked||releaseTime===null)?"удержание":"отпускание в "+releaseTime.toFixed(2)+" с")+". Для своего жеста потяните мышью на фото модели.";
  Object.keys(stages).forEach(draw);
}
function tick(now) {
  if(!playing)return;
  if(lastTick)time+=Math.max(0,now-lastTick)/1000;
  lastTick=now;
  if(time>=duration){time=duration;stop();render();return}
  render();frame=requestAnimationFrame(tick);
}
function play() {
  if(playing){stop();return}
  if(time>=duration)time=0;
  playing=true;lastTick=0;byId("play").textContent="Ⅱ Пауза";frame=requestAnimationFrame(tick);
}
function position(event,el) {
  const r=el.getBoundingClientRect();
  return [clamp((event.clientX-r.left)*512/r.width,0,512),clamp((event.clientY-r.top)*512/r.height,0,512)];
}
function appendMove(event) {
  const p=position(event,dragging.el), delta=sub(p,dragging.start);
  const xy=[clamp(scene.grip[0]+delta[0],0,511),clamp(scene.grip[1]+delta[1],0,511)];
  const t=Math.max(samples[samples.length-1][0]+1e-6,(event.timeStamp-dragging.started)/1000);
  if(norm(sub(xy,samples[samples.length-1].slice(1)))>0.01) {
    samples.push([t,...xy]);moveCount++;
  }
  time=t;duration=Math.max(t,0.001);
}
function startDrag(event,which,el) {
  if(dragging || (event.pointerType==="mouse" && event.button!==0))return;
  event.preventDefault();stop();setModel(which);live=true;moveCount=0;
  samples=[[0,...scene.grip]];releaseTime=null;launch=zero();acceleration=zero();time=0;duration=0.001;
  dragging={id:event.pointerId,el,start:position(event,el),started:event.timeStamp};
  el.setPointerCapture(event.pointerId);render();
  const animate=()=>{
    if(!dragging)return;
    time=(performance.now()-dragging.started)/1000;duration=Math.max(time,0.001);render();
    frame=requestAnimationFrame(animate);
  };
  frame=requestAnimationFrame(animate);
}
function finishDrag(event) {
  if(!dragging || event.pointerId!==dragging.id)return;
  if(event.type==="pointercancel"){recorded();return}
  appendMove(event);
  const t=Math.max(time,0.001);
  // A stationary final sample preserves a pause before release.
  if(t>samples[samples.length-1][0])samples.push([t,...samples[samples.length-1].slice(1)]);
  moveCount=samples.length-1;
  const d=derivatives(t,moveCount>=2);
  launch=d.launch;acceleration=d.a;releaseTime=t;duration=t+1.2;
  cancelAnimationFrame(frame);dragging=null;time=t;render();play();
}
DATA.cases.forEach(c=>{
  const opt=document.createElement("option");opt.value=c.id;opt.textContent=names[c.id]||c.id;byId("scene").append(opt);
});
byId("scene").value=DATA.cases.some(c=>c.id==="late")?"late":DATA.cases[0].id;
byId("scene").addEventListener("change",e=>choose(e.target.value));
byId("reset").addEventListener("click",recorded);
byId("play").addEventListener("click",play);
byId("scrub").addEventListener("input",e=>{stop();time=Number(e.target.value)*duration;render()});
byId("release").addEventListener("change",render);
byId("use-accel").addEventListener("change",()=>{byId("smooth").checked=false;render()});
byId("smooth").addEventListener("change",()=>{byId("use-accel").checked=false;render()});
byId("arc").addEventListener("change",render);
byId("when").addEventListener("change",()=>{
  releaseTime=Number(byId("when").value);
  const d=derivatives(releaseTime,true);
  launch=d.launch;acceleration=d.a;
  render();
});
document.querySelectorAll("[data-model]").forEach(b=>b.addEventListener("click",()=>{setModel(b.dataset.model);render()}));
[["Qwen",stages.Qwen],["Ideogram",stages.Ideogram]].forEach(([which,el])=>{
  el.addEventListener("pointerdown",e=>startDrag(e,which,el));
  el.addEventListener("pointermove",e=>{if(dragging && e.pointerId===dragging.id){appendMove(e);render()}});
  el.addEventListener("pointerup",finishDrag);el.addEventListener("pointercancel",finishDrag);
  el.addEventListener("keydown",e=>{
    const directions={ArrowLeft:[-8,0],ArrowRight:[8,0],ArrowUp:[0,-8],ArrowDown:[0,8]};
    if(!directions[e.key])return;e.preventDefault();stop();setModel(which);
    const end=add(scene.grip,directions[e.key]);live=true;moveCount=1;releaseTime=null;
    samples=[[0,...scene.grip],[0.2,...end]];launch=zero();acceleration=zero();duration=0.2;time=duration;render();
  });
});
DATA.credits.forEach(c=>{
  const box=document.createElement("div");box.className="credit";
  const a=document.createElement("a");a.textContent=c.name;a.href=c.url;a.target="_blank";a.rel="noopener";
  const license=document.createElement("a");license.textContent=c.license;license.href=c.license_url;license.target="_blank";license.rel="noopener";
  box.append(a,document.createElement("br"),document.createTextNode(c.author+" · "),license);byId("credits").append(box);
});
setModel("Qwen");choose(byId("scene").value);
</script>
</body>
</html>"""
