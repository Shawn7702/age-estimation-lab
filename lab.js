(() => {
"use strict";
const $ = id => document.getElementById(id);
const svg = $("chart"), step = $("step"), play = $("play");
const modes = ["exposure", "blur", "resolution"];
const labels = {exposure:"Exposure", blur:"Blur", resolution:"Resolution"};
const notes = {
 exposure:"Brightness is scaled in exposure stops. 0 EV is the unchanged reference.",
 blur:"Gaussian blur softens spatial detail. σ is the Gaussian standard deviation in pixels.",
 resolution:"The crop is downsampled and then enlarged back to the same display size."
};
const groups = Object.fromEntries(modes.map(key => [key, RECORDING.filter(r => r.condition === key)]));
const all = RECORDING.map(r => r.estimate).filter(Number.isFinite);
const lo = Math.floor((Math.min(...all) - 1) / 2) * 2, hi = Math.ceil((Math.max(...all) + 1) / 2) * 2;
const fmt = (m, value) => m === "exposure" ? (value > 0 ? "+" : "") + value.toFixed(2) + " EV" :
 m === "blur" ? "σ " + value.toFixed(1) + " px" : value + " × " + value + " px";
const padding = n => String(n).padStart(2,"0");
let mode = "exposure", timer = null;
function median(values) {
 const sorted = [...values].sort((a,b) => a-b), i = sorted.length >> 1;
 return sorted.length % 2 ? sorted[i] : (sorted[i-1] + sorted[i])/2;
}
function draw(rows, index) {
 const ns = "http://www.w3.org/2000/svg";
 const add = (tag, attrs, content) => {
  const el = document.createElementNS(ns, tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,String(v));
  if (content !== undefined) el.textContent = content;
  svg.append(el); return el;
 };
 const x = i => 32 + 514*i/(rows.length-1), y = v => 144 - 130*(v-lo)/(hi-lo);
 svg.replaceChildren();
 for (let n=lo; n<=hi; n+=2) {
  add("line",{x1:32,x2:546,y1:y(n),y2:y(n),stroke:"#c6c4b8","stroke-width":.7});
  add("text",{x:23,y:y(n)+4,"text-anchor":"end",fill:"#54574d","font-size":11},n);
 }
 add("line",{x1:x(index),x2:x(index),y1:9,y2:147,stroke:"#827b6d","stroke-dasharray":"3 4"});
 let history=[];
 const smooth=rows.map(r => {
  if (!Number.isFinite(r.estimate)) return null;
  history.push(r.estimate); return median(history.slice(-15));
 });
 function path(values,color,dash) {
  let d="", prev=false;
  values.forEach((v,i) => {
   if (!Number.isFinite(v)) {prev=false; return;}
   d+=(prev?" L":" M")+x(i)+" "+y(v); prev=true;
  });
  add("path",{d,fill:"none",stroke:color,"stroke-width":2,"stroke-dasharray":dash,"stroke-linejoin":"round"});
 }
 path(smooth,"#54574d","5 4"); path(rows.map(r=>r.estimate),"#af391e","none");
 rows.forEach((r,i) => {
  if (Number.isFinite(r.estimate)) add("circle",{cx:x(i),cy:y(r.estimate),r:i===index?5:2.4,fill:"#af391e",stroke:i===index?"#f5f2e9":"none","stroke-width":1.5});
  else add("text",{x:x(i),y:156,"text-anchor":"middle",fill:"#54574d","font-size":11},"×");
 });
 svg.setAttribute("aria-label",labels[mode]+" model output. Sample "+(index+1)+": "+
  (Number.isFinite(rows[index].estimate)?rows[index].estimate.toFixed(1)+" years":"no face detected"));
}
function render() {
 const rows = groups[mode], index = Number(step.value), row = rows[index], box=$("box");
 const selected = padding(index+1)+" / "+rows.length, setting=fmt(mode,row.setting);
 const values=rows.map(r=>r.estimate).filter(Number.isFinite);
 $("stepTag").textContent="Sample "+selected;
 $("stepText").textContent=selected;
 step.setAttribute("aria-valuetext","Sample "+(index+1)+" of "+rows.length+", "+setting);
 $("frameValue").textContent=setting;
 $("photo").setAttribute("aria-label","Synthetic adult portrait · "+labels[mode]+" · "+setting);
 $("raw").textContent=Number.isFinite(row.estimate)?row.estimate.toFixed(1):"Not detected";
 $("raw").nextElementSibling.hidden=!Number.isFinite(row.estimate);
 $("spread").textContent=values.length?(Math.max(...values)-Math.min(...values)).toFixed(1)+" yr":"—";
 $("spread").nextElementSibling.textContent=values.length+" / "+rows.length+" detected";
 $("startLabel").textContent=fmt(mode,rows[0].setting);
 $("endLabel").textContent=fmt(mode,rows.at(-1).setting);
 $("conditionNote").textContent=notes[mode]+(row.box?"":" No face was detected at this setting.");
 const frame = RECORDING.indexOf(row);
 $("photo").style.backgroundPosition=(frame%5)*25+"% "+Math.floor(frame/5)*12.5+"%";
 box.hidden=!row.box;
 if (row.box) ["left","top","width","height"].forEach((key,i)=>{box.style[key]=row.box[i]*100/640+"%";});
 draw(rows,index);
}
function stop() {
 if(timer!==null) clearInterval(timer);
 timer=null;
 play.textContent="▶ Play";
 play.setAttribute("aria-label","Play samples");
}
play.addEventListener("click",()=>{
 if(timer!==null) return stop();
 if(Number(step.value)>=Number(step.max)) step.value=0;
 render();
 play.textContent="❚❚ Pause";
 play.setAttribute("aria-label","Pause samples");
 timer=setInterval(()=>{
  if(Number(step.value)<Number(step.max)){ step.value=Number(step.value)+1; render(); }
  if(Number(step.value)>=Number(step.max)) stop();
 },370);
});
step.addEventListener("input",()=>{stop();render();});
document.querySelectorAll("[data-mode]").forEach(button=>button.addEventListener("click",()=>{
 if(mode===button.dataset.mode) return;
 stop(); mode=button.dataset.mode;
 step.value=mode==="exposure"?7:0;
 document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
 render();
}));
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop();});
render();
})();
