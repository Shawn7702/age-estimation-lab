import * as ort from './ort.wasm.bundle.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
const $ = id => document.getElementById(id);
const media=$('media'), view=$('view'), ctx=view.getContext('2d');
const small=(n)=>{const c=document.createElement('canvas'); c.width=c.height=n; return c.getContext('2d',{willReadFrequently:true});};
const det=small(320), crop=small(62);
const status=(msg)=>{if($('status').textContent!==msg)$('status').textContent=msg;};
let sessionPromise, source=null, kind='', url, stream, result, serial=0, busy=false, raf=0, last=-Infinity, ageWindow=[], previous, pending=false;
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));

function models(){
  if(!sessionPromise) sessionPromise=Promise.all(['yunet.onnx','age-openvino.onnx'].map(n=>ort.InferenceSession.create(new URL(n,import.meta.url).href,{executionProviders:['wasm']})))
    .catch(e=>{sessionPromise=null;throw e;});
  return sessionPromise;
}
function tensor(c,n){
  const p=c.getImageData(0,0,n,n).data, size=n*n, b=new Float32Array(3*size);
  for(let i=0;i<size;i++){b[i]=p[i*4+2]; b[i+size]=p[i*4+1]; b[i+2*size]=p[i*4];}
  return new ort.Tensor('float32',b,[1,3,n,n]);
}
function overlap(a,b){
  const w=Math.max(0,Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x));
  const h=Math.max(0,Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
  return w*h/(a.w*a.h+b.w*b.h-w*h||1);
}
function boxes(o, scale, dx, dy, w, h) {
  const candidates=[];
  for(const s of [8,16,32]){
    const cls=o['cls_'+s].data, obj=o['obj_'+s].data, b=o['bbox_'+s].data, width=320/s;
    for(let i=0;i<cls.length;i++){
      const confidence=Math.sqrt(clamp(cls[i],0,1)*clamp(obj[i],0,1));
      if(confidence<.72)continue;
      const bw=Math.exp(b[4*i+2])*s,bh=Math.exp(b[4*i+3])*s;
      const x=(i%width+b[4*i])*s-bw/2,y=(Math.floor(i/width)+b[4*i+1])*s-bh/2;
      const x1=clamp((x-dx)/scale,0,w), y1=clamp((y-dy)/scale,0,h);
      const x2=clamp((x+bw-dx)/scale,0,w),y2=clamp((y+bh-dy)/scale,0,h);
      if(x2-x1>=24&&y2-y1>=24)candidates.push({x:x1,y:y1,w:x2-x1,h:y2-y1,confidence});
    }
  }
  const kept=[];
  for(const b of candidates.sort((a,b)=>b.confidence-a.confidence)) {
    if(!kept.some(a=>overlap(a,b)>.3))kept.push(b);
    if(kept.length===2)break;
  }
  return kept;
}
const dims=s=>s===media?[s.videoWidth,s.videoHeight]:[s.naturalWidth,s.naturalHeight];
function paint(){
  ctx.fillStyle='#0d211e';ctx.fillRect(0,0,640,416);
  if(!source)return;
  if(source===media&&media.readyState<2)return;
  const [w,h]=dims(source);if(!w||!h)return;
  const scale=Math.min(640/w,416/h), W=w*scale,H=h*scale,dx=(640-W)/2,dy=(416-H)/2;
  ctx.drawImage(source,dx,dy,W,H);
  if(result?.box){
    const b=result.box,x=dx+b.x*scale,y=dy+b.y*scale,bw=b.w*scale,bh=b.h*scale;
    ctx.strokeStyle='#ffae82';ctx.lineWidth=3;
    for(const [px,py,d1,d2] of [[x,y,1,1],[x+bw,y,-1,1],[x,y+bh,1,-1],[x+bw,y+bh,-1,-1]]){
      ctx.beginPath();ctx.moveTo(px,py+16*d2);ctx.lineTo(px,py);ctx.lineTo(px+16*d1,py);ctx.stroke();
    }
  }
}
function clear(reset=true){
  serial++;cancelAnimationFrame(raf); if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;
  media.pause();media.srcObject=null;media.removeAttribute('src');media.load();
  if(url)URL.revokeObjectURL(url);url=null;
  source=null;result=null;previous=null;ageWindow=[];kind='';pending=false;
  $('age').textContent='—';$('empty').hidden=false;$('transport').hidden=true;
  $('stop').disabled=true;$('camera').textContent='Start camera';$('source').textContent='NO INPUT';$('mode').textContent='STANDBY';
  if(reset)status('Choose an input to begin.');
  paint();
}
function changed(mode){
  clear(false);kind=mode;$('stop').disabled=false;$('source').textContent=mode.toUpperCase();
  $('mode').textContent='PREPARING';
  status(mode==='camera'?'Waiting for camera permission…':'Opening local media…');
  return serial;
}
function showResult(b,age){
  result={box:b};$('age').textContent=age==null?'—':String(Math.round(age));
  $('mode').textContent=age==null?'NO ESTIMATE':'ON DEVICE';
}
async function infer(token,s){
  const [d,a]=await models(); if(token!==serial)return;
  const [w,h]=dims(s); if(!w||!h)return;
  const scale=320/Math.max(w,h),dx=(320-w*scale)/2,dy=(320-h*scale)/2;
  det.fillStyle='black';det.fillRect(0,0,320,320);det.drawImage(s,dx,dy,w*scale,h*scale);
  const found=boxes(await d.run({[d.inputNames[0]]:tensor(det,320)}),scale,dx,dy,w,h);
  if(token!==serial)return;
  if(found.length!==1){
    ageWindow=[];previous=null;showResult(null,null);
    status(found.length?'More than one face. Show one adult at a time.':'No clear face. Try facing the camera with even lighting.');
    return;
  }
  const b=found[0],px=Math.round(b.x),py=Math.round(b.y),cw=Math.max(1,Math.round(b.w)),ch=Math.max(1,Math.round(b.h));
  crop.drawImage(s,px,py,cw,ch,0,0,62,62);
  const age=(await a.run({data:tensor(crop,62)})).age.data[0]*100;
  if(token!==serial)return;
  if(!Number.isFinite(age)||age<18||age>75){
    ageWindow=[];previous=null;showResult(b,null);status('Model output is outside its supported adult range.');return;
  }
  if(kind==='camera'||kind==='video'){
    if(previous&&overlap(previous,b)<.2)ageWindow=[];
    previous=b;
    ageWindow.push(age);if(ageWindow.length>5)ageWindow.shift();
    const sorted=[...ageWindow].sort((x,y)=>x-y);
    showResult(b,sorted[Math.floor(sorted.length/2)]);
  }else showResult(b,age);
  status(kind==='camera'?'Camera running. Nothing is uploaded.':kind==='video'?'Estimating on this device as the video plays.':'Estimate ready. The photo never left this device.');
}
function pump(token){
  if(token!==serial)return;
  const tick=t=>{
    if(token!==serial)return;
    paint();
    if(kind==='video'&&!document.activeElement?.isSameNode($('seek'))&&Number.isFinite(media.duration))$('seek').value=media.currentTime;
    if(!busy&&source&&(pending||(source===media&&!media.paused&&!media.ended&&!media.seeking))&&t-last>=150&&(source!==media||media.readyState>=2)){
      pending=false;busy=true;last=t;
      if(!sessionPromise)status('Loading local model files on first use…');
      infer(token,source).catch(()=>{if(token===serial){showResult(null,null);status('The model could not run in this browser. Try reloading in a recent Chrome, Edge, Firefox, or Safari.');}}).finally(()=>{busy=false; if(token===serial)paint();});
    }
    raf=requestAnimationFrame(tick);
  };
  last=-Infinity;pending=true;raf=requestAnimationFrame(tick);
}
function image(m,uri){
  const token=changed(m);
  if(uri instanceof File){url=URL.createObjectURL(uri);uri=url;}
  const im=new Image();
  im.onload=()=>{if(token!==serial)return;source=im;$('empty').hidden=true;pump(token);};
  im.onerror=()=>{if(token===serial){clear(false);status('This photo format could not be opened. Try JPEG, PNG, or WebP.');}};
  im.src=uri;
}
function video(file){
  const token=changed('video');url=URL.createObjectURL(file);
  media.onloadeddata=()=>{
    if(token!==serial)return;
    media.onloadeddata=null;source=media;$('empty').hidden=true;$('transport').hidden=false;
    if(Number.isFinite(media.duration))$('seek').max=media.duration;
    $('play').textContent='Play';pump(token);
    media.play().then(()=>{if(token===serial)$('play').textContent='Pause';}).catch(()=>status('Select Play to start the video.'));
  };
  media.onerror=()=>{if(token===serial){clear(false);status('This video could not be decoded. Try H.264 MP4 or WebM.');}};
  media.src=url; media.load();
}
async function camera(){
  if(kind==='camera'){clear();return;}
  const token=changed('camera');
  $('camera').textContent='Stop camera';
  if(!navigator.mediaDevices?.getUserMedia){clear(false);status('Camera needs a supported browser on HTTPS. Photos and videos still work.');return;}
  try{
    const acquired=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'user'},width:{ideal:640},height:{ideal:480}}});
    if(token!==serial){acquired.getTracks().forEach(t=>t.stop());return;}
    stream=acquired;
    for(const track of stream.getTracks())track.addEventListener('ended',()=>{if(token===serial){clear(false);status('The camera was disconnected.');}});
    media.onloadeddata=null;media.onerror=null;media.srcObject=stream;await media.play();
    if(token!==serial)return;
    source=media;$('empty').hidden=true;pump(token);
  }catch(error){
    if(token!==serial)return;
    clear(false);status(error.name==='NotAllowedError'?'Camera permission wasn’t granted. You can still choose a photo or video.':'Could not start the camera. Check that it is connected and not in use.');
  }
}
$('photoButton').onclick=()=>$('photo').click();
$('videoButton').onclick=()=>$('fileVideo').click();
$('photo').onchange=ev=>{const f=ev.target.files[0];ev.target.value='';if(f)image('photo',f);};
$('fileVideo').onchange=ev=>{const f=ev.target.files[0];ev.target.value='';if(f)video(f);};
$('sample').onclick=()=>image('sample','portrait.jpg');
$('camera').onclick=camera;$('stop').onclick=()=>clear();
$('play').onclick=async()=>{if(!media.paused){media.pause();$('play').textContent='Play';}else{if(media.ended)media.currentTime=0;try{await media.play();$('play').textContent='Pause';}catch{status('Could not resume this video.');}}};
$('seek').oninput=()=>{if(kind==='video'&&Number.isFinite(media.duration)){media.currentTime=Number($('seek').value);ageWindow=[];previous=null;result=null;}};
media.addEventListener('seeked',()=>{if(kind==='video')pending=true;});
media.addEventListener('ended',()=>{if(kind==='video')$('play').textContent='Replay';});
window.addEventListener('pagehide',()=>clear(false));
document.addEventListener('visibilitychange',()=>{if(document.hidden&&kind==='camera')clear();});
paint();
