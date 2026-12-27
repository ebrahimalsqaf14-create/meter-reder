const $=id=>document.getElementById(id);
const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const HF='https://huggingface.co/majorpurple/utilvision-onnx/resolve/main/';
let det,rec,ready=false,busy=false,stream=null,auto='',photo=null,audio;
let data=[];try{data=JSON.parse(localStorage.readings||'[]')}catch(e){}
const say=(t,c='')=>{$('msg').textContent=t;$('msg').className=c};

function sound(ok){
  audio=audio||new AudioContext();audio.resume();
  (ok?[880,1320]:[300,220]).forEach((f,i)=>{const o=audio.createOscillator(),g=audio.createGain(),t=audio.currentTime+i*.18;
    o.frequency.value=f;g.gain.value=.6;o.connect(g).connect(audio.destination);o.start(t);o.stop(t+.16)});
  navigator.vibrate&&navigator.vibrate(ok?120:[90,60,90]);
}
const canvas=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h});
function tensor(c,f){
  const {width:w,height:h}=c,p=c.getContext('2d').getImageData(0,0,w,h).data,a=new Float32Array(3*w*h);
  for(let i=0;i<w*h;i++)for(let k=0;k<3;k++)a[k*w*h+i]=f(p[i*4+k]);
  return new ort.Tensor('float32',a,[1,3,h,w]);
}
async function run(s,t){return (await s.run({[s.inputNames[0]]:t}))[s.outputNames[0]]}

async function detect(src,x,y,w,h){
  const s=Math.min(640/w,640/h),dx=(640-w*s)/2,dy=(640-h*s)/2,c=canvas(640,640),g=c.getContext('2d');
  g.fillStyle='#727272';g.fillRect(0,0,640,640);g.drawImage(src,x,y,w,h,dx,dy,w*s,h*s);
  const o=await run(det,tensor(c,v=>v/255)),n=o.dims[2],d=o.data;
  let b=0;for(let i=1;i<n;i++)if(d[4*n+i]>d[4*n+b])b=i;
  const bw=d[2*n+b]/s,bh=d[3*n+b]/s;
  return {conf:d[4*n+b],w:bw,h:bh,x:x+(d[b]-dx)/s-bw/2,y:y+(d[n+b]-dy)/s-bh/2};
}
async function recognize(src,box,pad){
  const x=Math.max(0,box.x-box.w*pad),y=Math.max(0,box.y-box.h*pad),
    w=Math.min(src.width-x,box.w*(1+2*pad)),h=Math.min(src.height-y,box.h*(1+2*pad));
  const c=canvas(Math.max(32,Math.min(960,Math.round(96*w/h))),96);
  c.getContext('2d').drawImage(src,x,y,w,h,0,0,c.width,96);
  const o=await run(rec,tensor(c,v=>v/127.5-1)),[,T,N]=o.dims;
  let text='',last=0,min=1;
  for(let t=0;t<T;t++){
    let r=Array.from(o.data.slice(t*N,(t+1)*N));
    const sum=r.reduce((a,b)=>a+b,0);
    if(Math.abs(sum-1)>.01||r.some(v=>v<0)){const m=Math.max(...r),e=r.map(v=>Math.exp(v-m)),z=e.reduce((a,b)=>a+b);r=e.map(v=>v/z)}
    const k=r.indexOf(Math.max(...r));
    if(k&&k!==last){text+=k===11?'.':k-1;min=Math.min(min,r[k])}
    last=k;
  }
  return {text,min};
}
async function read(src){
  const W=src.width,H=src.height;
  let box=await detect(src,0,0,W,H);
  if(box.conf<.6){const b=await detect(src,W*.125,H*.125,W*.75,H*.75);if(b.conf>box.conf)box=b}
  if(box.conf<.25)return null;
  const a=await recognize(src,box,.02),b=await recognize(src,box,.06);
  const good=box.conf>=.5&&a.text===b.text&&Math.min(a.min,b.min)>=.9&&/^\d{3,}(\.\d+)?$/.test(a.text);
  return {box,good,text:a.min>=b.min?a.text:b.text};
}
function showCrop(src,b){
  const c=$('crop');c.width=b.w;c.height=b.h;c.getContext('2d').drawImage(src,b.x,b.y,b.w,b.h,0,0,b.w,b.h);c.hidden=false;
}
const lastOf=m=>[...data].reverse().find(r=>r.m===m);
function accept(src,r){
  photo=src;showCrop(src,r.box);$('val').value=auto=r.text;
  const p=lastOf($('meter').value.trim()),low=p&&+r.text<+p.v;
  if(r.good&&!low){say('تمت القراءة. طابقها مع الصورة ثم احفظ','ok');sound(true)}
  else{say(low?'القراءة أقل من السابقة. تأكد من رقم العداد وأعد المحاولة':'القراءة غير مؤكدة. أعد المحاولة أو صححها يدوياً','bad');sound(false)}
}
function fail(src){
  photo=src;auto='';$('val').value='';$('crop').hidden=true;
  say('لم تُقرأ الشاشة. قرّب الهاتف وحاول مرة أخرى، أو أدخل القراءة يدوياً','bad');sound(false);
}
document.querySelectorAll('input[type=file]').forEach(i=>i.onchange=async()=>{
  const f=i.files[0];i.value='';if(!f)return;
  stop();
  if(!ready||busy){say('انتظر حتى يجهز التطبيق ثم أعد اختيار الصورة','bad');return}
  busy=true;say('جارٍ القراءة…');
  try{
    const bm=await createImageBitmap(f),c=canvas(bm.width,bm.height);c.getContext('2d').drawImage(bm,0,0);
    const r=await read(c);r?accept(c,r):fail(c);
  }catch(e){say('تعذر فتح الصورة: '+e.message,'bad')}
  busy=false;
});
function stop(){if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('cam').hidden=$('torch').hidden=true;$('live').textContent='مسح مباشر'}
$('live').onclick=async()=>{
  if(stream)return stop();
  if(busy)return;
  sound(true);
  try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:{ideal:1920},height:{ideal:1080}}})}
  catch(e){return say('تعذر فتح الكاميرا. اسمح بالوصول إليها','bad')}
  const v=$('video'),mine=stream,track=mine.getVideoTracks()[0];
  v.srcObject=mine;$('cam').hidden=false;await v.play();
  $('live').textContent='إيقاف المسح';$('val').value=auto='';
  let on=false;$('torch').hidden=!track.getCapabilities?.().torch;
  $('torch').onclick=()=>track.applyConstraints({advanced:[{torch:on=!on}]});
  say('ضع شاشة العداد داخل الإطار');
  let prev='',start=Date.now(),best=null;
  while(stream===mine){
    const c=canvas(v.videoWidth,v.videoHeight);c.getContext('2d').drawImage(v,0,0);
    busy=true;const r=await read(c);busy=false;
    if(stream!==mine)return;
    if(r){best={c,r};if(r.good&&r.text===prev){stop();return accept(c,r)}prev=r.good?r.text:''}
    if(Date.now()-start>12000){stop();if(!best)return fail(c);best.r.good=false;return accept(best.c,best.r)}
    await new Promise(q=>setTimeout(q,50));
  }
};
function render(){
  $('list').innerHTML='';$('meters').innerHTML='';
  [...new Set(data.map(r=>r.m))].forEach(m=>$('meters').append(new Option(m)));
  data.slice(-20).reverse().forEach(r=>{const l=document.createElement('li');l.textContent=`العداد ${r.m}: ${r.v} (${new Date(r.t).toLocaleString('ar-u-nu-latn')})`;$('list').append(l)});
  const p=lastOf($('meter').value.trim());$('prev').textContent=p?'القراءة السابقة: '+p.v:'';
}
$('meter').oninput=render;
const store=()=>{localStorage.readings=JSON.stringify(data);render()};
$('save').onclick=()=>{
  const m=$('meter').value.trim().replace(/"/g,''),v=$('val').value.trim();
  if(!m)return say('اكتب رقم العداد أولاً','bad');
  if(!/^\d+(\.\d+)?$/.test(v))return say('القراءة يجب أن تكون أرقاماً إنجليزية، مثل 002284.0','bad');
  const p=lastOf(m);
  if(p&&+v<+p.v&&!confirm(`القراءة ${v} أقل من السابقة ${p.v}. هل تحفظها؟`))return;
  const fixed=v!==auto;
  data.push({m,v,t:Date.now(),manual:fixed});
  try{store()}catch(e){data.pop();return say('لم تُحفظ: ذاكرة المتصفح ممتلئة','bad')}
  if(fixed&&photo&&$('keep').checked)photo.toBlob(b=>{const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=`meter_${m}_${v}.jpg`;a.click()},'image/jpeg',.95);
  photo=null;auto='';$('meter').value=$('val').value='';$('crop').hidden=true;render();say('حُفظت قراءة العداد '+m,'ok');
};
$('undo').onclick=()=>{if(data.length&&confirm('حذف آخر قراءة؟')){data.pop();store()}};
$('csv').onclick=()=>{
  const rows=data.map(r=>`"=""${r.m}""","=""${r.v}""","${new Date(r.t).toLocaleString('en-GB')}",${r.manual?'يدوي':'تلقائي'}`);
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeffرقم العداد,القراءة,التاريخ,الإدخال\n'+rows.join('\n')],{type:'text/csv'}));a.download='readings.csv';a.click();
};
async function load(){
  ready=false;$('live').disabled=true;say('جارٍ تحميل النماذج (أول مرة تحتاج إنترنت)…');
  try{
    if(!window.ort){await new Promise((ok,no)=>{const s=document.createElement('script');s.src=ORT+'ort.wasm.min.js';s.onload=ok;s.onerror=()=>no(new Error('مكتبة التشغيل'));document.head.append(s)});ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=1}
    const open=u=>ort.InferenceSession.create(HF+u,{executionProviders:['wasm']});
    det=det||await open('stage2.onnx');
    rec=null;rec=await open(`stage3_${$('prec').value}.onnx`);
    ready=true;$('live').disabled=false;say('جاهز','ok');
  }catch(e){say('فشل التحميل. تأكد من الإنترنت ثم أعد فتح التطبيق ('+e.message+')','bad')}
}
$('prec').value=localStorage.prec||'fp16';
$('prec').onchange=()=>{if(busy){$('prec').value=localStorage.prec||'fp16';return}stop();localStorage.prec=$('prec').value;load()};
(async()=>{
  render();navigator.storage?.persist?.();
  if('serviceWorker' in navigator){
    await navigator.serviceWorker.register('sw.js');
    if(!navigator.serviceWorker.controller)await new Promise(r=>navigator.serviceWorker.addEventListener('controllerchange',r,{once:true}));
  }
  load();
})();
