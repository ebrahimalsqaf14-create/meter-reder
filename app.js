const $=id=>document.getElementById(id);
const ORT=new URL('ort/',location.href).href;
const shot=document.createElement('canvas');shot.hidden=true;shot.style.cssText='width:100%;border-radius:8px';$('crop').before(shot);
const HF='https://huggingface.co/majorpurple/utilvision-onnx/resolve/main/';
let det,rec,ready=false,busy=false,stream=null,auto='',photo=null,audio;
let lastBox=null,data=[];try{data=JSON.parse(localStorage.readings||'[]')}catch(e){}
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
function rotate(src,deg){
  if(!deg)return src;
  const a=deg*Math.PI/180,s=Math.abs(Math.sin(a)),k=Math.abs(Math.cos(a)),
    c=canvas(Math.round(src.width*k+src.height*s),Math.round(src.width*s+src.height*k)),g=c.getContext('2d');
  g.translate(c.width/2,c.height/2);g.rotate(a);g.drawImage(src,-src.width/2,-src.height/2);return c;
}
// نفس طريقة الإصدار الأول على منطقة محددة [x,y,w,h] بنسب من الصورة
const digits=t=>t.replace(/\D/g,'');
const norm=t=>{const d=digits(t);return d.length>1?(Number(d)/10).toFixed(1):d};
const seen=new WeakMap();
async function basic(src,live,[rx,ry,rw,rh]=[0,0,1,1]){
  const W=src.width,H=src.height,x=rx*W,y=ry*H,w=rw*W,h=rh*H;
  const box=await detect(src,x,y,w,h),m=w*.01;
  if(box.conf<.25||box.w<8||box.h<4)return null;
  if((rx>0&&box.x<x+m)||(rx+rw<1&&box.x+box.w>x+w-m))return null;
  if(!live){const l=seen.get(src)||[];seen.set(src,l);
    if(l.some(o=>Math.abs(o.x-box.x)<box.w*.08&&Math.abs(o.y-box.y)<box.h*.15&&Math.abs(o.w-box.w)<box.w*.15))return null;l.push(box)}
  const a=await recognize(src,box,.02),b=live||a.min>=.98?a:await recognize(src,box,.06);
  const good=box.conf>=.5&&digits(a.text)===digits(b.text)&&Math.min(a.min,b.min)>=.9&&digits(a.text).length>=4;
  return {src,box,good,text:norm(a.min>=b.min?a.text:b.text),min:a.min};
}
async function read(src){
  let first=await basic(src,false);
  if(!first||first.box.conf<.6){const c=await basic(src,false,[.125,.125,.75,.75]);if(c&&(!first||c.box.conf>first.box.conf))first=c}
  if(first?.good)return first;
  let spare=null;const t0=performance.now(),late=()=>performance.now()-t0>6000;
  const more=async(img,reg)=>{if(late())return null;const r=await basic(img,false,reg);if(r&&r.box.conf>=.4&&!spare)spare=r;return r?.good?r:null};
  let r;
  if(r=await more(src,[.2,.2,.6,.6]))return r;
  for(const y of [0,.25,.5])for(const x of [0,.25,.5])if(r=await more(src,[x,y,.5,.5]))return r;
  for(const d of [-12,12,-90,90]){
    if(late())break;
    const t=rotate(src,d);
    if(r=await more(t,[0,0,1,1]))return r;
    if(r=await more(t,[.2,.2,.6,.6]))return r;
  }
  return first||spare;
}
function showCrop(src,b){
  shot.width=Math.min(960,src.width);shot.height=Math.round(src.height*shot.width/src.width);
  const k=shot.width/src.width,g=shot.getContext('2d');g.drawImage(src,0,0,shot.width,shot.height);
  g.strokeStyle='#19c463';g.lineWidth=4;g.strokeRect(b.x*k,b.y*k,b.w*k,b.h*k);shot.hidden=false;
  const c=$('crop');c.width=b.w;c.height=b.h;c.getContext('2d').drawImage(src,b.x,b.y,b.w,b.h,0,0,b.w,b.h);c.hidden=false;
}
const lastOf=m=>[...data].reverse().find(r=>r.m===m);
function accept(src,r){
  lastBox=null;
  src=r.src;photo=src;showCrop(src,r.box);$('val').value=auto=r.text;
  const p=lastOf($('meter').value.trim()),low=p&&+r.text<+p.v;
  if(r.good&&!low){say('تمت القراءة. طابقها مع الصورة ثم احفظ','ok');sound(true)}
  else{say(low?'القراءة أقل من السابقة. تأكد من رقم العداد وأعد المحاولة':'القراءة غير مؤكدة. أعد المحاولة أو صححها يدوياً','bad');sound(false)}
}
function fail(src){
  lastBox=null;setTimeout(()=>manualBtn.click(),300);
  photo=src;auto='';$('val').value='';$('crop').hidden=shot.hidden=true;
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
  const z=track.getCapabilities?.().zoom;
  if(z){let el=$('zoom');if(!el){el=document.createElement('input');el.type='range';el.id='zoom';el.setAttribute('aria-label','التقريب');$('cam').append(el)}
    el.min=z.min;el.max=Math.min(z.max,5);el.step=.1;el.value=z.min;el.oninput=()=>track.applyConstraints({advanced:[{zoom:+el.value}]})}
  $('torch').onclick=()=>track.applyConstraints({advanced:[{torch:on=!on}]});
  say('ضع شاشة العداد داخل الإطار وثبّت الهاتف');
  $('crop').hidden=shot.hidden=true;
  const angles=[[0],[0,[.05,.2,.9,.6]],[-10],[10]];let ai=0;const votes=new Map();let start=Date.now(),last=null;
  while(stream===mine){
    const c=canvas(v.videoWidth,v.videoHeight);c.getContext('2d').drawImage(v,0,0);
    const t=performance.now();busy=true;let r=null;
    try{r=await basic(rotate(c,angles[ai][0]),true,angles[ai][1])}catch(e){busy=false;stop();return say('خطأ في القراءة: '+e.message,'bad')}
    busy=false;
    if(stream!==mine)return;
    const sec=((performance.now()-t)/1000).toFixed(1);
    if(!r?.good)ai=(ai+1)%angles.length;
    if(r){last={c,r};
      if(r.good){const o=votes.get(r.text)||{n:0,min:0};o.n++;if(r.min>o.min)Object.assign(o,{min:r.min,c,r});votes.set(r.text,o)}}
    const [top,second]=[...votes.values()].sort((a,b)=>b.n-a.n);
    const need=2;
    if(top&&top.n>=need&&top.n>=2*(second?.n||0)){stop();return accept(top.c,top.r)}
    say(top?`الأقرب ${top.r.text}، تطابق ${top.n} من ${need} (${sec} ث للإطار)`:`جارٍ البحث (${sec} ث للإطار)`);
    if(Date.now()-start>30000){stop();const x=top||last;if(!x)return fail(c);x.r.good=false;return accept(x.c,x.r)}
    await new Promise(q=>setTimeout(q,30));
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
  const m=$('meter').value.trim().replace(/"/g,''),v=$('val').value.trim().replace(/^0+(?=\d)/,'');
  if(!m)return say('اكتب رقم العداد أولاً','bad');
  if(!/^\d+(\.\d+)?$/.test(v))return say('القراءة يجب أن تكون أرقاماً إنجليزية، مثل 002284.0','bad');
  const p=lastOf(m);
  if(p&&+v<+p.v&&!confirm(`القراءة ${v} أقل من السابقة ${p.v}. هل تحفظها؟`))return;
  const fixed=v!==auto;
  data.push({m,v,t:Date.now(),manual:fixed});
  try{store()}catch(e){data.pop();return say('لم تُحفظ: ذاكرة المتصفح ممتلئة','bad')}
  if(fixed&&photo&&$('keep').checked)photo.toBlob(b=>{const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=lastBox?sampleName(v,lastBox):`meter_${m}_${v}.jpg`;a.click()},'image/jpeg',.95);
  photo=null;auto='';$('meter').value=$('val').value='';$('crop').hidden=shot.hidden=true;render();say('حُفظت قراءة العداد '+m,'ok');
};
$('undo').onclick=()=>{if(data.length&&confirm('حذف آخر قراءة؟')){data.pop();store()}};
$('csv').textContent='تصدير Excel (xlsx)';
$('csv').onclick=()=>exportXlsx(data);
async function load(){
  ready=false;$('live').disabled=true;say('جارٍ تحميل النماذج (أول مرة تحتاج إنترنت)…');
  try{
    if(!window.ort){await new Promise((ok,no)=>{const s=document.createElement('script');s.src=ORT+(localStorage.gpu?'ort.webgpu.min.js':'ort.wasm.min.js');s.onload=ok;s.onerror=()=>no(new Error('مكتبة التشغيل'));document.head.append(s)});ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=crossOriginIsolated&&!localStorage.nothreads?Math.min(4,navigator.hardwareConcurrency):1}
    gpu=!!localStorage.gpu&&!!(await navigator.gpu?.requestAdapter().catch(()=>null));
    const open=u=>ort.InferenceSession.create(HF+u,{executionProviders:gpu?['webgpu','wasm']:['wasm']});
    det=det||await open('stage2.onnx');
    rec=null;rec=await open(`stage3_${$('prec').value}.onnx`);
    say('تهيئة أولى…');
    await run(det,new ort.Tensor('float32',new Float32Array(3*640*640),[1,3,640,640]));
    await run(rec,new ort.Tensor('float32',new Float32Array(3*96*384),[1,3,96,384]));
    ready=true;$('live').disabled=false;say(`جاهز - الإصدار 9 (${gpu?'المعالج الرسومي':'أنوية المعالجة: '+ort.env.wasm.numThreads})`,'ok');
  }catch(e){if(gpu){localStorage.removeItem('gpu');return location.reload()}
    if(window.ort&&ort.env.wasm.numThreads>1&&!det){localStorage.nothreads=1;return location.reload()}
    say('فشل التحميل. تأكد من الإنترنت ثم أعد فتح التطبيق ('+e.message+')','bad')}
}
$('prec').value=localStorage.prec||'fp16';
$('prec').onchange=()=>{if(busy){$('prec').value=localStorage.prec||'fp16';return}stop();localStorage.prec=$('prec').value;load()};
(async()=>{
  render();navigator.storage?.persist?.();
  if('serviceWorker' in navigator){
    await navigator.serviceWorker.register('sw.js');
    if(!navigator.serviceWorker.controller)await new Promise(r=>navigator.serviceWorker.addEventListener('controllerchange',r,{once:true}));
  }
  if(!crossOriginIsolated&&!sessionStorage.reloaded){sessionStorage.reloaded=1;return location.reload()}
  load();
})();

// واجهة الدفعة
document.head.insertAdjacentHTML('beforeend','<style>#bt{display:none}body.batch #bt{display:block}body.batch>*:not(h1,#msg,#tab,#bt,#ed,script){display:none!important}progress{width:100%;height:18px}.card{background:#fff;border-radius:8px;padding:8px;border:3px solid var(--bad)}.card.ok{border-color:var(--ok)}.card img{width:100%;max-height:45vh;object-fit:contain}.card input{margin:4px 0}#ed{position:fixed;inset:0;background:var(--bg);overflow:auto;padding:10px;z-index:9}#ed canvas{width:100%;touch-action:none}</style>');
$('msg').insertAdjacentHTML('beforebegin','<div class="row" id="tab"><button id="t1">قراءة واحدة</button><button id="t2">دفعة صور</button></div>');
document.body.insertAdjacentHTML('beforeend','<div id="bt"><label class="btn main">اختيار الصور<input id="many" type="file" accept="image/*" multiple></label><progress id="bar" value="0" max="1"></progress><div id="count"></div><div class="row"><button id="cancel">إيقاف</button><button id="clear">مسح الدفعة</button></div><div id="cards"></div><div class="row"><button id="back">السابق</button><b id="pos"></b><button id="next">التالي</button></div><button id="export" class="main">تصدير إلى Excel (xlsx)</button></div><div id="ed" hidden><p>اسحب المربع فوق الأرقام فقط، واسحب الدائرة لتغيير حجمه. عدّل الميلان حتى تستوي الأرقام.</p><canvas></canvas><input id="ang" type="range" min="-90" max="90" value="0" aria-label="الميلان"><div class="row"><button id="edok" class="main">اقرأ المربع</button><button id="edno">إلغاء</button></div></div>');

// محرر المربع اليدوي
function editor(src,done){
  const cv=$('ed').querySelector('canvas'),g=cv.getContext('2d');let img,r,drag=null;
  const draw=()=>{g.drawImage(img,0,0);g.strokeStyle='#19c463';g.fillStyle='#19c463';g.lineWidth=img.width/150;g.strokeRect(r.x,r.y,r.w,r.h);g.beginPath();g.arc(r.x+r.w,r.y+r.h,img.width/30,0,7);g.fill()};
  const turn=()=>{img=rotate(src,+$('ang').value);cv.width=img.width;cv.height=img.height;r={x:img.width*.25,y:img.height*.45,w:img.width*.5,h:img.width*.13};draw()};
  const at=e=>{const b=cv.getBoundingClientRect(),k=cv.width/b.width;return {x:(e.clientX-b.left)*k,y:(e.clientY-b.top)*k}};
  cv.onpointerdown=e=>{const p=at(e),size=Math.hypot(p.x-r.x-r.w,p.y-r.y-r.h)<img.width/12;drag={size,dx:p.x-r.x,dy:p.y-r.y};cv.setPointerCapture(e.pointerId)};
  cv.onpointermove=e=>{if(!drag)return;const p=at(e);if(drag.size){r.w=Math.max(30,p.x-r.x);r.h=Math.max(15,p.y-r.y)}else{r.x=p.x-drag.dx;r.y=p.y-drag.dy}draw()};
  cv.onpointerup=cv.onpointercancel=()=>drag=null;
  $('ang').value=0;$('ang').oninput=turn;$('ed').hidden=false;turn();
  $('edno').onclick=()=>$('ed').hidden=true;
  $('edok').onclick=async()=>{
    if(busy||!ready)return;busy=true;
    const box={...r,conf:1},a=await recognize(img,box,0),b=await recognize(img,box,.04);
    busy=false;$('ed').hidden=true;done({src:img,box,good:false,text:norm((a.min>=b.min?a:b).text)});
  };
}
const sampleName=(v,b)=>`train_${v}_x${b.x|0}_y${b.y|0}_w${b.w|0}_h${b.h|0}.jpg`;
const download=(c,name)=>c.toBlob(b=>{const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=name;a.click()},'image/jpeg',.92);
const manualBtn=document.createElement('button');manualBtn.textContent='تحديد المكان يدوياً';$('save').parentNode.before(manualBtn);
manualBtn.onclick=()=>{
  if(!photo)return say('التقط أو اختر صورة أولاً','bad');
  editor(photo,r=>{photo=r.src;lastBox=r.box;auto='';$('val').value=r.text;showCrop(r.src,r.box);say('طابق القراءة مع الصورة ثم احفظ','bad')});
};

let items=[],cancel=false,running=false,cur=0;const files=new Map();
try{items=JSON.parse(localStorage.batch||'[]')}catch(e){}
const keepBatch=()=>{try{localStorage.batch=JSON.stringify(items)}catch(e){say('الذاكرة ممتلئة. صدّر الدفعة الآن','bad')}};
const shrink=(src,x,y,w,h,max)=>{const k=Math.min(1,max/w),c=canvas(Math.max(1,w*k|0),Math.max(1,h*k|0));c.getContext('2d').drawImage(src,x,y,w,h,0,0,c.width,c.height);return c.toDataURL('image/jpeg',.7)};
async function load1(f){
  const bm=await createImageBitmap(f),k=Math.min(1,3000/Math.max(bm.width,bm.height)),c=canvas(bm.width*k|0,bm.height*k|0);
  c.getContext('2d').drawImage(bm,0,0,c.width,c.height);bm.close();return c;
}
const crop=(it,r)=>{const b=r.box;it.v=r.text;it.crop=shrink(r.src,b.x,b.y,b.w,b.h,480)};
function show(i){
  cur=Math.max(0,Math.min(i,items.length-1));const it=items[cur];
  $('cards').innerHTML='';$('pos').textContent=it?`${cur+1} / ${items.length}`:'';
  if(!it)return;
  const d=document.createElement('div');d.className='card'+(it.ok?' ok':'');
  d.innerHTML='<div></div><img><img><input placeholder="رقم العداد" inputmode="numeric" list="meters"><input placeholder="القراءة" inputmode="decimal" dir="ltr"><small></small><button>تحديد المكان يدوياً</button>';
  const [title,full,cut,m,v,note,fix]=d.children;
  title.textContent=`${it.name} - ${it.ok?'مؤكدة، طابقها':it.v?'تحتاج مراجعة':'لم يُعثر على القراءة'}`;
  full.src=it.thumb;if(it.crop)cut.src=it.crop;else cut.hidden=true;
  m.value=it.m;v.value=it.v;
  const check=()=>{const p=lastOf(it.m);note.textContent=p&&it.v&&+it.v<+p.v?'تنبيه: أقل من القراءة السابقة '+p.v:''};
  m.oninput=()=>{it.m=m.value.trim().replace(/"/g,'');keepBatch();check()};
  v.oninput=()=>{it.v=v.value.trim().replace(/^0+(?=\d)/,'');keepBatch();check()};
  fix.onclick=async()=>{
    const f=files.get(it.id);
    if(!f)return say('أعيد فتح التطبيق. اختر هذه الصورة من جديد لتحديدها يدوياً','bad');
    editor(await load1(f),r=>{crop(it,r);it.ok=false;it.sample={name:f.name,x:r.box.x|0,y:r.box.y|0,w:r.box.w|0,h:r.box.h|0,angle:+$('ang').value};keepBatch();show(cur)});
  };
  check();$('cards').append(d);
}
let sx=0;
$('cards').ontouchstart=e=>sx=e.touches[0].clientX;
$('cards').ontouchend=e=>{const d=e.changedTouches[0].clientX-sx;if(Math.abs(d)>70&&e.target.tagName!=='INPUT')show(cur+(d>0?1:-1))};
$('back').onclick=()=>show(cur-1);$('next').onclick=()=>show(cur+1);show(0);
const tab=b=>{if(running&&!b)return;stop();document.body.classList.toggle('batch',b)};
$('t1').onclick=()=>tab(false);$('t2').onclick=()=>tab(true);
$('cancel').onclick=()=>cancel=true;
$('clear').onclick=()=>{if(!running&&confirm('مسح كل نتائج الدفعة؟')){items=[];files.clear();keepBatch();show(0);$('count').textContent='';$('bar').value=0}};
$('many').onchange=async()=>{
  const list=[...$('many').files];$('many').value='';
  if(!ready||busy)return say('انتظر حتى يجهز التطبيق ثم أعد اختيار الصور','bad');
  busy=running=true;cancel=false;$('bar').max=list.length;$('bar').value=0;
  let lock;try{lock=await navigator.wakeLock?.request('screen')}catch(e){}
  const start=Date.now(),first=items.length;let n=0;
  for(const f of list){
    if(cancel)break;
    $('count').textContent=`جارٍ قراءة ${n+1} من ${list.length}`+(n?`، المتبقي نحو ${Math.ceil((Date.now()-start)/n*(list.length-n)/1000)} ثانية`:'');
    const it={id:`${Date.now()}-${n}`,name:f.name,m:'',v:'',ok:false,thumb:'',crop:''};files.set(it.id,f);
    try{
      const c=await load1(f);it.thumb=shrink(c,0,0,c.width,c.height,480);
      const r=await read(c);if(r){crop(it,r);it.ok=r.good}
    }catch(e){it.name+=' (تعذر قراءتها)'}
    items.push(it);keepBatch();$('bar').value=++n;
  }
  lock?.release();busy=running=false;show(first);
  $('count').textContent=`انتهت قراءة ${n} من ${list.length} خلال ${Math.round((Date.now()-start)/1000)} ثانية. راجع النتائج واكتب أرقام العدادات`;sound(true);
};
$('export').onclick=async()=>{
  if(running||!items.length||!exportXlsx(items))return;
  items.forEach(i=>{if(rowOf(i.m)&&isNum(i.v)&&!i.saved){data.push({m:i.m,v:i.v,t:Date.now(),manual:!!i.sample});i.saved=true}});
  keepBatch();try{store()}catch(e){}
  if($('keep').checked)for(const i of items){const x=i.sample,f=files.get(i.id);
    if(x&&f&&i.v&&!x.done){download(rotate(await load1(f),x.angle),sampleName(i.v,x));x.done=true}}
};

const quick=document.createElement('button');quick.textContent='التقط وأنزل يدك';quick.className='main';$('cam').append(quick);
quick.onclick=async()=>{
  if(!stream||!ready)return;
  const v=$('video'),shots=[];
  for(let i=0;i<3&&stream;i++){const c=canvas(v.videoWidth,v.videoHeight);c.getContext('2d').drawImage(v,0,0);shots.push(c);await new Promise(q=>setTimeout(q,200))}
  stop();navigator.vibrate?.(200);say('تم الالتقاط، أنزل يدك. جارٍ القراءة…');
  while(busy)await new Promise(q=>setTimeout(q,50));
  busy=true;
  try{
    let hit=null;
    for(const c of shots){const r=await basic(c,true);if(!r?.good)continue;
      if(hit&&hit.text===r.text){hit=r;hit.good=true;break}
      if(!hit)hit=r;r.good=false}
    if(!hit||!hit.good){const r=await read(shots[1]||shots[0]);if(r&&(r.good||!hit))hit=r}
    hit?accept(hit.src,hit):fail(shots[0]);
  }catch(e){say('خطأ في القراءة: '+e.message,'bad')}
  busy=false;
};

// ملف xlsx بعمود واحد: رقم الصف = رقم العداد
const isNum=v=>/^\d+(\.\d+)?$/.test(v);
const rowOf=m=>{const n=Number(String(m).replace(/[٠-٩]/g,d=>d.charCodeAt(0)-1632).trim());return Number.isInteger(n)&&n>0&&n<=1048576?n:0};
function zip(files){
  const enc=new TextEncoder(),parts=[],dir=[];let off=0;
  const crc=b=>{let c=~0;for(const x of b){c^=x;for(let k=0;k<8;k++)c=c>>>1^(0xEDB88320&-(c&1))}return ~c>>>0};
  const head=(n,list)=>{const a=new Uint8Array(n),d=new DataView(a.buffer);for(const [o,v,size] of list)size===2?d.setUint16(o,v,true):d.setUint32(o,v,true);return a};
  for(const [name,text] of files){
    const n=enc.encode(name),b=enc.encode(text),c=crc(b);
    parts.push(head(30,[[0,0x04034b50],[4,20,2],[14,c],[18,b.length],[22,b.length],[26,n.length,2]]),n,b);
    dir.push(head(46,[[0,0x02014b50],[4,20,2],[6,20,2],[16,c],[20,b.length],[24,b.length],[28,n.length,2],[42,off]]),n);
    off+=30+n.length+b.length;
  }
  const size=dir.reduce((a,x)=>a+x.length,0);
  return [...parts,...dir,head(22,[[0,0x06054b50],[8,files.length,2],[10,files.length,2],[12,size],[16,off]])];
}
function exportXlsx(list){
  const rows=new Map();let bad=0,dup=0;
  for(const i of list){const n=rowOf(i.m);if(!n||!isNum(i.v)){bad++;continue}if(rows.has(n))dup++;rows.set(n,i.v)}
  if(!rows.size){say('لا توجد قراءات لها رقم عداد صحيح','bad');return false}
  if(list!==data&&(bad||dup)&&!confirm(`${bad} بلا رقم عداد أو قراءة صحيحة (لن تُصدَّر)، و${dup} رقم مكرر (تُعتمد الأخيرة). متابعة؟`))return false;
  const x='<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',pk='http://schemas.openxmlformats.org/',rel=pk+'officeDocument/2006/relationships',
    main=pk+'spreadsheetml/2006/main',ct='application/vnd.openxmlformats-officedocument.spreadsheetml.';
  const cells=[...rows].sort((a,b)=>a[0]-b[0]).map(([n,v])=>`<row r="${n}"><c r="A${n}" s="1"><v>${Number(v)}</v></c></row>`).join('');
  const parts=zip([
    ['[Content_Types].xml',`${x}<Types xmlns="${pk}package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="${ct}sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="${ct}worksheet+xml"/><Override PartName="/xl/styles.xml" ContentType="${ct}styles+xml"/></Types>`],
    ['_rels/.rels',`${x}<Relationships xmlns="${pk}package/2006/relationships"><Relationship Id="rId1" Type="${rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>`],
    ['xl/workbook.xml',`${x}<workbook xmlns="${main}" xmlns:r="${rel}"><sheets><sheet name="القراءات" sheetId="1" r:id="rId1"/></sheets></workbook>`],
    ['xl/_rels/workbook.xml.rels',`${x}<Relationships xmlns="${pk}package/2006/relationships"><Relationship Id="rId1" Type="${rel}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="${rel}/styles" Target="styles.xml"/></Relationships>`],
    ['xl/styles.xml',`${x}<styleSheet xmlns="${main}"><numFmts count="1"><numFmt numFmtId="164" formatCode="0.0"/></numFmts><fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="2"><xf/><xf numFmtId="164" applyNumberFormat="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>`],
    ['xl/worksheets/sheet1.xml',`${x}<worksheet xmlns="${main}"><sheetData>${cells}</sheetData></worksheet>`]]);
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(parts,{type:ct+'sheet'}));a.download=`readings-${new Date().toISOString().slice(0,10)}.xlsx`;a.click();
  return true;
}
