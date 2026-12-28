const $=id=>document.getElementById(id);
const ORT=new URL('ort/',location.href).href;
const shot=document.createElement('canvas');shot.hidden=true;shot.style.cssText='width:100%;border-radius:8px';$('crop').before(shot);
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
function rotate(src,deg){
  if(!deg)return src;
  const a=deg*Math.PI/180,s=Math.abs(Math.sin(a)),k=Math.abs(Math.cos(a)),
    c=canvas(Math.round(src.width*k+src.height*s),Math.round(src.width*s+src.height*k)),g=c.getContext('2d');
  g.translate(c.width/2,c.height/2);g.rotate(a);g.drawImage(src,-src.width/2,-src.height/2);return c;
}
const score=r=>r?(r.good?10:0)+r.box.conf*r.min*(r.text.length>=4?1:.1):-1;
async function readAt(src,live,tiles){
  const W=src.width,H=src.height,tried=[];let best=null;
  const det1=async(x,y,w,h)=>{
    x=Math.max(0,Math.min(x,W-w));y=Math.max(0,Math.min(y,H-h));
    const b=await detect(src,x,y,w,h),mx=w*.01,my=h*.01;
    if((x>0&&b.x<x+mx)||(y>0&&b.y<y+my)||(x+w<W&&b.x+b.w>x+w-mx)||(y+h<H&&b.y+b.h>y+h-my))b.conf*=.5;
    return b;
  };
  const evaluate=async box=>{
    if(box.conf<.2||box.w<8||box.h<4)return;
    if(tried.some(t=>Math.abs(t.x-box.x)<box.w*.15&&Math.abs(t.y-box.y)<box.h*.3))return;
    tried.push(box);
    const a=await recognize(src,box,.02);let b=a;
    if(!live&&a.min<.98)b=await recognize(src,box,.06);
    const min=Math.min(a.min,b.min),good=box.conf>=.5&&a.text===b.text&&min>=.9&&/^\d{4,}(\.\d+)?$/.test(a.text);
    const r={src,box,good,min,text:a.min>=b.min?a.text:b.text};
    if(score(r)>score(best))best=r;
  };
  const zoom=async(f)=>evaluate(await det1(W*(1-f)/2,H*(1-f)/2,W*f,H*f));
  for(const f of live?[1,.65]:[1,.7,.45]){await zoom(f);if(best?.good)return best}
  if(tiles)for(const y of [0,.25,.5])for(const x of [0,.25,.5]){await evaluate(await det1(W*x,H*y,W*.5,H*.5));if(best?.good)return best}
  if(!live&&best){
    const b=best.box,w=Math.min(W,b.w*2),h=Math.min(H,Math.max(b.h*4,w*.6));
    await evaluate(await det1(b.x+b.w/2-w/2,b.y+b.h/2-h/2,w,h));
  }
  return best;
}
async function read(src,live,angle=0){
  if(live)return readAt(rotate(src,angle),true,false);
  let best=null;
  for(const d of [0,-10,10,-20,20,90,-90]){
    const r=await readAt(rotate(src,d),false,d===0);
    if(score(r)>score(best))best=r;
    if(best?.good)break;
  }
  return best&&best.box.conf>=.25?best:null;
}
function showCrop(src,b){
  shot.width=Math.min(960,src.width);shot.height=Math.round(src.height*shot.width/src.width);
  const k=shot.width/src.width,g=shot.getContext('2d');g.drawImage(src,0,0,shot.width,shot.height);
  g.strokeStyle='#19c463';g.lineWidth=4;g.strokeRect(b.x*k,b.y*k,b.w*k,b.h*k);shot.hidden=false;
  const c=$('crop');c.width=b.w;c.height=b.h;c.getContext('2d').drawImage(src,b.x,b.y,b.w,b.h,0,0,b.w,b.h);c.hidden=false;
}
const lastOf=m=>[...data].reverse().find(r=>r.m===m);
function accept(src,r){
  src=r.src;photo=src;showCrop(src,r.box);$('val').value=auto=r.text;
  const p=lastOf($('meter').value.trim()),low=p&&+r.text<+p.v;
  if(r.good&&!low){say('تمت القراءة. طابقها مع الصورة ثم احفظ','ok');sound(true)}
  else{say(low?'القراءة أقل من السابقة. تأكد من رقم العداد وأعد المحاولة':'القراءة غير مؤكدة. أعد المحاولة أو صححها يدوياً','bad');sound(false)}
}
function fail(src){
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
  const angles=[0,-10,10,-20,20];let ai=0;const votes=new Map();let start=Date.now(),last=null;
  while(stream===mine){
    const vw=v.videoWidth,vh=v.videoHeight,c=canvas(vw*.9|0,vh*.6|0);c.getContext('2d').drawImage(v,vw*.05,vh*.2,c.width,c.height,0,0,c.width,c.height);
    const t=performance.now();busy=true;let r=null;
    try{r=await read(c,true,angles[ai])}catch(e){busy=false;stop();return say('خطأ في القراءة: '+e.message,'bad')}
    busy=false;
    if(stream!==mine)return;
    const sec=((performance.now()-t)/1000).toFixed(1);
    if(!r?.good)ai=(ai+1)%angles.length;
    if(r){last={c,r};
      if(r.good){const o=votes.get(r.text)||{n:0,min:0};o.n++;if(r.min>o.min)Object.assign(o,{min:r.min,c,r});votes.set(r.text,o)}}
    const [top,second]=[...votes.values()].sort((a,b)=>b.n-a.n);
    const need=top&&top.min>=.98?2:3;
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
  const m=$('meter').value.trim().replace(/"/g,''),v=$('val').value.trim();
  if(!m)return say('اكتب رقم العداد أولاً','bad');
  if(!/^\d+(\.\d+)?$/.test(v))return say('القراءة يجب أن تكون أرقاماً إنجليزية، مثل 002284.0','bad');
  const p=lastOf(m);
  if(p&&+v<+p.v&&!confirm(`القراءة ${v} أقل من السابقة ${p.v}. هل تحفظها؟`))return;
  const fixed=v!==auto;
  data.push({m,v,t:Date.now(),manual:fixed});
  try{store()}catch(e){data.pop();return say('لم تُحفظ: ذاكرة المتصفح ممتلئة','bad')}
  if(fixed&&photo&&$('keep').checked)photo.toBlob(b=>{const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=`meter_${m}_${v}.jpg`;a.click()},'image/jpeg',.95);
  photo=null;auto='';$('meter').value=$('val').value='';$('crop').hidden=shot.hidden=true;render();say('حُفظت قراءة العداد '+m,'ok');
};
$('undo').onclick=()=>{if(data.length&&confirm('حذف آخر قراءة؟')){data.pop();store()}};
$('csv').onclick=()=>{
  const rows=data.map(r=>`"=""${r.m}""","=""${r.v}""","${new Date(r.t).toLocaleString('en-GB')}",${r.manual?'يدوي':'تلقائي'}`);
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeffرقم العداد,القراءة,التاريخ,الإدخال\n'+rows.join('\n')],{type:'text/csv'}));a.download='readings.csv';a.click();
};
let gpu=false;
const opt=document.createElement('label');opt.innerHTML='<input type="checkbox" style="width:auto"> استخدام المعالج الرسومي (أسرع)';
$('prec').parentNode.after(opt);opt.firstChild.checked=!localStorage.nogpu;
opt.firstChild.onchange=()=>{opt.firstChild.checked?localStorage.removeItem('nogpu'):localStorage.nogpu=1;location.reload()};
async function load(){
  ready=false;$('live').disabled=true;say('جارٍ تحميل النماذج (أول مرة تحتاج إنترنت)…');
  try{
    if(!window.ort){await new Promise((ok,no)=>{const s=document.createElement('script');s.src=ORT+'ort.webgpu.min.js';s.onload=ok;s.onerror=()=>no(new Error('مكتبة التشغيل'));document.head.append(s)});ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=crossOriginIsolated&&!localStorage.nothreads?Math.min(4,navigator.hardwareConcurrency):1}
    gpu=!localStorage.nogpu&&!!(await navigator.gpu?.requestAdapter().catch(()=>null));
    const open=u=>ort.InferenceSession.create(HF+u,{executionProviders:gpu?['webgpu','wasm']:['wasm']});
    det=det||await open('stage2.onnx');
    rec=null;rec=await open(`stage3_${$('prec').value}.onnx`);
    say('تهيئة أولى…');
    await run(det,new ort.Tensor('float32',new Float32Array(3*640*640),[1,3,640,640]));
    await run(rec,new ort.Tensor('float32',new Float32Array(3*96*384),[1,3,96,384]));
    ready=true;$('live').disabled=false;say(`جاهز - الإصدار 6 (${gpu?'المعالج الرسومي':'أنوية المعالجة: '+ort.env.wasm.numThreads})`,'ok');
  }catch(e){if(gpu){localStorage.nogpu=1;return location.reload()}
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
document.head.insertAdjacentHTML('beforeend','<style>#bt{display:none}body.batch #bt{display:block}body.batch>*:not(h1,#msg,#tab,#bt,script){display:none!important}progress{width:100%;height:18px}.card{background:#fff;border-radius:8px;padding:8px;margin:10px 0;border:3px solid var(--bad)}.card.ok{border-color:var(--ok)}.card img{width:100%;border-radius:4px}.card input{margin:4px 0}</style>');
$('msg').insertAdjacentHTML('beforebegin','<div class="row" id="tab"><button id="t1">قراءة واحدة</button><button id="t2">دفعة صور</button></div>');
document.body.insertAdjacentHTML('beforeend','<div id="bt"><label class="btn main">اختيار الصور<input id="many" type="file" accept="image/*" multiple></label><progress id="bar" value="0" max="1"></progress><div id="count"></div><div class="row"><button id="cancel">إيقاف</button><button id="clear">مسح الدفعة</button></div><div id="cards"></div><button id="export" class="main">تصدير إلى Excel</button></div>');
let items=[],cancel=false,running=false;try{items=JSON.parse(localStorage.batch||'[]')}catch(e){}
const keepBatch=()=>{try{localStorage.batch=JSON.stringify(items)}catch(e){say('الذاكرة ممتلئة. صدّر الدفعة الآن','bad')}};
const shrink=(src,x,y,w,h,max)=>{const k=Math.min(1,max/w),c=canvas(Math.max(1,w*k|0),Math.max(1,h*k|0));c.getContext('2d').drawImage(src,x,y,w,h,0,0,c.width,c.height);return c.toDataURL('image/jpeg',.7)};
function card(it,i){
  const d=document.createElement('div');d.className='card'+(it.ok?' ok':'');
  d.innerHTML='<div></div><img><input placeholder="رقم العداد" inputmode="numeric" list="meters"><input placeholder="القراءة" inputmode="decimal" dir="ltr"><small></small>';
  const [title,img,m,v,note]=d.children;
  title.textContent=`${i+1}. ${it.name} - ${it.ok?'مؤكدة، طابقها':'تحتاج مراجعة'}`;
  img.src=it.crop||it.thumb;img.onclick=()=>img.src=img.src===it.thumb?it.crop||it.thumb:it.thumb;
  m.value=it.m;v.value=it.v;
  const check=()=>{const p=lastOf(it.m);note.textContent=p&&it.v&&+it.v<+p.v?'تنبيه: أقل من القراءة السابقة '+p.v:''};
  m.onchange=()=>{it.m=m.value.trim().replace(/"/g,'');keepBatch();check()};
  v.onchange=()=>{it.v=v.value.trim();keepBatch();check()};
  check();$('cards').append(d);
}
items.forEach(card);
const tab=b=>{if(running&&!b)return;stop();document.body.classList.toggle('batch',b)};
$('t1').onclick=()=>tab(false);$('t2').onclick=()=>tab(true);
$('cancel').onclick=()=>cancel=true;
$('clear').onclick=()=>{if(!running&&confirm('مسح كل نتائج الدفعة؟')){items=[];keepBatch();$('cards').innerHTML='';$('count').textContent='';$('bar').value=0}};
$('many').onchange=async()=>{
  const files=[...$('many').files];$('many').value='';
  if(!ready||busy)return say('انتظر حتى يجهز التطبيق ثم أعد اختيار الصور','bad');
  busy=running=true;cancel=false;$('bar').max=files.length;$('bar').value=0;
  let lock;try{lock=await navigator.wakeLock?.request('screen')}catch(e){}
  const start=Date.now();let n=0;
  for(const f of files){
    if(cancel)break;
    $('count').textContent=`جارٍ قراءة ${n+1} من ${files.length}`+(n?`، المتبقي نحو ${Math.ceil((Date.now()-start)/n*(files.length-n)/60000)} دقيقة`:'');
    const it={name:f.name,m:'',v:'',ok:false,thumb:'',crop:''};
    try{
      const bm=await createImageBitmap(f),k=Math.min(1,3000/Math.max(bm.width,bm.height)),c=canvas(bm.width*k|0,bm.height*k|0);
      c.getContext('2d').drawImage(bm,0,0,c.width,c.height);bm.close();
      it.thumb=shrink(c,0,0,c.width,c.height,360);
      const r=await read(c,false);
      if(r){const b=r.box;it.v=r.text;it.ok=r.good;it.crop=shrink(r.src,b.x,b.y,b.w,b.h,480)}
    }catch(e){it.name+=' (تعذر فتحها)'}
    items.push(it);card(it,items.length-1);keepBatch();$('bar').value=++n;
  }
  lock?.release();busy=running=false;
  $('count').textContent=`انتهت قراءة ${n} من ${files.length}. راجع النتائج واكتب أرقام العدادات`;sound(true);
};
$('export').onclick=()=>{
  if(running||!items.length)return;
  const missing=items.filter(i=>!i.m||!i.v).length;
  if(missing&&!confirm(`${missing} صورة بلا رقم عداد أو قراءة. هل تصدّر على أي حال؟`))return;
  const q=t=>`"${String(t).replace(/"/g,'""')}"`,x=t=>q(`="${String(t).replace(/"/g,'')}"`);
  const rows=items.map(i=>[x(i.m),x(i.v),q(i.name)].join(','));
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeffرقم العداد,القراءة,الصورة\n'+rows.join('\n')],{type:'text/csv'}));a.download=`readings-batch-${Date.now()}.csv`;a.click();
  items.forEach(i=>{if(i.m&&/^\d+(\.\d+)?$/.test(i.v)&&!i.saved){data.push({m:i.m,v:i.v,t:Date.now(),manual:false});i.saved=true}});
  keepBatch();try{store()}catch(e){}
};
