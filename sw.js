const APP='app-v7',MODELS='meter-v1',CDN='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const FILES=['./','index.html','app.js','manifest.json','icon-192.png','icon-512.png'];
self.oninstall=e=>e.waitUntil(caches.open(APP).then(c=>c.addAll(FILES.map(f=>new Request(f,{cache:'reload'})))).then(()=>skipWaiting()));
self.onactivate=e=>e.waitUntil(clients.claim());
const isolate=r=>{
  const h=new Headers(r.headers);
  h.set('Cross-Origin-Opener-Policy','same-origin');h.set('Cross-Origin-Embedder-Policy','require-corp');
  return new Response(r.body,{status:r.status,statusText:r.statusText,headers:h});
};
async function cached(name,req,url){
  const c=await caches.open(name),hit=await c.match(req);
  if(hit)return hit;
  const r=await fetch(url||req);
  if(r.ok)await c.put(req,r.clone()).catch(()=>{});
  return r;
}
self.onfetch=e=>{
  const q=e.request;
  if(q.method!=='GET'||!q.url.startsWith('http'))return;
  const u=new URL(q.url),ort=u.pathname.match(/\/ort\/([^/]+)$/);
  if(u.origin!==location.origin)return e.respondWith(cached(MODELS,q));
  e.respondWith((ort?cached(APP,q,CDN+ort[1]):cached(APP,q)).then(isolate));
};
