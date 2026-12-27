const CACHE='meter-v1';
const FILES=['./','index.html','app.js','manifest.json','icon-192.png','icon-512.png'];
self.oninstall=e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(FILES)).then(()=>skipWaiting()));
self.onactivate=e=>e.waitUntil(clients.claim());
self.onfetch=e=>{
  if(e.request.method!=='GET'||!e.request.url.startsWith('http'))return;
  e.respondWith(caches.match(e.request).then(hit=>hit||fetch(e.request).then(async r=>{
    if(r.ok){const c=await caches.open(CACHE);await c.put(e.request,r.clone()).catch(()=>{})}
    return r;
  })));
};
