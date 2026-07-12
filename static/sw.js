const CACHE_NAME = 'therapynotes-v1';
const ASSETS = [
  '/',
  '/index.html',
  '/mobile-upload'
];

self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => {
      return cache.addAll(ASSETS);
    })
  );
});

self.addEventListener('fetch', event => {
  // Only intercept HTTP/HTTPS requests (ignores ws://, chrome-extension://, etc.)
  if (event.request.url.startsWith('http')) {
    event.respondWith(
      caches.match(event.request).then(response => {
        return response || fetch(event.request);
      })
    );
  }
});
