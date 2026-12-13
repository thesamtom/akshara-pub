const CACHE_VERSION = 'v41';
const CACHE_NAME = `akshara-cache-${CACHE_VERSION}`;

// Assets to pre-cache on install
const PRECACHE_ASSETS = [
  '/',
  '/index.html',
  '/config.js',
  '/manifest.json',
  '/static/backend.js',
  '/static/reading-capture.js',
  '/static/reading-evaluation.js',
  '/static/fonts/fonts.css',
  '/static/fonts/inter.woff2',
  '/static/fonts/outfit.woff2',
  '/static/fonts/notosansmalayalam.woff2',
  '/icons/icon-192.png',
  '/icons/icon-512.png',
  '/icons/maskable-512.png',
  '/icons/apple-touch-icon.png',
  '/icons/favicon.ico',
  '/static/tesseract/tesseract.min.js',
  '/static/tesseract/worker.min.js',
  '/static/tesseract/tesseract-core.wasm.js',
  '/static/tesseract/tesseract-core-simd.wasm.js',
  '/static/tesseract/tesseract-core.wasm',
  '/static/tesseract/tesseract-core-simd.wasm',
  '/static/tesseract/tesseract-core-lstm.wasm.js',
  '/static/tesseract/tesseract-core-simd-lstm.wasm.js',
  '/static/tesseract/tesseract-core-lstm.wasm',
  '/static/tesseract/tesseract-core-simd-lstm.wasm',
  '/static/tesseract/tessdata/mal.traineddata.gz'
];

// Install Event
self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(cache => {
        console.log('[Service Worker] Pre-caching offline assets...');
        return cache.addAll(PRECACHE_ASSETS);
      })
      .then(() => self.skipWaiting())
  );
});

// Activate Event
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(cacheNames => {
      return Promise.all(
        cacheNames.map(cacheName => {
          if (cacheName.startsWith('akshara-cache-') && cacheName !== CACHE_NAME) {
            console.log('[Service Worker] Cleaning up old cache:', cacheName);
            return caches.delete(cacheName);
          }
        })
      );
    }).then(() => self.clients.claim())
  );
});

// Serve only the app shell and its OCR assets from the service worker cache.
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.origin !== self.location.origin ||
      !PRECACHE_ASSETS.includes(url.pathname)) return;

  event.respondWith(caches.open(CACHE_NAME).then(async cache => {
    // Settings may change independently of the app version. Never redirect
    // configuration requests or let a missing online config select a backend.
    if (url.pathname === '/config.js') {
      try {
        const response = await fetch(event.request, { cache: 'no-store', redirect: 'error' });
        if (response.ok) await cache.put(url.pathname, response.clone());
        return response;
      } catch {
        return await cache.match(url.pathname) || Response.error();
      }
    }
    return await cache.match(url.pathname) || fetch(event.request);
  }));
});
