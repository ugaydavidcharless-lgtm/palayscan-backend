const CACHE_NAME = 'rice-health-cache-v9'; // Unique name for this version of the app-shell cache
const API_CACHE_NAME = 'rice-health-api-v1'; // Separate cache for read-only API data (disease advice) so it survives shell upgrades

// Everything the UI needs to render with zero internet. Paths are resolved relative to the SW location,
// so this works whether the app is served from Vercel (/frontend rewrite) or from the Flask server.
const urlsToCache = [
  './',
  'index.html',
  'login.html',
  'register.html',
  'disease-info.html',
  'admin.html',
  'style.css',
  'app.js',
  'login.js',
  'register.js',
  'disease-info.js',
  'admin.js',
  'api_config.js',
  'offline_queue.js',
  'pwa.js',
  'manifest.json',
  // Self-hosted third-party libraries & fonts (previously loaded from CDNs)
  'vendor/poppins.css',
  'vendor/chart.umd.min.js',
  'vendor/html2pdf.bundle.min.js',
  'vendor/maplibre-gl.js',
  'vendor/maplibre-gl.css',
  'vendor/fonts/poppins-300-latin.woff2',
  'vendor/fonts/poppins-300-latin-ext.woff2',
  'vendor/fonts/poppins-400-latin.woff2',
  'vendor/fonts/poppins-400-latin-ext.woff2',
  'vendor/fonts/poppins-500-latin.woff2',
  'vendor/fonts/poppins-500-latin-ext.woff2',
  'vendor/fonts/poppins-600-latin.woff2',
  'vendor/fonts/poppins-600-latin-ext.woff2',
  'vendor/fonts/poppins-700-latin.woff2',
  'vendor/fonts/poppins-700-latin-ext.woff2'
];

const STATIC_EXT = /\.(?:html|js|css|json|woff2?|png|jpe?g|svg|ico|webp)$/i;

self.addEventListener('install', event => { // Triggered when the service worker is first installed
  self.skipWaiting(); // Force active immediately
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => {
      console.log('Opened cache');
      // Add each file individually so one missing file never aborts the whole offline install
      return Promise.all(urlsToCache.map(url =>
        cache.add(new Request(url, { cache: 'reload' })).catch(err => console.warn('Precache skipped:', url, err))
      ));
    })
  );
});

self.addEventListener('fetch', event => {
  // CRITICAL: Only cache GET requests. Caching POST requests throws "Request method 'POST' is unsupported"
  if (event.request.method !== 'GET') {
    return; // Let browser handle POST/upload directly without interception
  }

  const url = new URL(event.request.url);

  // Read-only disease advice (any origin, e.g. the Cloudflare backend): network-first, cached copy when offline
  if (url.pathname.endsWith('/disease-advice')) {
    event.respondWith(
      fetch(event.request)
        .then(response => {
          if (response && response.ok) {
            const clone = response.clone();
            caches.open(API_CACHE_NAME).then(cache => cache.put(event.request, clone));
          }
          return response;
        })
        .catch(() => caches.match(event.request, { cacheName: API_CACHE_NAME }).then(hit =>
          hit || new Response(JSON.stringify({ error: 'offline' }), {
            status: 503, headers: { 'Content-Type': 'application/json' }
          })
        ))
    );
    return;
  }

  // Do not intercept other external backend API calls (e.g., Render, Weather)
  if (url.origin !== self.location.origin) {
    return; // Direct network request
  }

  const isNavigation = event.request.mode === 'navigate';
  if (!isNavigation && !STATIC_EXT.test(url.pathname)) {
    return; // Same-origin API endpoints (authenticated data) are never cached
  }

  // Network-first strategy for local static assets: Try network, fallback to cache if offline
  event.respondWith(
    fetch(event.request)
      .then(response => {
        if (!response || response.status !== 200 || response.type !== 'basic') {
          return response;
        }
        const responseClone = response.clone();
        caches.open(CACHE_NAME).then(cache => {
          cache.put(event.request, responseClone);
        });
        return response;
      })
      .catch(() =>
        // ignoreSearch lets "style.css?v=17" match the precached "style.css"
        caches.match(event.request, { ignoreSearch: true }).then(hit => {
          if (hit) return hit;
          if (isNavigation) {
            // Offline navigation to an uncached/rewritten URL: fall back to the app shell
            return caches.match('index.html').then(shell => shell || caches.match('login.html'));
          }
          return Response.error();
        })
      )
  );
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(cacheNames => {
      return Promise.all(
        cacheNames.map(cacheName => {
          if (cacheName !== CACHE_NAME && cacheName !== API_CACHE_NAME) {
            console.log('Clearing old cache:', cacheName);
            return caches.delete(cacheName);
          }
        })
      );
    }).then(() => self.clients.claim())
  );
});
