// =========================================================================
// PALAYSCAN - OFFLINE SCAN QUEUE (offline_queue.js)
// =========================================================================
// Stores leaf photos taken while the phone has no internet (or the server is
// unreachable) in IndexedDB, then uploads them to the Flask /upload endpoint
// automatically as soon as the connection returns.
//
// Public API (window.PalayQueue):
//   add(blob, weather)  -> queue a scan, resolves with the queued record id
//   count()             -> number of scans waiting for the current user
//   sync()              -> try to upload every waiting scan (safe to call anytime)
//
// Progress is broadcast with the "palayqueue:update" window event:
//   detail = { pending, syncing, synced: [{scan_id, disease}], failed: [{message}], sessionExpired }
(function () {
    const DB_NAME = 'palayscan_offline';
    const STORE = 'pending_scans';
    let syncing = false;

    function currentUserId() {
        try {
            const u = JSON.parse(localStorage.getItem('palayscan_user') || 'null');
            return u ? u.id : null;
        } catch (e) { return null; }
    }

    function openDB() {
        return new Promise((resolve, reject) => {
            const req = indexedDB.open(DB_NAME, 1);
            req.onupgradeneeded = () => {
                req.result.createObjectStore(STORE, { keyPath: 'id', autoIncrement: true });
            };
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => reject(req.error);
        });
    }

    function run(mode, work) {
        return openDB().then(db => new Promise((resolve, reject) => {
            const tx = db.transaction(STORE, mode);
            const out = work(tx.objectStore(STORE));
            tx.oncomplete = () => { db.close(); resolve(out && out.result !== undefined ? out.result : undefined); };
            tx.onerror = () => { db.close(); reject(tx.error); };
            tx.onabort = () => { db.close(); reject(tx.error); };
        }));
    }

    function getAll() {
        const uid = currentUserId();
        return run('readonly', store => store.getAll()).then(items => (items || []).filter(i => i.userId === uid));
    }

    function emit(detail) {
        window.dispatchEvent(new CustomEvent('palayqueue:update', { detail }));
    }

    async function count() {
        try { return (await getAll()).length; } catch (e) { return 0; }
    }

    async function add(blob, weather) {
        const rec = { userId: currentUserId(), blob, weather: weather || 'hot', createdAt: Date.now() };
        const id = await run('readwrite', store => store.add(rec));
        emit({ pending: await count(), syncing: false, synced: [], failed: [] });
        return id;
    }

    function remove(id) {
        return run('readwrite', store => store.delete(id));
    }

    async function sync() {
        if (syncing || !navigator.onLine) return;
        const token = localStorage.getItem('palayscan_token');
        const base = (typeof API_BASE_URL !== 'undefined' && API_BASE_URL) ? API_BASE_URL : '';
        if (!token) return;

        let items;
        try { items = await getAll(); } catch (e) { return; }
        if (!items.length) return;

        syncing = true;
        const synced = [];
        const failed = [];
        let sessionExpired = false;
        emit({ pending: items.length, syncing: true, synced, failed });

        for (const item of items) {
            try {
                const fd = new FormData();
                fd.append('image', item.blob, 'leaf.jpg');
                fd.append('weather', item.weather);
                const res = await fetch(`${base}/upload`, {
                    method: 'POST',
                    headers: { 'Authorization': `Bearer ${token}` },
                    body: fd
                });

                if (res.status === 401) { sessionExpired = true; break; } // keep items; user must log in again
                if (res.status >= 500) break;                              // server trouble: retry later

                if (!res.ok) {                                             // 4xx: the photo itself is bad, drop it
                    const err = await res.json().catch(() => ({}));
                    failed.push({ message: err.error || `Server rejected a queued scan (${res.status}).` });
                    await remove(item.id);
                    continue;
                }

                const data = await res.json();
                await remove(item.id);
                if (data.is_valid === false) {
                    failed.push({ message: data.message || 'A queued photo did not look like a rice leaf.' });
                } else {
                    synced.push({
                        scan_id: data.scan_id,
                        disease: data.primary_disease || (data.is_healthy ? 'Healthy' : 'Unknown')
                    });
                }
            } catch (e) {
                break; // network dropped again: keep the rest queued
            }
        }

        syncing = false;
        emit({ pending: await count(), syncing: false, synced, failed, sessionExpired });
    }

    window.PalayQueue = { add, count, sync };

    // Retry whenever the connection returns, on page load, and periodically while scans are waiting
    window.addEventListener('online', () => sync());
    window.addEventListener('load', async () => {
        const pending = await count();
        if (pending) {
            emit({ pending, syncing: false, synced: [], failed: [] });
            sync();
        }
    });
    setInterval(async () => { if (navigator.onLine && await count()) sync(); }, 30000);
})();
