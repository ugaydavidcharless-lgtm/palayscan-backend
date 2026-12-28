// =========================================================================
// PALAYSCAN - PWA / OFFLINE STATUS (pwa.js)
// =========================================================================
// 1. Registers the service worker on every page (so the app is cached after the first online visit).
// 2. Shows a small status bar: offline notice, queued scans, and sync results.
(function () {
    // --- 1. Service worker registration ---
    if ('serviceWorker' in navigator) {
        window.addEventListener('load', () => {
            navigator.serviceWorker.register('sw.js?v=9')
                .then(registration => {
                    registration.update();
                    console.log('SW registered successfully');
                })
                .catch(error => console.log('SW registration failed:', error));
        });
    }

    // --- 2. Status bar ---
    const style = document.createElement('style');
    style.textContent = `
        #palayStatusBar { position: fixed; left: 50%; bottom: 16px; transform: translate(-50%, 140%);
            z-index: 99999; max-width: min(92vw, 560px); width: max-content; padding: 12px 18px;
            border-radius: 14px; font: 500 0.88rem/1.4 'Poppins', system-ui, sans-serif; color: #fff;
            box-shadow: 0 10px 30px rgba(0,0,0,0.25); display: flex; align-items: center; gap: 12px;
            transition: transform .35s ease, background .3s ease; background: #334155; }
        #palayStatusBar.show { transform: translate(-50%, 0); }
        #palayStatusBar.offline { background: #b45309; }
        #palayStatusBar.syncing { background: #1d4ed8; }
        #palayStatusBar.ok { background: #15803d; }
        #palayStatusBar.warn { background: #b91c1c; }
        #palayStatusBar a { color: #fff; font-weight: 700; text-decoration: underline; }
        #palayStatusBar button { background: rgba(255,255,255,.2); border: 0; color: #fff; border-radius: 8px;
            padding: 2px 9px; cursor: pointer; font-size: 1rem; }
    `;
    document.head.appendChild(style);

    const bar = document.createElement('div');
    bar.id = 'palayStatusBar';
    bar.setAttribute('role', 'status');
    bar.innerHTML = '<span id="palayStatusMsg"></span><button type="button" id="palayStatusClose" aria-label="Dismiss">&times;</button>';
    document.addEventListener('DOMContentLoaded', () => document.body.appendChild(bar));

    let pending = 0;
    let hideTimer = null;

    function show(kind, html, autoHideMs) {
        bar.className = 'show ' + kind;
        bar.querySelector('#palayStatusMsg').innerHTML = html;
        clearTimeout(hideTimer);
        if (autoHideMs) hideTimer = setTimeout(() => bar.classList.remove('show'), autoHideMs);
    }

    function hide() { bar.classList.remove('show'); }

    function refresh() {
        if (!navigator.onLine) {
            const queued = pending ? ` ${pending} scan(s) waiting to sync.` : '';
            show('offline', `📴 <strong>Offline mode</strong> — scans are saved on this device and analyzed automatically when internet returns.${queued}`);
        } else if (pending) {
            show('syncing', `⏳ Syncing ${pending} saved scan(s)…`);
        } else {
            hide();
        }
    }

    window.addEventListener('online', () => {
        refresh();
        // The "online" event only means a network exists; ask the queue to try uploading.
        if (window.PalayQueue) window.PalayQueue.sync();
    });
    window.addEventListener('offline', refresh);
    document.addEventListener('click', e => { if (e.target && e.target.id === 'palayStatusClose') hide(); });

    window.addEventListener('palayqueue:update', e => {
        const d = e.detail || {};
        pending = d.pending || 0;

        if (d.sessionExpired) {
            show('warn', `🔒 ${pending} saved scan(s) are waiting. Please <a href="login.html">log in again</a> to upload them.`);
            return;
        }
        if (d.synced && d.synced.length) {
            const first = d.synced[0];
            const link = first.scan_id ? ` <a href="index.html?scan_id=${encodeURIComponent(first.scan_id)}">View result</a>` : '';
            const more = d.synced.length > 1 ? ` (${d.synced.length} scans)` : ` (${first.disease})`;
            show('ok', `✅ Saved scan${d.synced.length > 1 ? 's' : ''} analyzed${more}.${link}`, 15000);
            return;
        }
        if (d.failed && d.failed.length) {
            show('warn', `⚠️ ${d.failed[0].message}`, 12000);
            return;
        }
        refresh();
    });

    window.addEventListener('load', refresh);
})();
