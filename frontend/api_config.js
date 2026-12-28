// =========================================================================
// PALAYSCAN API CONFIGURATION
// =========================================================================
// Auto-configured by PalayScan Launcher
const _PALAYSCAN_TUNNEL_URL = 'https://memorial-arkansas-ser-hand.trycloudflare.com';
const _isDirectBackend = (
    window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1' ||
    window.location.hostname.endsWith('.trycloudflare.com') ||
    window.location.port === '5000'
);
const API_BASE_URL = _isDirectBackend ? window.location.origin : _PALAYSCAN_TUNNEL_URL;
