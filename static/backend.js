// Read the site's own configuration once. URLs, form input, storage and
// messages from other windows are never configuration sources.
const backend = (() => {
  const config = window.AKSHARA_CONFIG || {};
  const mode = config.DEPLOYMENT_MODE;
  const routes = Object.freeze({
    cleanup: '/api/clean', dictionary: '/api/define', speech: '/api/tts',
    tutor: '/api/tutor_feedback', reading: '/ws/reading'
  });
  let http = null, socket = null;
  let notice = 'No backend connected. OCR and editing are available on this device. AI correction, new definitions, speech and live reading require a backend.';

  function secureOrigin(value, protocol) {
    const url = new URL(value);
    if (url.protocol !== protocol || url.username || url.password ||
        url.pathname !== '/' || url.search || url.hash || url.origin === 'null') {
      throw new Error('Expected a secure server origin');
    }
    return url.origin;
  }

  try {
    if (mode === 'local' && !config.API_BASE_URL && !config.WS_BASE_URL &&
        ['http:', 'https:'].includes(location.protocol)) {
      http = '';
      socket = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host;
    } else if (['frontend-only', 'production'].includes(mode) && config.API_BASE_URL) {
      http = secureOrigin(config.API_BASE_URL, 'https:');
      socket = config.WS_BASE_URL ? secureOrigin(config.WS_BASE_URL, 'wss:') : 'wss://' + new URL(http).host;
    } else if (mode !== 'frontend-only' || config.WS_BASE_URL) {
      throw new Error('Invalid deployment settings');
    }
  } catch {
    http = socket = null;
    notice = 'Backend configuration unavailable. OCR and editing still work on this device.';
  }

  function available(feature) {
    return Object.hasOwn(routes, feature) && http !== null && navigator.onLine;
  }

  return Object.freeze({
    mode, available, notice: http === null ? notice : '',
    async post(feature, body, timeout = 60000) {
      if (!available(feature) || feature === 'reading') throw new Error('Backend unavailable');
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeout);
      try {
        const response = await fetch(http + routes[feature], {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer',
          body: JSON.stringify(body), signal: controller.signal
        });
        const data = await response.json().catch(error => {
          if (controller.signal.aborted) throw error;
          return null;
        });
        return { ok: response.ok, status: response.status, data };
      } finally {
        clearTimeout(timer);
      }
    },
    readingSocket() {
      if (!available('reading')) throw new Error('Live reading requires a backend');
      return new WebSocket(socket + routes.reading);
    }
  });
})();
