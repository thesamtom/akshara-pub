// Public deployment settings only. Never put API keys in this file.
// "local" uses the page origin. "frontend-only" works without a server.
// For a separate server, set API_BASE_URL to its HTTPS origin. WSS is derived.
window.AKSHARA_CONFIG = Object.freeze({
  DEPLOYMENT_MODE: "local",
  API_BASE_URL: "",
  WS_BASE_URL: ""
});
