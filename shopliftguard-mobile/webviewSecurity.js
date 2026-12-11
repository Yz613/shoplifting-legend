const PUBLIC_URL = 'https://shopliftguard-backend.onrender.com';

const ALLOWED_WEBVIEW_HOSTS = new Set([
  'shopliftguard-backend.onrender.com',
  'accounts.google.com',
  'accounts.youtube.com',
]);

const ALLOWED_WEBVIEW_HOST_SUFFIXES = [
  '.googleusercontent.com',
];

function isAllowedWebViewUrl(url) {
  if (typeof url !== 'string' || url.trim() === '') {
    return false;
  }

  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return false;
  }

  if (parsed.protocol !== 'https:') {
    return false;
  }

  if (parsed.port !== '') {
    return false;
  }

  if (parsed.username || parsed.password) {
    return false;
  }

  const hostname = parsed.hostname.toLowerCase();
  if (ALLOWED_WEBVIEW_HOSTS.has(hostname)) {
    return true;
  }

  return ALLOWED_WEBVIEW_HOST_SUFFIXES.some(
    (suffix) =>
      hostname.endsWith(suffix) &&
      hostname.length > suffix.length &&
      !hostname.startsWith('.')
  );
}

function rewriteLocalhostOAuthRedirect(url, publicUrl = PUBLIC_URL) {
  if (typeof url !== 'string' || url.trim() === '') {
    return null;
  }

  let parsed;
  let target;
  try {
    parsed = new URL(url);
    target = new URL(publicUrl);
  } catch {
    return null;
  }

  if (
    parsed.protocol !== 'http:' ||
    parsed.hostname !== 'localhost' ||
    parsed.port !== '8000' ||
    parsed.pathname !== '/auth' ||
    parsed.username ||
    parsed.password
  ) {
    return null;
  }

  target.pathname = parsed.pathname;
  target.search = parsed.search;
  target.hash = parsed.hash;
  return target.toString();
}

module.exports = {
  PUBLIC_URL,
  ALLOWED_WEBVIEW_HOSTS,
  ALLOWED_WEBVIEW_HOST_SUFFIXES,
  isAllowedWebViewUrl,
  rewriteLocalhostOAuthRedirect,
};
