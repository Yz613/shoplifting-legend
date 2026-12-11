const { describe, it } = require('node:test');
const assert = require('node:assert/strict');
const {
  PUBLIC_URL,
  isAllowedWebViewUrl,
  rewriteLocalhostOAuthRedirect,
} = require('../webviewSecurity');

describe('isAllowedWebViewUrl', () => {
  it('allows the hosted Render backend over HTTPS', () => {
    assert.equal(isAllowedWebViewUrl('https://shopliftguard-backend.onrender.com'), true);
    assert.equal(isAllowedWebViewUrl('https://shopliftguard-backend.onrender.com/'), true);
    assert.equal(isAllowedWebViewUrl('https://shopliftguard-backend.onrender.com/login'), true);
    assert.equal(isAllowedWebViewUrl('https://shopliftguard-backend.onrender.com/auth?code=123&state=abc'), true);
    assert.equal(isAllowedWebViewUrl('https://shopliftguard-backend.onrender.com:443/dashboard'), true);
  });

  it('allows required Google OAuth hosts over HTTPS', () => {
    assert.equal(isAllowedWebViewUrl('https://accounts.google.com/o/oauth2/v2/auth?client_id=123'), true);
    assert.equal(isAllowedWebViewUrl('https://ACCOUNTS.GOOGLE.COM/signin/v2/identifier'), true);
    assert.equal(isAllowedWebViewUrl('https://accounts.youtube.com/accounts/SetSID'), true);
    assert.equal(isAllowedWebViewUrl('https://lh3.googleusercontent.com/a/avatar'), true);
    assert.equal(isAllowedWebViewUrl('https://sub.lh3.googleusercontent.com/path'), true);
  });

  it('rejects arbitrary external HTTPS domains and lookalike hostnames', () => {
    assert.equal(isAllowedWebViewUrl('https://example.com'), false);
    assert.equal(isAllowedWebViewUrl('https://evil.com/https://shopliftguard-backend.onrender.com'), false);
    assert.equal(isAllowedWebViewUrl('https://shopliftguard-backend.onrender.com.evil.com'), false);
    assert.equal(isAllowedWebViewUrl('https://accounts.google.com.evil.com'), false);
    assert.equal(isAllowedWebViewUrl('https://evilgoogleusercontent.com/avatar'), false);
    assert.equal(isAllowedWebViewUrl('https://googleusercontent.com/avatar'), false);
  });

  it('rejects non-HTTPS schemes', () => {
    assert.equal(isAllowedWebViewUrl('http://shopliftguard-backend.onrender.com'), false);
    assert.equal(isAllowedWebViewUrl('http://accounts.google.com'), false);
    assert.equal(isAllowedWebViewUrl('http://localhost:8000/auth'), false);
    assert.equal(isAllowedWebViewUrl('file:///etc/passwd'), false);
    assert.equal(isAllowedWebViewUrl('javascript:alert(1)'), false);
    assert.equal(isAllowedWebViewUrl('intent://scan/#Intent;scheme=zxing;end'), false);
    assert.equal(isAllowedWebViewUrl('data:text/html,<script>alert(1)</script>'), false);
    assert.equal(isAllowedWebViewUrl('about:blank'), false);
  });

  it('rejects non-default ports and embedded credentials', () => {
    assert.equal(isAllowedWebViewUrl('https://shopliftguard-backend.onrender.com:8443/'), false);
    assert.equal(isAllowedWebViewUrl('https://user:pass@shopliftguard-backend.onrender.com/'), false);
    assert.equal(isAllowedWebViewUrl('https://attacker@accounts.google.com/'), false);
  });

  it('fails closed on malformed, empty, or non-string URLs', () => {
    assert.equal(isAllowedWebViewUrl(''), false);
    assert.equal(isAllowedWebViewUrl('   '), false);
    assert.equal(isAllowedWebViewUrl('not-a-valid-url'), false);
    assert.equal(isAllowedWebViewUrl('https://'), false);
    assert.equal(isAllowedWebViewUrl(null), false);
    assert.equal(isAllowedWebViewUrl(undefined), false);
    assert.equal(isAllowedWebViewUrl(12345), false);
  });
});

describe('rewriteLocalhostOAuthRedirect', () => {
  it('rewrites exact http://localhost:8000/auth URLs to the public HTTPS backend', () => {
    assert.equal(
      rewriteLocalhostOAuthRedirect('http://localhost:8000/auth'),
      `${PUBLIC_URL}/auth`
    );
    assert.equal(
      rewriteLocalhostOAuthRedirect('http://localhost:8000/auth?code=abc&state=xyz#frag'),
      `${PUBLIC_URL}/auth?code=abc&state=xyz#frag`
    );
  });

  it('rejects prefix-spoofed paths, other schemes, ports, hosts, credentials, and malformed URLs', () => {
    assert.equal(rewriteLocalhostOAuthRedirect('http://localhost:8000/authenticate'), null);
    assert.equal(rewriteLocalhostOAuthRedirect('http://localhost:8000/auth.evil.com'), null);
    assert.equal(rewriteLocalhostOAuthRedirect('http://localhost:8000/auth/extra'), null);
    assert.equal(rewriteLocalhostOAuthRedirect('https://localhost:8000/auth'), null);
    assert.equal(rewriteLocalhostOAuthRedirect('http://localhost:8001/auth'), null);
    assert.equal(rewriteLocalhostOAuthRedirect('http://127.0.0.1:8000/auth'), null);
    assert.equal(rewriteLocalhostOAuthRedirect('http://user:pass@localhost:8000/auth'), null);
    assert.equal(rewriteLocalhostOAuthRedirect('not-a-url'), null);
    assert.equal(rewriteLocalhostOAuthRedirect(null), null);
  });
});
