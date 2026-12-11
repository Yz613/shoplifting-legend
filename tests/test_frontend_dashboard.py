import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML_PATH = REPO_ROOT / "frontend" / "index.html"


def _extract_app_script(html: str) -> str:
    matches = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    for script in matches:
        if "function updateStats" in script:
            return script
    raise AssertionError("Application <script> block with updateStats not found in frontend/index.html")


class FrontendDashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = INDEX_HTML_PATH.read_text(encoding="utf-8")

    def test_prototype_controls_and_domains_removed(self):
        forbidden_tokens = [
            "connectColab",
            "Colab GPU",
            "ALPHA-SEC-09",
            "lh3.googleusercontent.com",
            "loca.lt",
            "localhost:8000",
            "analytics-total",
            "Cloud GPU",
        ]
        for token in forbidden_tokens:
            with self.subTest(token=token):
                self.assertNotIn(token, self.html)

    def test_same_origin_default_and_webcam_cleanup_hooks_present(self):
        self.assertIn("window.API_URL = '';", self.html)
        self.assertIn("function stopWebcam()", self.html)
        self.assertIn("window.addEventListener('beforeunload', stopWebcam);", self.html)
        self.assertIn("id=\"stat-alerts\"", self.html)
        self.assertIn("id=\"stat-frames\"", self.html)

    def test_runtime_telemetry_operator_context_and_webcam_cleanup(self):
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node is not available in this environment")

        app_script = _extract_app_script(self.html)
        harness = r"""
const assert = require('assert');
const vm = require('vm');

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach(c => set.add(c)),
    remove: (...cls) => cls.forEach(c => set.delete(c)),
    replace: (oldC, newC) => {
      if (set.has(oldC)) { set.delete(oldC); set.add(newC); return true; }
      return false;
    },
    contains: (c) => set.has(c),
    toArray: () => Array.from(set),
  };
}

function makeElement(id, tagName = 'DIV', initialClasses = []) {
  return {
    id,
    tagName,
    className: initialClasses.join(' '),
    classList: makeClassList(initialClasses),
    style: {},
    textContent: '',
    title: '',
    src: '',
    srcObject: null,
    width: 320,
    height: 240,
    paused: false,
    pause() { this.paused = true; },
    play() { return Promise.resolve(); },
    addEventListener() {},
    getContext() { return { clearRect() {}, drawImage() {} }; },
    toBlob(cb) { cb(null); },
    getBoundingClientRect() { return { width: 320, height: 240, left: 0, top: 0 }; },
    parentNode: {
      insertBefore(el) { elements.set(el.id, el); },
    },
  };
}

const elements = new Map();
for (const [id, tag, classes] of [
  ['operator-avatar', 'DIV', []],
  ['operator-avatar-content', 'SPAN', ['material-symbols-outlined']],
  ['operator-context-label', 'P', []],
  ['operator-context-value', 'P', []],
  ['system-status-dot', 'SPAN', ['bg-emerald-500']],
  ['system-status-text', 'SPAN', []],
  ['stat-persons', 'P', []],
  ['stat-alerts', 'P', []],
  ['stat-fps', 'P', []],
  ['stat-frames', 'P', []],
  ['video-stream', 'IMG', ['hidden']],
  ['video-empty', 'DIV', []],
  ['hud-elements', 'DIV', ['hidden']],
  ['hud-source', 'SPAN', []],
  ['zone-canvas', 'CANVAS', ['hidden']],
  ['view-live', 'DIV', ['active']],
  ['view-history', 'DIV', []],
  ['sidebar-alert-badge', 'SPAN', []],
  ['nav-badge', 'SPAN', ['hidden']],
  ['alerts-list', 'DIV', []],
]) {
  elements.set(id, makeElement(id, tag, classes));
}

const createdSockets = [];
class MockWebSocket {
  static OPEN = 1;
  static CLOSED = 3;
  constructor(url) {
    this.url = url;
    this.readyState = MockWebSocket.OPEN;
    this.closed = false;
    this.onopen = null;
    this.onmessage = null;
    this.onclose = null;
    createdSockets.push(this);
  }
  send() {}
  close() {
    this.closed = true;
    this.readyState = MockWebSocket.CLOSED;
  }
}

const stoppedTracks = [];
const fetchUrls = [];
const windowListeners = {};

const document = {
  getElementById: (id) => elements.get(id) || null,
  querySelectorAll: () => [],
  querySelector: () => null,
  createElement: (tag) => makeElement('', tag.toUpperCase()),
  body: {
    appendChild(el) { if (el.id) elements.set(el.id, el); },
  },
};

const windowObj = {
  location: { protocol: 'https:', host: 'store-cam-01.local' },
  AudioContext: function() { return { state: 'running', currentTime: 0, createOscillator: () => ({ connect() {}, start() {}, stop() {}, frequency: { setValueAtTime() {}, exponentialRampToValueAtTime() {} } }), createGain: () => ({ connect() {}, gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} } }) }; },
  addEventListener: (event, fn) => { windowListeners[event] = fn; },
};

const sandbox = {
  window: windowObj,
  document,
  WebSocket: MockWebSocket,
  DOMPurify: { sanitize: (x) => x },
  navigator: {
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [
          { stop: () => stoppedTracks.push('video-track-1') },
        ],
      }),
    },
  },
  fetch: (url) => {
    fetchUrls.push(url);
    return Promise.resolve({
      ok: true,
      json: () => Promise.resolve({ alerts: [], running: false }),
    });
  },
  setInterval: () => 1,
  setTimeout: () => 1,
  requestAnimationFrame: () => 1,
  console,
  URL: { createObjectURL: () => 'blob:mock', revokeObjectURL: () => {} },
  Blob: class {},
  Image: class {},
  alert: () => {},
  confirm: () => true,
};

vm.createContext(sandbox);
const scriptSource = process.env.APP_SCRIPT;
vm.runInContext(scriptSource, sandbox);

(async () => {
  // 1. Same-origin API_URL & WebSocket routing
  assert.strictEqual(windowObj.API_URL, '');
  assert.strictEqual(createdSockets[0].url, 'wss://store-cam-01.local/ws');
  assert.ok(fetchUrls.every(u => u.startsWith('/api/')), `Expected relative API URLs, got: ${JSON.stringify(fetchUrls)}`);

  // 2. Operator context fallback when USER_EMAIL is unset
  assert.strictEqual(elements.get('operator-context-label').textContent, 'Store Host');
  assert.strictEqual(elements.get('operator-context-value').textContent, 'store-cam-01.local');
  assert.strictEqual(elements.get('operator-avatar-content').textContent, 'person');

  // 3. Operator context when USER_EMAIL is set
  windowObj.USER_EMAIL = 'jane.doe@store.com';
  sandbox.initOperatorContext();
  assert.strictEqual(elements.get('operator-context-label').textContent, 'Operator');
  assert.strictEqual(elements.get('operator-context-value').textContent, 'jane.doe@store.com');
  assert.strictEqual(elements.get('operator-avatar-content').textContent, 'JD');
  assert.strictEqual(elements.get('operator-avatar').title, 'jane.doe@store.com');

  // 4. ws.onclose -> ws.onopen restores emerald dot and Optimal status
  const mainWs = createdSockets[0];
  mainWs.onclose();
  assert.strictEqual(elements.get('system-status-dot').style.backgroundColor, '#ef4444');
  mainWs.onopen();
  assert.strictEqual(elements.get('system-status-dot').style.backgroundColor, '');
  assert.ok(elements.get('system-status-dot').classList.contains('bg-emerald-500'));
  assert.strictEqual(elements.get('system-status-text').textContent, 'System Status: Optimal');

  // 5. updateStats handles both nested /ws connected payload and flat /api/stats payload
  sandbox.updateStats({ type: 'connected', stats: { fps: 24.5, active_persons: 3, total_alerts: 2 } });
  assert.strictEqual(elements.get('stat-fps').textContent, 24.5);
  assert.strictEqual(elements.get('stat-persons').textContent, 3);
  assert.strictEqual(elements.get('stat-alerts').textContent, 2);

  sandbox.updateStats({ fps: 29.8, active_persons: 4, total_alerts: 5, frame_count: 1482 });
  assert.strictEqual(elements.get('stat-fps').textContent, 29.8);
  assert.strictEqual(elements.get('stat-persons').textContent, 4);
  assert.strictEqual(elements.get('stat-alerts').textContent, 5);
  assert.strictEqual(elements.get('stat-frames').textContent, 1482);

  // Guard against missing DOM node
  const savedAlertsEl = elements.get('stat-alerts');
  elements.delete('stat-alerts');
  sandbox.updateStats({ total_alerts: 9, frame_count: 1500 });
  assert.strictEqual(elements.get('stat-frames').textContent, 1500);
  elements.set('stat-alerts', savedAlertsEl);

  // 6. switchToWebcam -> startStream cleans up webcam and guards stale onclose
  await sandbox.switchToWebcam();
  const webcamWs = createdSockets[createdSockets.length - 1];
  assert.strictEqual(webcamWs.url, 'wss://store-cam-01.local/ws/stream');
  const staleOnClose = webcamWs.onclose;
  assert.ok(elements.get('_webcam-hidden').srcObject !== null);
  assert.ok(!elements.get('webcam-canvas').classList.contains('hidden'));

  sandbox.startStream('DEMO_FEED');
  assert.strictEqual(webcamWs.closed, true);
  assert.deepStrictEqual(stoppedTracks, ['video-track-1']);
  assert.strictEqual(elements.get('_webcam-hidden').srcObject, null);
  assert.ok(elements.get('webcam-canvas').classList.contains('hidden'));
  assert.ok(!elements.get('video-stream').classList.contains('hidden'));
  assert.ok(elements.get('video-stream').src.startsWith('/video_feed?t='));

  // Invoking stale onclose must not disrupt active stream
  staleOnClose();
  assert.ok(!elements.get('video-stream').classList.contains('hidden'));

  // 7. beforeunload cleans up active webcam
  assert.strictEqual(typeof windowListeners.beforeunload, 'function');
  await sandbox.switchToWebcam();
  const webcamWs2 = createdSockets[createdSockets.length - 1];
  windowListeners.beforeunload();
  assert.strictEqual(webcamWs2.closed, true);
  assert.strictEqual(stoppedTracks.length, 2);
  assert.strictEqual(elements.get('_webcam-hidden').srcObject, null);

  console.log(JSON.stringify({ ok: true }));
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""
        result = subprocess.run(
            [node_bin, "-e", harness],
            env={"APP_SCRIPT": app_script},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"Node harness failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertTrue(payload.get("ok"))


if __name__ == "__main__":
    unittest.main()
