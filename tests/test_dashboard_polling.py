import json
import pathlib
import shutil
import subprocess
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX_HTML = REPO_ROOT / "frontend" / "index.html"

NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const [htmlPath, scenario] = process.argv.slice(1);
const html = fs.readFileSync(htmlPath, "utf8");
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const appScript = scripts[scripts.length - 1];

function createEnv(options = {}) {
  let now = 0;
  let nextTimerId = 1;
  const timers = new Map();
  const requests = [];
  const sockets = [];
  const docListeners = {};
  const deferredFetches = [];

  function setTimer(fn, delay, interval) {
    const id = nextTimerId++;
    const safeDelay = Math.max(0, Number(delay) || 0);
    timers.set(id, {
      id,
      fn,
      delay: safeDelay,
      runAt: now + safeDelay,
      interval,
    });
    return id;
  }

  function clearTimer(id) {
    timers.delete(id);
  }

  function advance(ms) {
    const target = now + ms;
    while (true) {
      let earliest = null;
      for (const timer of timers.values()) {
        if (
          timer.runAt <= target &&
          (!earliest ||
            timer.runAt < earliest.runAt ||
            (timer.runAt === earliest.runAt && timer.id < earliest.id))
        ) {
          earliest = timer;
        }
      }
      if (!earliest) break;
      now = earliest.runAt;
      if (earliest.interval) {
        earliest.runAt = now + earliest.delay;
      } else {
        timers.delete(earliest.id);
      }
      earliest.fn();
    }
    now = target;
  }

  function flushMicrotasks() {
    return new Promise((resolve) => setImmediate(resolve));
  }

  function makeEl(id) {
    return {
      id,
      textContent: "",
      innerHTML: "",
      src: "",
      style: {},
      children: [],
      classList: {
        _set: new Set(),
        add(c) {
          this._set.add(c);
        },
        remove(c) {
          this._set.delete(c);
        },
        replace(a, b) {
          this._set.delete(a);
          this._set.add(b);
        },
        contains(c) {
          return this._set.has(c);
        },
      },
      prepend(child) {
        this.children.unshift(child);
      },
      appendChild(child) {
        this.children.push(child);
      },
      addEventListener() {},
      remove() {},
      querySelector() {
        return null;
      },
      pause() {},
      play() {},
      parentElement: { classList: { add() {}, remove() {} } },
      previousElementSibling: { classList: { add() {}, remove() {} } },
    };
  }

  const elements = new Map();
  const doc = {
    hidden: Boolean(options.initialHidden),
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    },
    querySelectorAll() {
      return [];
    },
    querySelector() {
      return null;
    },
    createElement(tag) {
      return makeEl(tag);
    },
    addEventListener(ev, fn) {
      docListeners[ev] = docListeners[ev] || [];
      docListeners[ev].push(fn);
    },
    dispatchVisibility(hidden) {
      doc.hidden = hidden;
      (docListeners["visibilitychange"] || []).forEach((fn) => fn());
    },
  };

  class MockWebSocket {
    constructor(url) {
      this.url = url;
      this.createdAt = now;
      this.readyState = MockWebSocket.CONNECTING;
      sockets.push(this);
    }
    close() {
      this.readyState = MockWebSocket.CLOSED;
      if (this.onclose) this.onclose();
    }
    triggerOpen() {
      this.readyState = MockWebSocket.OPEN;
      if (this.onopen) this.onopen();
    }
    triggerClose() {
      this.readyState = MockWebSocket.CLOSED;
      if (this.onclose) this.onclose();
    }
    triggerMessage(payload) {
      if (this.onmessage) {
        this.onmessage({ data: JSON.stringify(payload) });
      }
    }
  }
  MockWebSocket.CONNECTING = 0;
  MockWebSocket.OPEN = 1;
  MockWebSocket.CLOSING = 2;
  MockWebSocket.CLOSED = 3;

  const fetchImpl = (url) => {
    requests.push({ t: now, url });
    if (options.deferAlerts && url.endsWith("/api/alerts")) {
      return new Promise((resolve) => {
        deferredFetches.push({
          url,
          resolve: (body) => resolve({ json: () => Promise.resolve(body) }),
        });
      });
    }
    if (options.fetchHandler) {
      const body = options.fetchHandler(url, now);
      return Promise.resolve({ json: () => Promise.resolve(body) });
    }
    const body = url.endsWith("/api/alerts")
      ? { alerts: [] }
      : { fps: 28, active_persons: 2, total_alerts: 3, frame_count: 150, running: false, source: "CAM_1" };
    return Promise.resolve({ json: () => Promise.resolve(body) });
  };

  const sandbox = {
    window: {
      location: { protocol: "http:", host: "localhost:8000" },
      AudioContext: function () {
        return {
          state: "running",
          resume() {},
          createOscillator() {
            return {
              connect() {},
              start() {},
              stop() {},
              frequency: {
                setValueAtTime() {},
                exponentialRampToValueAtTime() {},
              },
            };
          },
          createGain() {
            return {
              connect() {},
              gain: {
                setValueAtTime() {},
                exponentialRampToValueAtTime() {},
              },
            };
          },
          currentTime: 0,
          destination: {},
        };
      },
    },
    document: doc,
    localStorage: { getItem: () => null, setItem: () => {} },
    DOMPurify: { sanitize: (s) => s },
    WebSocket: MockWebSocket,
    fetch: fetchImpl,
    setTimeout: (fn, d) => setTimer(fn, d, false),
    clearTimeout: clearTimer,
    setInterval: (fn, d) => setTimer(fn, d, true),
    clearInterval: clearTimer,
    console: { error: () => {}, log: () => {}, warn: () => {} },
  };
  sandbox.window.window = sandbox.window;
  vm.runInNewContext(appScript, sandbox);

  return {
    getNow: () => now,
    advance,
    flushMicrotasks,
    requests,
    sockets,
    doc,
    sandbox,
    deferredFetches,
    timers,
  };
}

async function main() {
  if (scenario === "active_ws") {
    const env = createEnv();
    await env.flushMicrotasks();
    const startupAlerts = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;
    const startupStats = env.requests.filter((r) => r.url.endsWith("/api/stats")).length;
    env.sockets[0].triggerOpen();
    env.requests.length = 0;
    env.advance(60000);
    await env.flushMicrotasks();
    env.sockets[0].triggerMessage({
      type: "stats",
      fps: 29.5,
      active_persons: 4,
      total_alerts: 7,
      frame_count: 999,
    });
    return {
      startupAlerts,
      startupStats,
      statsIn60s: env.requests.filter((r) => r.url.endsWith("/api/stats")).length,
      alertsIn60s: env.requests.filter((r) => r.url.endsWith("/api/alerts")).length,
      renderedStats: {
        fps: env.doc.getElementById("stat-fps").textContent,
        persons: env.doc.getElementById("stat-persons").textContent,
        total: env.doc.getElementById("analytics-total").textContent,
        frames: env.doc.getElementById("stat-frames").textContent,
      },
    };
  }

  if (scenario === "fallback_when_closed") {
    const env = createEnv();
    await env.flushMicrotasks();
    env.sockets[0].triggerOpen();
    env.requests.length = 0;
    env.sockets[0].triggerClose();
    for (let i = 0; i < 60; i++) {
      env.advance(1000);
      const latest = env.sockets[env.sockets.length - 1];
      if (latest.readyState === 0) latest.triggerClose();
    }
    await env.flushMicrotasks();
    const statsWhileClosed60s = env.requests.filter((r) => r.url.endsWith("/api/stats")).length;
    const alertsWhileClosed60s = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;

    env.requests.length = 0;
    // Trigger reconnect and open
    env.advance(30000);
    const reconnected = env.sockets[env.sockets.length - 1];
    reconnected.triggerOpen();
    await env.flushMicrotasks();
    const resyncAlertsOnReconnect = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;

    env.requests.length = 0;
    env.advance(60000);
    await env.flushMicrotasks();
    const statsAfterReopen60s = env.requests.filter((r) => r.url.endsWith("/api/stats")).length;
    return {
      statsWhileClosed60s,
      alertsWhileClosed60s,
      resyncAlertsOnReconnect,
      statsAfterReopen60s,
    };
  }

  if (scenario === "hidden_tab") {
    const env = createEnv();
    await env.flushMicrotasks();
    env.sockets[0].triggerOpen();
    env.sockets[0].triggerClose();
    env.doc.dispatchVisibility(true);
    env.requests.length = 0;
    const socketsBeforeHidden = env.sockets.length;
    env.advance(60000);
    await env.flushMicrotasks();
    const statsWhileHidden60s = env.requests.filter((r) => r.url.endsWith("/api/stats")).length;
    const alertsWhileHidden60s = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;
    const socketsWhileHidden60s = env.sockets.length - socketsBeforeHidden;

    // Return to visible while ws is closed -> immediate 1 stats fetch + reconnectWS
    env.doc.dispatchVisibility(false);
    await env.flushMicrotasks();
    const statsOnReturn = env.requests.filter((r) => r.url.endsWith("/api/stats")).length;
    const socketsOnReturn = env.sockets.length - socketsBeforeHidden;

    // Open socket, hide tab, return to visible -> should NOT fetch stats or open new ws
    env.sockets[env.sockets.length - 1].triggerOpen();
    await env.flushMicrotasks();
    env.requests.length = 0;
    const socketsWhenOpen = env.sockets.length;
    env.doc.dispatchVisibility(true);
    env.advance(10000);
    env.doc.dispatchVisibility(false);
    env.advance(10000);
    await env.flushMicrotasks();
    return {
      statsWhileHidden60s,
      alertsWhileHidden60s,
      socketsWhileHidden60s,
      statsOnReturn,
      socketsOnReturn,
      statsWhenOpenToggle: env.requests.filter((r) => r.url.endsWith("/api/stats")).length,
      socketsWhenOpenToggle: env.sockets.length - socketsWhenOpen,
    };
  }

  if (scenario === "alerts_dedupe_and_order") {
    const env = createEnv({ deferAlerts: true });
    // Startup triggered 1 syncAlerts() which is still in flight.
    // Calling syncAlerts() again concurrently must be ignored.
    env.sandbox.syncAlerts();
    env.sandbox.syncAlerts();
    const concurrentRequests = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;

    // Resolve initial /api/alerts (backend returns newest-first)
    env.deferredFetches[0].resolve({
      alerts: [
        { id: "a3", person_id: 3, camera_id: "CAM1", description: "Newest", confidence: 0.91 },
        { id: "a2", person_id: 2, camera_id: "CAM1", description: "Middle", confidence: 0.85 },
        { id: "a1", person_id: 1, camera_id: "CAM1", description: "Oldest", confidence: 0.80 },
      ],
    });
    await env.flushMicrotasks();
    const initialOrder = env.doc.getElementById("alerts-list").children.map((c) => c.id);

    // First ws.onopen should NOT trigger another /api/alerts
    env.sockets[0].triggerOpen();
    await env.flushMicrotasks();
    const afterFirstOpen = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;

    // Disconnect and fail 2 reconnects -> 0 additional /api/alerts
    env.sockets[0].triggerClose();
    env.advance(3000);
    env.sockets[env.sockets.length - 1].triggerClose();
    env.advance(6000);
    env.sockets[env.sockets.length - 1].triggerClose();
    const afterFailedReconnects = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;

    // Next reconnect succeeds -> 1 resync /api/alerts with a newer alert + existing alerts
    env.advance(12000);
    env.sockets[env.sockets.length - 1].triggerOpen();
    const afterSuccessfulReconnect = env.requests.filter((r) => r.url.endsWith("/api/alerts")).length;
    env.deferredFetches[1].resolve({
      alerts: [
        { id: "a4", person_id: 4, camera_id: "CAM1", description: "After Reconnect", confidence: 0.95 },
        { id: "a3", person_id: 3, camera_id: "CAM1", description: "Newest", confidence: 0.91 },
      ],
    });
    await env.flushMicrotasks();
    const orderAfterReconnect = env.doc.getElementById("alerts-list").children.map((c) => c.id);

    return {
      concurrentRequests,
      initialOrder,
      afterFirstOpen,
      afterFailedReconnects,
      afterSuccessfulReconnect,
      orderAfterReconnect,
    };
  }

  if (scenario === "backoff_and_guard") {
    const env = createEnv();
    await env.flushMicrotasks();
    env.sockets[0].triggerOpen();
    const delays = [];
    let lastCloseTime = env.getNow();
    env.sockets[0].triggerClose();

    for (let i = 0; i < 6; i++) {
      const beforeCount = env.sockets.length;
      env.advance(35000);
      if (env.sockets.length > beforeCount) {
        const created = env.sockets[beforeCount];
        delays.push(created.createdAt - lastCloseTime);
        lastCloseTime = env.getNow();
        created.triggerClose();
      }
    }

    // Reconnect and open -> backoff should reset to 3000ms
    env.advance(30000);
    const recovered = env.sockets[env.sockets.length - 1];
    recovered.triggerOpen();
    const disconnectAt = env.getNow();
    recovered.triggerClose();
    const countBeforeReset = env.sockets.length;
    env.advance(3000);
    const resetDelay = env.sockets[countBeforeReset].createdAt - disconnectAt;

    // Guard overlapping timers: calling connectWS() manually clears previous ws.onclose and timer
    const currentWs = env.sockets[env.sockets.length - 1];
    currentWs.triggerClose(); // schedules a timer
    const countBeforeManual = env.sockets.length;
    env.sandbox.connectWS(); // must clear pending timer and previous onclose
    env.sockets[env.sockets.length - 1].triggerOpen();
    env.advance(60000);
    const extraSocketsAfterManual = env.sockets.length - (countBeforeManual + 1);

    return { delays, resetDelay, extraSocketsAfterManual };
  }

  if (scenario === "resume_live_feed") {
    const env = createEnv({
      fetchHandler: (url) => {
        if (url.endsWith("/api/stats")) {
          return { running: true, source: "AISLE_4" };
        }
        return { alerts: [] };
      },
    });
    await env.flushMicrotasks();
    env.sockets[0].triggerOpen();
    env.requests.length = 0;
    env.sandbox.resumeLiveFeed();
    await env.flushMicrotasks();
    return {
      statsCalls: env.requests.filter((r) => r.url.endsWith("/api/stats")).length,
      hudSource: env.doc.getElementById("hud-source").textContent,
    };
  }

  throw new Error("Unknown scenario: " + scenario);
}

main().then((res) => {
  process.stdout.write(JSON.stringify(res));
}).catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is required to execute frontend dashboard script tests")
class DashboardPollingTests(unittest.TestCase):
    def _run_scenario(self, scenario: str) -> dict:
        proc = subprocess.run(
            ["node", "-e", NODE_HARNESS, str(INDEX_HTML), scenario],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    def test_active_websocket_sends_zero_stats_polls_and_single_startup_alert_fetch(self):
        result = self._run_scenario("active_ws")
        self.assertEqual(result["startupAlerts"], 1)
        self.assertEqual(result["startupStats"], 1)
        self.assertEqual(result["statsIn60s"], 0)
        self.assertEqual(result["alertsIn60s"], 0)
        self.assertEqual(
            result["renderedStats"],
            {"fps": 29.5, "persons": 4, "total": 7, "frames": 999},
        )

    def test_fallback_stats_polling_runs_only_when_ws_closed_and_visible(self):
        result = self._run_scenario("fallback_when_closed")
        self.assertEqual(result["statsWhileClosed60s"], 30)
        self.assertEqual(result["alertsWhileClosed60s"], 0)
        self.assertEqual(result["resyncAlertsOnReconnect"], 1)
        self.assertEqual(result["statsAfterReopen60s"], 0)

    def test_hidden_tab_stops_stats_polling_and_reconnect_timers_until_visible(self):
        result = self._run_scenario("hidden_tab")
        self.assertEqual(result["statsWhileHidden60s"], 0)
        self.assertEqual(result["alertsWhileHidden60s"], 0)
        self.assertEqual(result["socketsWhileHidden60s"], 0)
        self.assertEqual(result["statsOnReturn"], 1)
        self.assertEqual(result["socketsOnReturn"], 1)
        self.assertEqual(result["statsWhenOpenToggle"], 0)
        self.assertEqual(result["socketsWhenOpenToggle"], 0)

    def test_alerts_sync_deduplicates_in_flight_preserves_order_and_resyncs_on_reconnect(self):
        result = self._run_scenario("alerts_dedupe_and_order")
        self.assertEqual(result["concurrentRequests"], 1)
        self.assertEqual(result["initialOrder"], ["alert-card-a3", "alert-card-a2", "alert-card-a1"])
        self.assertEqual(result["afterFirstOpen"], 1)
        self.assertEqual(result["afterFailedReconnects"], 1)
        self.assertEqual(result["afterSuccessfulReconnect"], 2)
        self.assertEqual(
            result["orderAfterReconnect"],
            ["alert-card-a4", "alert-card-a3", "alert-card-a2", "alert-card-a1"],
        )

    def test_reconnect_exponential_backoff_resets_on_open_and_guards_overlapping_timers(self):
        result = self._run_scenario("backoff_and_guard")
        self.assertEqual(result["delays"], [3000, 6000, 12000, 24000, 30000, 30000])
        self.assertEqual(result["resetDelay"], 3000)
        self.assertEqual(result["extraSocketsAfterManual"], 0)

    def test_resume_live_feed_preserves_user_triggered_stats_fetch(self):
        result = self._run_scenario("resume_live_feed")
        self.assertEqual(result["statsCalls"], 1)
        self.assertEqual(result["hudSource"], "LIVE // AISLE_4")


if __name__ == "__main__":
    unittest.main()
