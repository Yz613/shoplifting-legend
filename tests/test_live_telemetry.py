import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_HTML = REPO_ROOT / "frontend" / "index.html"


def extract_app_script() -> str:
    html = FRONTEND_HTML.read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
    for script in scripts:
        if "function updateStats" in script:
            return script
    raise AssertionError("Could not find application <script> block containing updateStats in frontend/index.html")


NODE_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');

const scriptPath = process.argv[1];
const scenarioName = process.argv[2];
const appScript = fs.readFileSync(scriptPath, 'utf8');

function createHarness(options = {}) {
    const elements = {};
    function makeClassList(initial = []) {
        const set = new Set(initial);
        return {
            add: (...cls) => cls.forEach(c => set.add(c)),
            remove: (...cls) => cls.forEach(c => set.delete(c)),
            replace: (oldC, newC) => { set.delete(oldC); set.add(newC); },
            contains: (c) => set.has(c),
        };
    }
    function makeEl(id, textContent = '', classes = []) {
        return {
            id,
            textContent,
            innerHTML: '',
            src: '',
            style: {},
            classList: makeClassList(classes),
            children: [],
            appendChild(child) { this.children.push(child); },
            prepend(child) { this.children.unshift(child); },
            querySelector() { return makeEl('sub'); },
            remove() { delete elements[id]; },
            addEventListener() {},
        };
    }

    const defaultIds = {
        'stat-persons': '0',
        'stat-alerts': '0',
        'stat-fps': '—',
        'stat-frames': '0',
        'system-status-dot': '',
        'system-status-text': '',
        'alerts-list': '',
        'alerts-empty': '',
        'sidebar-alert-badge': '0 PENDING',
        'view-live': '',
        'view-history': '',
        'nav-badge': '',
        'video-empty': '',
        'hud-elements': '',
        'video-stream': '',
        'hud-source': '',
        'zone-canvas': '',
    };
    for (const [id, text] of Object.entries(defaultIds)) {
        elements[id] = makeEl(id, text, id === 'view-live' ? ['active'] : []);
    }
    if (options.omitIds) {
        for (const id of options.omitIds) {
            delete elements[id];
        }
    }

    const consoleErrors = [];
    const sockets = [];
    const fetchCalls = [];
    const intervals = new Map();
    const timeouts = new Map();
    let nextTimerId = 1;

    class MockWebSocket {
        constructor(url) {
            this.url = url;
            this.readyState = MockWebSocket.CONNECTING;
            this.onopen = null;
            this.onclose = null;
            this.onerror = null;
            this.onmessage = null;
            sockets.push(this);
        }
        close() {
            this.readyState = MockWebSocket.CLOSED;
            if (this.onclose) this.onclose({});
        }
        triggerOpen() {
            this.readyState = MockWebSocket.OPEN;
            if (this.onopen) this.onopen({});
        }
        triggerMessage(raw) {
            if (this.onmessage) this.onmessage({ data: raw });
        }
        triggerError(err = new Error('ws error')) {
            this.readyState = MockWebSocket.CLOSED;
            if (this.onerror) this.onerror(err);
        }
        triggerClose() {
            this.readyState = MockWebSocket.CLOSED;
            if (this.onclose) this.onclose({});
        }
    }
    MockWebSocket.CONNECTING = 0;
    MockWebSocket.OPEN = 1;
    MockWebSocket.CLOSING = 2;
    MockWebSocket.CLOSED = 3;

    let statsResponder = options.statsResponder || (() => Promise.resolve({
        ok: true,
        status: 200,
        statusText: 'OK',
        json: () => Promise.resolve({
            fps: 24,
            active_persons: 3,
            total_alerts: 2,
            frame_count: 1450,
            source: 'DEMO',
            running: false,
        }),
    }));

    function mockFetch(url) {
        fetchCalls.push(url);
        if (url.endsWith('/api/stats')) {
            return statsResponder(url, fetchCalls.filter(u => u.endsWith('/api/stats')).length);
        }
        if (url.endsWith('/api/alerts')) {
            return Promise.resolve({
                ok: true,
                status: 200,
                statusText: 'OK',
                json: () => Promise.resolve({ alerts: [] }),
            });
        }
        return Promise.resolve({
            ok: true,
            status: 200,
            statusText: 'OK',
            json: () => Promise.resolve({}),
        });
    }

    const context = {
        window: {
            location: { protocol: 'http:', host: 'localhost:8000' },
            AudioContext: function() {
                return {
                    state: 'running',
                    currentTime: 0,
                    destination: {},
                    resume() {},
                    createOscillator() {
                        return {
                            connect() {},
                            type: '',
                            frequency: { setValueAtTime() {}, exponentialRampToValueAtTime() {} },
                            start() {},
                            stop() {},
                        };
                    },
                    createGain() {
                        return {
                            connect() {},
                            gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} },
                        };
                    },
                };
            },
        },
        localStorage: {
            getItem: () => null,
            setItem: () => {},
        },
        document: {
            getElementById: (id) => elements[id] || null,
            querySelector: () => null,
            querySelectorAll: () => [],
            createElement: (tag) => makeEl(tag),
        },
        DOMPurify: { sanitize: (s) => s },
        WebSocket: MockWebSocket,
        fetch: mockFetch,
        console: {
            log: () => {},
            warn: () => {},
            error: (...args) => consoleErrors.push(args.map(a => (a && a.message) ? a.message : String(a)).join(' ')),
        },
        setInterval: (fn, ms) => {
            const id = nextTimerId++;
            intervals.set(id, { fn, ms });
            return id;
        },
        clearInterval: (id) => {
            intervals.delete(id);
        },
        setTimeout: (fn, ms) => {
            const id = nextTimerId++;
            timeouts.set(id, { fn, ms });
            return id;
        },
        clearTimeout: (id) => {
            timeouts.delete(id);
        },
        Date,
        Math,
        Map,
        Set,
        JSON,
        Error,
        Promise,
    };
    context.window.window = context.window;

    vm.createContext(context);
    vm.runInContext(appScript, context);

    async function flushMicrotasks() {
        for (let i = 0; i < 10; i++) {
            await Promise.resolve();
        }
    }

    async function tickIntervals() {
        const active = [...intervals.values()];
        for (const entry of active) {
            await entry.fn();
        }
        await flushMicrotasks();
    }

    return {
        context,
        elements,
        sockets,
        fetchCalls,
        intervals,
        timeouts,
        consoleErrors,
        flushMicrotasks,
        tickIntervals,
        setStatsResponder(fn) { statsResponder = fn; },
    };
}

async function run() {
    if (scenarioName === 'ws_connected_and_stats_updates') {
        const h = createHarness({
            statsResponder: () => Promise.resolve({
                ok: true, status: 200, statusText: 'OK',
                json: () => Promise.resolve({ fps: 12, active_persons: 1, total_alerts: 1, frame_count: 500, running: false }),
            }),
        });
        await h.flushMicrotasks();
        const afterInit = {
            fps: String(h.elements['stat-fps'].textContent),
            persons: String(h.elements['stat-persons'].textContent),
            alerts: String(h.elements['stat-alerts'].textContent),
            frames: String(h.elements['stat-frames'].textContent),
        };

        const ws = h.sockets[0];
        ws.triggerOpen();
        // connected frame omits frame_count -> #stat-frames must remain 500
        ws.triggerMessage(JSON.stringify({
            type: 'connected',
            stats: { fps: 28, active_persons: 4, total_alerts: 3 },
        }));
        const afterConnected = {
            fps: String(h.elements['stat-fps'].textContent),
            persons: String(h.elements['stat-persons'].textContent),
            alerts: String(h.elements['stat-alerts'].textContent),
            frames: String(h.elements['stat-frames'].textContent),
        };

        // stats frame includes frame_count -> updates all 4 counters
        ws.triggerMessage(JSON.stringify({
            type: 'stats',
            fps: 30,
            active_persons: 5,
            total_alerts: 7,
            frame_count: 1450,
            source: 'DEMO',
            running: true,
        }));
        const afterStats = {
            fps: String(h.elements['stat-fps'].textContent),
            persons: String(h.elements['stat-persons'].textContent),
            alerts: String(h.elements['stat-alerts'].textContent),
            frames: String(h.elements['stat-frames'].textContent),
        };

        console.log(JSON.stringify({ afterInit, afterConnected, afterStats, consoleErrors: h.consoleErrors }));
    }
    else if (scenarioName === 'missing_dom_and_invalid_payloads') {
        const h = createHarness({ omitIds: ['stat-alerts', 'stat-frames'] });
        await h.flushMicrotasks();
        // Direct updateStats calls with null/undefined/primitive and valid object
        h.context.updateStats(null);
        h.context.updateStats(undefined);
        h.context.updateStats('invalid');
        h.context.updateStats({ fps: 25, active_persons: 2, total_alerts: 9, frame_count: 999 });

        const ws = h.sockets[0];
        ws.triggerOpen();
        ws.triggerMessage('{not valid json');
        ws.triggerMessage(JSON.stringify({ type: 'connected', stats: null }));

        console.log(JSON.stringify({
            fps: String(h.elements['stat-fps'].textContent),
            persons: String(h.elements['stat-persons'].textContent),
            consoleErrors: h.consoleErrors,
        }));
    }
    else if (scenarioName === 'polling_gated_on_ws_state') {
        let statsCalls = 0;
        const h = createHarness({
            statsResponder: () => {
                statsCalls++;
                return Promise.resolve({
                    ok: true, status: 200, statusText: 'OK',
                    json: () => Promise.resolve({ fps: 15, active_persons: 2, total_alerts: 4, frame_count: 800, running: false }),
                });
            },
        });
        await h.flushMicrotasks();
        const initialStatsCalls = statsCalls;

        const ws = h.sockets[0];
        ws.triggerOpen();
        const activeIntervalsWhileOpen = h.intervals.size;

        // Advance intervals while WS is open: should not poll /api/stats
        await h.tickIntervals();
        await h.tickIntervals();
        const statsCallsWhileOpen = statsCalls - initialStatsCalls;

        // Disconnect WS: fallback polling should resume with exactly 1 interval
        ws.triggerError(new Error('socket dropped'));
        ws.triggerClose();
        const activeIntervalsAfterClose = h.intervals.size;

        // Tick once with OK response
        h.setStatsResponder(() => {
            statsCalls++;
            return Promise.resolve({
                ok: true, status: 200, statusText: 'OK',
                json: () => Promise.resolve({ fps: 19, active_persons: 6, total_alerts: 8, frame_count: 2048, running: false }),
            });
        });
        await h.tickIntervals();
        const statsCallsAfterFirstFallback = statsCalls - initialStatsCalls;
        const statsAfterFallback = {
            fps: String(h.elements['stat-fps'].textContent),
            persons: String(h.elements['stat-persons'].textContent),
            alerts: String(h.elements['stat-alerts'].textContent),
            frames: String(h.elements['stat-frames'].textContent),
        };

        // Tick again with HTTP 500 error -> should log via console.error
        h.setStatsResponder(() => {
            statsCalls++;
            return Promise.resolve({
                ok: false, status: 500, statusText: 'Internal Server Error',
                json: () => Promise.resolve({}),
            });
        });
        await h.tickIntervals();

        // Trigger reconnect loop -> should not accumulate duplicate intervals
        const reconnectTimeout = [...h.timeouts.values()][0];
        reconnectTimeout.fn();
        const ws2 = h.sockets[1];
        ws2.triggerError(new Error('retry failed'));
        ws2.triggerClose();
        const activeIntervalsAfterReconnectLoop = h.intervals.size;

        // When new WS opens, polling stops again
        ws2.triggerOpen();
        const activeIntervalsAfterReopen = h.intervals.size;

        console.log(JSON.stringify({
            initialStatsCalls,
            activeIntervalsWhileOpen,
            statsCallsWhileOpen,
            activeIntervalsAfterClose,
            statsCallsAfterFirstFallback,
            statsAfterFallback,
            activeIntervalsAfterReconnectLoop,
            activeIntervalsAfterReopen,
            consoleErrors: h.consoleErrors,
        }));
    }
    else if (scenarioName === 'initial_fetch_error_logged') {
        const h = createHarness({
            statsResponder: () => Promise.resolve({
                ok: false, status: 503, statusText: 'Service Unavailable',
                json: () => Promise.resolve({}),
            }),
        });
        await h.flushMicrotasks();
        console.log(JSON.stringify({ consoleErrors: h.consoleErrors }));
    }
    else {
        throw new Error('Unknown scenario: ' + scenarioName);
    }
}

run().catch((err) => {
    console.error(err);
    process.exit(1);
});
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is required to execute frontend telemetry tests")
class LiveTelemetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_script = extract_app_script()
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_script = Path(cls._tmpdir.name) / "app_script.js"
        cls.tmp_script.write_text(cls.app_script, encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def _run_scenario(self, scenario: str) -> dict:
        proc = subprocess.run(
            ["node", "-e", NODE_HARNESS, str(self.tmp_script), scenario],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(f"Node scenario '{scenario}' failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        return json.loads(proc.stdout)

    def test_live_stats_markup_contains_expected_ids_and_no_analytics_total(self):
        html = FRONTEND_HTML.read_text(encoding="utf-8")
        for elem_id in ("stat-persons", "stat-alerts", "stat-fps", "stat-frames"):
            self.assertIn(f'id="{elem_id}"', html)
        self.assertNotIn("analytics-total", html)

    def test_ws_connected_and_stats_update_all_counters_and_preserve_frames(self):
        result = self._run_scenario("ws_connected_and_stats_updates")
        self.assertEqual(result["consoleErrors"], [])

        # Initial /api/stats populates all counters before the first WS tick
        self.assertEqual(
            result["afterInit"],
            {"fps": "12", "persons": "1", "alerts": "1", "frames": "500"},
        )
        # Connected frame updates nested msg.stats and leaves #stat-frames intact
        self.assertEqual(
            result["afterConnected"],
            {"fps": "28", "persons": "4", "alerts": "3", "frames": "500"},
        )
        # Stats frame updates all four counters including #stat-alerts and #stat-frames
        self.assertEqual(
            result["afterStats"],
            {"fps": "30", "persons": "5", "alerts": "7", "frames": "1450"},
        )

    def test_missing_dom_nodes_and_malformed_ws_payloads_do_not_throw(self):
        result = self._run_scenario("missing_dom_and_invalid_payloads")
        self.assertEqual(result["fps"], "25")
        self.assertEqual(result["persons"], "2")
        self.assertTrue(
            any("Failed to handle WebSocket message" in msg for msg in result["consoleErrors"]),
            f"Expected malformed WebSocket JSON error to be logged, got: {result['consoleErrors']}",
        )

    def test_http_polling_gated_on_ws_state_and_resumes_with_error_logging(self):
        result = self._run_scenario("polling_gated_on_ws_state")
        self.assertEqual(result["initialStatsCalls"], 1)
        self.assertEqual(result["activeIntervalsWhileOpen"], 0)
        self.assertEqual(result["statsCallsWhileOpen"], 0)
        self.assertEqual(result["activeIntervalsAfterClose"], 1)
        self.assertEqual(result["statsCallsAfterFirstFallback"], 1)
        self.assertEqual(
            result["statsAfterFallback"],
            {"fps": "19", "persons": "6", "alerts": "8", "frames": "2048"},
        )
        self.assertEqual(result["activeIntervalsAfterReconnectLoop"], 1)
        self.assertEqual(result["activeIntervalsAfterReopen"], 0)
        self.assertTrue(
            any("HTTP 500" in msg for msg in result["consoleErrors"]),
            f"Expected HTTP 500 polling error to be logged, got: {result['consoleErrors']}",
        )

    def test_initial_stats_fetch_logs_errors(self):
        result = self._run_scenario("initial_fetch_error_logged")
        self.assertTrue(
            any("HTTP 503" in msg for msg in result["consoleErrors"]),
            f"Expected initial fetch HTTP 503 error to be logged, got: {result['consoleErrors']}",
        )


if __name__ == "__main__":
    unittest.main()
