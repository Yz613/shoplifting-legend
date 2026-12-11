// --- USER CONTEXT ---
const userContextEl = document.getElementById('user-context');
if (userContextEl) {
    try {
        const userContext = JSON.parse(userContextEl.textContent || '{}');
        window.USER_EMAIL = userContext.email || '';
    } catch {
        window.USER_EMAIL = '';
    }
}

// --- GLOBALS ---
window.API_URL = localStorage.getItem('API_URL') || 'http://localhost:8000';
let ws = null;

// --- NAVIGATION LOGIC ---
function navSwitch(viewId) {
    // Update buttons visually
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.classList.remove('text-primary', 'bg-primary/10');
        btn.classList.add('text-slate-400');
    });
    const clickedLink = document.querySelector(`.nav-btn[data-nav-target="${viewId}"]`);
    if (clickedLink) {
        clickedLink.classList.remove('text-slate-400');
        clickedLink.classList.add('text-primary', 'bg-primary/10');
    }
    // Hide all views, show selected
    document.querySelectorAll('.app-view').forEach(view => {
        view.classList.remove('active');
    });
    const targetView = document.getElementById(viewId);
    if (targetView) {
        targetView.classList.add('active');
    }

    // View-specific initialization
    if (viewId === 'view-history') loadHistory();
    if (viewId === 'view-incident') fetchRecordings();
    if (viewId === 'view-live') document.getElementById('nav-badge').classList.add('hidden');
}

// --- BACKEND INTEGRATION ---
let activeAlerts = new Map(); // Store active alerts to avoid duplicates

// Audio notification
const AudioCtx = window.AudioContext || window.webkitAudioContext;
const audioCtx = AudioCtx ? new AudioCtx() : null;
function playPing() {
    if (!audioCtx) return;
    if (audioCtx.state === 'suspended') audioCtx.resume();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.connect(gain); gain.connect(audioCtx.destination);
    osc.type = 'sine'; osc.frequency.setValueAtTime(880, audioCtx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(440, audioCtx.currentTime + 0.1);
    gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.3);
    osc.start(); osc.stop(audioCtx.currentTime + 0.3);
}

function connectWS() {
    if (ws) ws.close();

    let wsProto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    let wsHost = window.location.host;

    if (window.API_URL) {
        wsProto = window.API_URL.startsWith('https') ? 'wss' : 'ws';
        wsHost = window.API_URL.replace(/^https?:\/\//, '');
    }

    ws = new WebSocket(`${wsProto}://${wsHost}/ws`);
    ws.onopen = () => {
        document.getElementById('system-status-dot').classList.replace('bg-alert-red', 'bg-emerald-500');
        document.getElementById('system-status-dot').style.boxShadow = '0 0 8px rgba(16,185,129,0.8)';
        document.getElementById('system-status-text').textContent = window.API_URL ? "System Status: Cloud GPU" : "System Status: Optimal";
    };
    ws.onclose = () => {
        document.getElementById('system-status-dot').style.backgroundColor = '#ef4444';
        document.getElementById('system-status-dot').style.boxShadow = '0 0 8px rgba(239,68,68,0.8)';
        document.getElementById('system-status-text').textContent = 'System Status: Disconnecting reconnecting...';
        setTimeout(connectWS, 3000);
    };
    ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === 'alert') {
            if (!activeAlerts.has(msg.data.id)) {
                addLiveAlert(msg.data, false);
            }
        }
        else if (msg.type === 'alert_video_ready') {
            // Update stored alert data with video URL
            if (activeAlerts.has(msg.alert_id)) {
                activeAlerts.get(msg.alert_id).video_url = msg.video_url;
            }
            // Add a small video badge to the compact sidebar card
            const card = document.getElementById(`alert-card-${msg.alert_id}`);
            if (card) {
                const badge = document.createElement('span');
                badge.className = 'ml-1 text-[9px] bg-primary/20 text-primary px-1 py-0.5 rounded font-bold';
                badge.textContent = '▶ Clip';
                const descEl = card.querySelector('p');
                if (descEl) descEl.appendChild(badge);
            }
        }
        else if (msg.type === 'alerts_cleared') {
            document.getElementById('alerts-list')['innerHTML'] = DOMPurify.sanitize(`
                <div id="alerts-empty" class="flex flex-col items-center justify-center h-full p-6 text-center text-slate-500">
                    <span class="material-symbols-outlined text-4xl mb-2 opacity-50">verified_user</span>
                    <p class="text-sm">All clear. Monitoring active.</p>
                </div>
            `);
            activeAlerts.clear();
            updateAlertCounter();

            // Note: If user is on history tab, maybe refresh it?
            if (document.getElementById('view-history').classList.contains('active')) {
                loadHistory();
            }
        }
        else updateStats(msg);
    };
    // Also fetch current state to populate UI on load/reconnect
    fetch(window.API_URL + '/api/alerts').then(r => r.json()).then(d => {
        if (d.alerts) d.alerts.forEach(a => {
            if (!activeAlerts.has(a.id)) addLiveAlert(a, true);
        });
    }).catch(console.error);
}

function updateStats(data) {
    if (data.fps !== undefined) document.getElementById('stat-fps').textContent = data.fps;
    if (data.active_persons !== undefined) document.getElementById('stat-persons').textContent = data.active_persons;
    if (data.total_alerts !== undefined) {
        const analyticsTotal = document.getElementById('analytics-total');
        if (analyticsTotal) analyticsTotal.textContent = data.total_alerts;
    }
    if (data.frame_count !== undefined) document.getElementById('stat-frames').textContent = data.frame_count;
}

setInterval(async () => {
    try { const r = await fetch(window.API_URL + '/api/stats'); updateStats(await r.json()); } catch { }
}, 2000);

// --- ALERTS SIDEBAR LOGIC ---
function updateAlertCounter() {
    const count = activeAlerts.size;
    const badge = document.getElementById('sidebar-alert-badge');
    badge.textContent = `${count} PENDING`;
    if (count > 0 && !document.getElementById('view-live').classList.contains('active')) {
        document.getElementById('nav-badge').classList.remove('hidden');
    }
}

function addLiveAlert(alertData, silent = false) {
    activeAlerts.set(alertData.id, alertData);
    updateAlertCounter();

    const empty = document.getElementById('alerts-empty');
    if (empty) empty.remove();

    const list = document.getElementById('alerts-list');

    // Build Tailwind Card
    const card = document.createElement('div');
    card.className = "snap-card relative flex flex-col border-b border-primary/20 bg-background-dark";
    card.id = `alert-card-${alertData.id}`;

    card.addEventListener('click', () => {
        navSwitch('view-incident');
        // If this alert has a clip, auto-play it in the incident player
        const data = activeAlerts.get(alertData.id) || alertData;
        if (data.video_url) {
            document.getElementById('incident-empty').classList.add('hidden');
            const vid = document.getElementById('incident-video');
            vid.src = data.video_url.startsWith('http') ? data.video_url : (window.API_URL + data.video_url);
            vid.play();
            document.getElementById('player-title').textContent = data.description || 'Alert Clip';
        }
    });

    card['innerHTML'] = DOMPurify.sanitize(`
        <div class="p-3 flex justify-between items-center cursor-pointer hover:bg-slate-800 transition-colors">
            <div class="flex flex-col gap-1">
                <div class="flex items-center gap-2">
                    <h3 class="font-bold text-xs text-alert-red uppercase">P-${alertData.person_id}</h3>
                    <span class="bg-black/80 px-1 py-0.5 rounded text-[9px] text-white font-mono border-l border-primary uppercase">${alertData.camera_id}</span>
                </div>
                <p class="text-[11px] text-slate-300 truncate w-48">${alertData.description}</p>
            </div>
            <div class="flex items-center gap-2">
                <span class="text-[10px] text-slate-500 font-mono">${alertData.time_ago || 'Now'}</span>
                <span class="material-symbols-outlined text-sm text-slate-400">chevron_right</span>
            </div>
        </div>
    `);

    list.prepend(card);

    if (!silent) {
        playPing();
        // Show banner
        const banner = document.getElementById('hud-alert-banner');
        banner.textContent = DOMPurify.sanitize(alertData.description);
        banner.classList.remove('opacity-0');
        setTimeout(() => { banner.classList.add('opacity-0'); }, 4000);
    }
}

async function handleAlertDecision(id, decision) {
    try {
        // Instantly remove from view
        const card = document.getElementById(`alert-card-${id}`);
        if (card) card.remove();
        activeAlerts.delete(id);
        updateAlertCounter();

        if (activeAlerts.size === 0) {
            document.getElementById('alerts-list')['innerHTML'] = DOMPurify.sanitize(`
                <div id="alerts-empty" class="flex flex-col items-center justify-center h-full p-6 text-center text-slate-500">
                    <span class="material-symbols-outlined text-4xl mb-2 opacity-50">verified_user</span>
                    <p class="text-sm">All clear. Monitoring active.</p>
                </div>
            `);
        }

        // Ping backend to archive
        await fetch(window.API_URL + `/api/alerts/${id}/archive`, { method: 'POST' });
    } catch (e) { console.error('Archive failed', e); }
}

async function clearAlerts() {
    if (activeAlerts.size === 0) return;
    if (!confirm("Clear and archive all active threats?")) return;
    try {
        await fetch(window.API_URL + '/api/alerts/clear', { method: 'POST' });
    } catch (e) { console.error(e); }
}

// --- HISTORY VIEW ---
function filterHistory(query) {
    query = query.toLowerCase();
    const rows = document.querySelectorAll('#history-table-body tr');
    rows.forEach(row => {
        if (row.children.length > 1) {
            row.style.display = row.textContent.toLowerCase().includes(query) ? '' : 'none';
        }
    });
}

async function loadHistory() {
    const tbody = document.getElementById('history-table-body');
    tbody['innerHTML'] = DOMPurify.sanitize(`<tr><td colspan="5" class="px-6 py-8 text-center text-slate-500"><div class="animate-pulse">Fetching cloud records...</div></td></tr>`);
    try {
        const r = await fetch(window.API_URL + '/api/alerts/history').catch(() => null);
        if (!r || !r.ok) {
            tbody['innerHTML'] = DOMPurify.sanitize(`<tr><td colspan="5" class="px-6 py-8 text-center text-slate-500">Failed to fetch history from Cloud DB.</td></tr>`);
            return;
        }
        const d = await r.json();
        if (!d.alerts || d.alerts.length === 0) {
            tbody['innerHTML'] = DOMPurify.sanitize(`<tr><td colspan="5" class="px-6 py-8 text-center text-slate-500">No cloud alerts found.</td></tr>`);
            return;
        }

        tbody['innerHTML'] = '';
        d.alerts.forEach(a => {
            const row = document.createElement('tr');
            row.className = 'hover:bg-slate-800/30 transition-colors group';

            let thumb = '<div class="w-full h-full bg-slate-800 flex items-center justify-center"><span class="material-symbols-outlined text-slate-600">movie</span></div>';
            if (a.video_url) {
                // We use the video as a thumbnail if there's no b64
                thumb = `<video src="${a.video_url}" muted preload="metadata" class="w-full h-full object-cover opacity-60 group-hover:opacity-100 transition-opacity"></video>`;
            } else if (a.frame_b64) {
                thumb = `<img src="data:image/jpeg;base64,${a.frame_b64}" class="w-full h-full object-cover opacity-60 group-hover:opacity-100 transition-opacity" />`;
            }

            const statusBadge = a.archived
                ? `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase bg-slate-800 text-slate-300">ARCHIVED</span>`
                : `<span class="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] font-bold uppercase bg-alert-red/20 border border-alert-red/50 text-alert-red">ACTIVE</span>`;

            row['innerHTML'] = DOMPurify.sanitize(`
                <td class="px-6 py-4">
                    <div class="relative w-24 aspect-video rounded-md overflow-hidden bg-black border border-slate-700">
                        ${thumb}
                    </div>
                </td>
                <td class="px-6 py-4">
                    <span class="font-bold text-sm text-white uppercase">${(a.description || '').substring(0, 25)}</span>
                    <div class="text-xs text-slate-500 font-mono mt-1">ID: ...${String(a.id || '').slice(-8)}</div>
                </td>
                <td class="px-6 py-4"><span class="text-xs font-mono bg-slate-800 px-2 py-1 rounded text-slate-300 border border-slate-700">${a.camera_id}</span></td>
                <td class="px-6 py-4">
                    ${statusBadge}
                </td>
                <td class="px-6 py-4 text-right">
                    <button type="button" class="review-video-btn inline-flex flex-col items-center justify-center gap-1 text-primary hover:text-white transition-colors">
                        <span class="material-symbols-outlined text-xl">play_circle</span>
                        <span class="text-[9px] uppercase font-bold tracking-widest">Review Video</span>
                    </button>
                </td>
            `);

            const reviewBtn = row.querySelector('.review-video-btn');
            if (reviewBtn) {
                reviewBtn.addEventListener('click', () => {
                    navSwitch('view-incident');
                    document.getElementById('incident-empty').classList.add('hidden');
                    const v = document.getElementById('incident-video');
                    if (a.video_url) {
                        v.src = a.video_url;
                        v.play();
                    }
                    document.getElementById('player-title').textContent = a.description
                        ? a.description.substring(0, 30)
                        : 'Alert Clip';
                });
            }

            tbody.appendChild(row);
        });

    } catch (e) {
        tbody['innerHTML'] = DOMPurify.sanitize(`<tr><td colspan="5" class="px-6 py-8 text-center text-red-500">Failed to load history</td></tr>`);
    }
}

// --- INCIDENT RECORDINGS VIEW ---
async function fetchRecordings() {
    try {
        const r = await fetch(window.API_URL + '/api/recordings');
        const d = await r.json();
        const list = document.getElementById('recordings-list');
        if (d.recordings.length === 0) {
            list['innerHTML'] = DOMPurify.sanitize(`<div class="p-6 text-center text-slate-500 text-sm">No mp4 recordings found</div>`);
            return;
        }
        list['innerHTML'] = '';
        d.recordings.forEach(rec => {
            const block = document.createElement('div');
            block.className = 'recording-item p-3 rounded-lg border border-slate-800 hover:border-primary/50 flex gap-4 items-center';
            block.addEventListener('click', () => {
                document.getElementById('incident-empty').classList.add('hidden');
                document.getElementById('incident-video').src = window.API_URL + '/recordings/' + rec.filename;
                document.getElementById('incident-video').play();
                document.getElementById('player-title').textContent = DOMPurify.sanitize(rec.filename);
                // highlight active
                document.querySelectorAll('.recording-item').forEach(e => e.classList.remove('bg-primary/10', 'border-primary/50'));
                block.classList.add('bg-primary/10', 'border-primary/50');
            });
            block['innerHTML'] = DOMPurify.sanitize(`
                <div class="h-10 w-10 shrink-0 bg-slate-800 rounded flex items-center justify-center text-primary border border-slate-700">
                    <span class="material-symbols-outlined">movie</span>
                </div>
                <div class="min-w-0">
                    <p class="text-xs font-bold text-slate-200 truncate" title="${rec.filename}">${rec.filename}</p>
                    <p class="text-[10px] text-slate-500 font-mono mt-1">${rec.created} • ${(rec.size_mb).toFixed(1)}MB</p>
                </div>
            `);
            list.appendChild(block);
        });
    } catch (e) { }
}

// --- FOCUS ALERT REVIEW LOGIC ---
function focusAlert(id) {
    const alertData = activeAlerts.get(id);
    if (!alertData) return;

    // We want to show it in the main live feed area.
    const liveVideo = document.getElementById('video-stream');
    const alertVideo = document.getElementById('main-alert-video');
    const emptyState = document.getElementById('video-empty');
    const returnBtn = document.getElementById('return-live-btn');
    const hudSource = document.getElementById('hud-source');

    // Hide live feed & empty state
    liveVideo.classList.add('hidden');
    emptyState.classList.add('hidden');

    // Show alert video
    alertVideo.classList.remove('hidden');
    if (alertData.video_url) {
        alertVideo.src = alertData.video_url;
    } else if (alertData.frame_b64) {
        alert("Incident video is still rendering. Try again in just a few seconds.");
        liveVideo.classList.remove('hidden');
        alertVideo.classList.add('hidden');
        return;
    }

    returnBtn.classList.remove('hidden');
    hudSource.textContent = "REVIEWING ALERT: " + alertData.camera_id;
    hudSource.parentElement.classList.remove('border-emerald-500', 'text-emerald-500');
    hudSource.parentElement.classList.add('border-primary', 'text-primary');
    hudSource.previousElementSibling?.classList.remove('bg-emerald-500');
    hudSource.previousElementSibling?.classList.add('bg-primary');
}

function resumeLiveFeed() {
    const alertVideo = document.getElementById('main-alert-video');
    alertVideo.pause();
    alertVideo.src = '';
    alertVideo.classList.add('hidden');

    document.getElementById('return-live-btn').classList.add('hidden');

    // Restore live feed if active
    fetch(window.API_URL + '/api/stats').then(r => r.json()).then(d => {
        const hudSource = document.getElementById('hud-source');
        hudSource.parentElement.classList.remove('border-primary', 'text-primary');
        hudSource.parentElement.classList.add('border-emerald-500', 'text-emerald-500');

        if (d.running) {
            document.getElementById('video-stream').classList.remove('hidden');
            hudSource.textContent = "LIVE // " + (d.source || 'ACTIVE_STREAM');
        } else {
            document.getElementById('video-empty').classList.remove('hidden');
            document.getElementById('hud-elements').classList.add('hidden');
        }
    }).catch(() => { });
}

// --- ZONE DRAWING LOGIC ---
let isDrawingZone = false;
let zonePoints = [];

function toggleZoneDrawMode() {
    const btn = document.getElementById('btn-draw-zone');
    const canvas = document.getElementById('zone-canvas');
    const videoEmpty = document.getElementById('video-empty');

    // Cannot draw if no video is active
    if (!videoEmpty.classList.contains('hidden') && !isDrawingZone) {
        alert("Please start a video feed first before drawing a zone.");
        return;
    }

    isDrawingZone = !isDrawingZone;

    if (isDrawingZone) {
        // Enter Drawing Mode
        btn.classList.replace('bg-fuchsia-900/40', 'bg-fuchsia-600');
        btn.classList.replace('text-fuchsia-300', 'text-white');
        btn['innerHTML'] = DOMPurify.sanitize('<span class="material-symbols-outlined text-[14px] align-middle mr-1">check</span>Save Zone');

        canvas.classList.remove('hidden', 'pointer-events-none');

        // Match canvas internal resolution to the display size of the bounding box
        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width;
        canvas.height = rect.height;

        zonePoints = []; // reset
        drawZonePolygon();

    } else {
        // Save and Exit Mode
        btn.classList.replace('bg-fuchsia-600', 'bg-fuchsia-900/40');
        btn.classList.replace('text-white', 'text-fuchsia-300');
        btn['innerHTML'] = DOMPurify.sanitize('<span class="material-symbols-outlined text-[14px] align-middle mr-1">draw</span>Draw Zone');

        canvas.classList.add('pointer-events-none');

        // Send points to backend if there's an actual polygon (>2 points)
        if (zonePoints.length > 2) {
            // Send normalized coordinates (0.0 to 1.0) so they scale independent of video resolution
            const normalizedPoints = zonePoints.map(p => ({
                x: p.x / canvas.width,
                y: p.y / canvas.height
            }));

            fetch(window.API_URL + '/api/zones', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ zone: normalizedPoints })
            }).then(r => r.json()).then(data => {
                console.log("Zone saved successfully", data);
                // Briefly show a success indicator on the HUD
                const hudSource = document.getElementById('hud-source');
                const origText = hudSource.textContent;
                hudSource.textContent = "ZONE SAVED ✅";
                setTimeout(() => { hudSource.textContent = origText; }, 2000);
                canvas.classList.add('hidden'); // Clear the overlay after saving
            }).catch(e => {
                alert("Failed to save zone configuration.");
                console.error(e);
            });
        } else {
            // Cleared/Cancelled
            fetch(window.API_URL + '/api/zones', { method: 'DELETE' }).catch(() => { });
            canvas.classList.add('hidden');
        }
    }
}

function drawZonePolygon() {
    const canvas = document.getElementById('zone-canvas');
    const ctx = canvas.getContext('2d');

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (zonePoints.length === 0) return;

    // Draw points & lines
    ctx.beginPath();
    ctx.moveTo(zonePoints[0].x, zonePoints[0].y);
    for (let i = 1; i < zonePoints.length; i++) {
        ctx.lineTo(zonePoints[i].x, zonePoints[i].y);
    }

    // Close the polygon physically while drawing so it's clear
    if (zonePoints.length > 2) {
        ctx.lineTo(zonePoints[0].x, zonePoints[0].y);
        ctx.fillStyle = 'rgba(217, 70, 239, 0.2)'; // Fuchsia tint
        ctx.fill();
    }

    ctx.strokeStyle = '#d946ef'; // Fuchsia line
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.stroke();

    // Draw anchor dots
    ctx.setLineDash([]);
    zonePoints.forEach(p => {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#f0abfc';
        ctx.fill();
        ctx.stroke();
    });
}

// --- SOURCE SWITCHING ---
function triggerUpload() { document.getElementById('upload-input').click(); }
function handleFileSelect(e) { if (e.target.files[0]) uploadFile(e.target.files[0]); e.target.value = ''; }

async function uploadFile(file) {
    const fd = new FormData(); fd.append('file', file);
    try {
        document.getElementById('hud-source').textContent = "UPLOADING...";
        document.getElementById('hud-elements').classList.remove('hidden');
        document.getElementById('video-empty').classList.add('hidden');
        const r = await fetch(window.API_URL + '/api/upload', { method: 'POST', body: fd });
        if (!r.ok) {
            const errText = await r.text();
            alert('Upload failed: ' + errText);
            throw new Error(errText);
        }
        startStream('FILE: ' + file.name.substring(0, 10));
    } catch (e) {
        console.error(e);
        document.getElementById('hud-source').textContent = "UPLOAD FAILED";
    }
}

async function switchToDemo() {
    await fetch(window.API_URL + '/api/source/demo', { method: 'POST' });
    startStream('DEMO_FEED');
}

let _webcamWs = null;
let _webcamStream = null;

async function switchToWebcam() {
    // Stop any existing webcam session
    if (_webcamWs) { _webcamWs.close(); _webcamWs = null; }
    if (_webcamStream) { _webcamStream.getTracks().forEach(t => t.stop()); _webcamStream = null; }

    // Request browser camera access
    let stream;
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
    } catch (err) {
        alert('Camera access denied: ' + err.message);
        return;
    }
    _webcamStream = stream;

    // Show annotated output canvas instead of server MJPEG
    const imgEl = document.getElementById('video-stream');
    imgEl.classList.add('hidden');

    // Create/reuse a canvas to show annotated frames returned from server
    let canvas = document.getElementById('webcam-canvas');
    if (!canvas) {
        canvas = document.createElement('canvas');
        canvas.id = 'webcam-canvas';
        canvas.className = imgEl.className.replace('hidden', '') + ' w-full h-full object-contain';
        imgEl.parentNode.insertBefore(canvas, imgEl);
    }
    canvas.classList.remove('hidden');
    canvas.width = 320; canvas.height = 240;
    const ctx = canvas.getContext('2d');

    document.getElementById('video-empty').classList.add('hidden');
    document.getElementById('hud-elements').classList.remove('hidden');
    document.getElementById('hud-source').textContent = 'LIVE // BROWSER_CAM';

    // Hidden video element to capture camera frames from
    let hiddenVideo = document.getElementById('_webcam-hidden');
    if (!hiddenVideo) {
        hiddenVideo = document.createElement('video');
        hiddenVideo.id = '_webcam-hidden';
        hiddenVideo.style.display = 'none';
        hiddenVideo.playsInline = true;
        hiddenVideo.muted = true;
        document.body.appendChild(hiddenVideo);
    }
    hiddenVideo.srcObject = stream;
    await hiddenVideo.play();

    // Connect WebSocket for frame streaming
    let wsUrl;
    if (window.API_URL) {
        const wsProto = window.API_URL.startsWith('https') ? 'wss://' : 'ws://';
        const wsHost = window.API_URL.replace(/^https?:\/\//, '');
        wsUrl = wsProto + wsHost + '/ws/stream';
    } else {
        const wsProto = window.location.protocol === 'https:' ? 'wss://' : 'ws://';
        wsUrl = wsProto + window.location.host + '/ws/stream';
    }
    const ws = new WebSocket(wsUrl);
    _webcamWs = ws;
    ws.binaryType = 'arraybuffer';

    // Off-screen canvas to compress camera frames before sending
    const offscreen = document.createElement('canvas');
    offscreen.width = 320; offscreen.height = 240;
    const offCtx = offscreen.getContext('2d');

    function sendNextFrame() {
        if (ws.readyState !== WebSocket.OPEN) return;
        offCtx.drawImage(hiddenVideo, 0, 0, 320, 240);
        offscreen.toBlob(blob => {
            if (blob && ws.readyState === WebSocket.OPEN) {
                blob.arrayBuffer().then(buf => {
                    ws.send(buf);
                });
            }
        }, 'image/jpeg', 0.6);
    }

    ws.onopen = () => {
        sendNextFrame();
    };

    // Draw annotated frames returned from server onto canvas
    ws.onmessage = (evt) => {
        const blob = new Blob([evt.data], { type: 'image/jpeg' });
        const url = URL.createObjectURL(blob);
        const img = new Image();
        img.onload = () => {
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
            URL.revokeObjectURL(url);
            // Send next frame only after current one is rendered (ping-pong perfectly prevents lag)
            requestAnimationFrame(sendNextFrame);
        };
        img.src = url;
    };

    ws.onclose = () => {
        if (_webcamStream) { _webcamStream.getTracks().forEach(t => t.stop()); _webcamStream = null; }
        canvas.classList.add('hidden');
        imgEl.classList.remove('hidden');
    };
}

function startStream(nameLabel) {
    document.getElementById('video-empty').classList.add('hidden');
    document.getElementById('hud-elements').classList.remove('hidden');
    const img = document.getElementById('video-stream');
    img.src = window.API_URL + '/video_feed?t=' + Date.now();
    img.classList.remove('hidden');
    document.getElementById('hud-source').textContent = "LIVE // " + nameLabel;
}

function connectColab() {
    const url = prompt("Enter Google Colab URL (e.g. https://xyz.loca.lt):", window.API_URL || "");
    if (url !== null) {
        // Strip trailing slash if present
        window.API_URL = url.replace(/\/$/, "");
        localStorage.setItem('API_URL', window.API_URL);
        window.location.reload();
    }
}

function downloadIncidentClip() {
    const incidentVideo = document.getElementById('incident-video');
    if (incidentVideo && incidentVideo.src) {
        const a = document.createElement('a');
        a.href = incidentVideo.src;
        a.download = 'incident.mp4';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    }
}

// --- EVENT BINDINGS ---
document.querySelectorAll('[data-nav-target]').forEach(btn => {
    btn.addEventListener('click', () => navSwitch(btn.dataset.navTarget));
});

document.getElementById('btn-draw-zone')?.addEventListener('click', toggleZoneDrawMode);
document.getElementById('btn-upload')?.addEventListener('click', triggerUpload);
document.getElementById('btn-webcam')?.addEventListener('click', switchToWebcam);
document.getElementById('btn-demo')?.addEventListener('click', switchToDemo);
document.getElementById('btn-colab')?.addEventListener('click', connectColab);
document.getElementById('btn-resume-live')?.addEventListener('click', resumeLiveFeed);
document.getElementById('btn-clear-alerts')?.addEventListener('click', clearAlerts);
document.getElementById('btn-refresh-recordings')?.addEventListener('click', fetchRecordings);
document.getElementById('btn-download-clip')?.addEventListener('click', downloadIncidentClip);

document.getElementById('history-search-input')?.addEventListener('keyup', (e) => {
    filterHistory(e.target.value);
});

document.getElementById('upload-input')?.addEventListener('change', handleFileSelect);

document.getElementById('zone-canvas')?.addEventListener('click', (e) => {
    if (!isDrawingZone) return;
    const canvas = document.getElementById('zone-canvas');
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    zonePoints.push({ x, y });
    drawZonePolygon();
});

// --- INIT ---
connectWS();
fetch(window.API_URL + '/api/alerts').then(r => r.json()).then(d => {
    if (d.alerts && d.alerts.length > 0) d.alerts.reverse().forEach(a => addLiveAlert(a, true));
}).catch(() => { });

fetch(window.API_URL + '/api/stats').then(r => r.json()).then(d => {
    if (d.running) startStream(d.source || 'ACTIVE_STREAM');
}).catch(() => { });
