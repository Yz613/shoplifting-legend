# RetailGuard AI — Shoplifting Detection Tool

> AI-powered real-time retail shoplifting detection system.

## What it Does

Monitors camera feeds using computer vision to:
- **Detect** people, bags, and hands in every frame (YOLOv8)
- **Track** each person across frames with persistent IDs (ByteTrack)
- **Flag** suspicious behavior when hands interact with bags (concealment heuristic)
- **Alert** security staff via a real-time web dashboard

## Screenshots / Features

| Feature | Details |
|---|---|
| 🎯 Detection | YOLOv8n (nano) — fast, runs on CPU |
| 🧑 Tracking | ByteTrack — persistent person IDs |
| 🚨 Alerts | Real-time WebSocket push to browser |
| 📹 Sources | Webcam, uploaded video, RTSP URL |
| 🎭 Demo Mode | Works without a GPU or camera |
| 📊 Dashboard | Live MJPEG feed + alert panel + stats |

## Quick Start

### 1. Install Python dependencies

```bash
cd shoplifting-detector/backend
pip install -r requirements.txt
```

### 2. Run in Demo Mode (no webcam needed)

```bash
cd shoplifting-detector/backend
DEMO_MODE=true python app.py
```

Then open **http://localhost:8000** in your browser.

### 3. Run with Webcam

```bash
cd shoplifting-detector/backend
DEMO_MODE=false DEFAULT_SOURCE=0 python app.py
```

### 4. Run with a Video File

Upload a video file via the **📂 Upload Video** button in the dashboard.

### 5. Docker (optional)

```bash
cd shoplifting-detector
docker-compose up
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Server                        │
│  GET /          → Dashboard HTML                        │
│  GET /video_feed → MJPEG stream (annotated frames)      │
│  GET /api/alerts → JSON alert history                   │
│  GET /api/stats  → Live stats                           │
│  WS  /ws        → Real-time alert push                  │
│  POST /api/upload → Upload video file                   │
└──────────────────────┬──────────────────────────────────┘
                       │
            ┌──────────▼──────────┐
            │     Detector        │
            │  YOLOv8 + ByteTrack │
            │  Suspicious Action  │
            │  Heuristic          │
            └──────────┬──────────┘
                       │
            ┌──────────▼──────────┐
            │   Alert Manager     │
            │  Cooldown filter    │
            │  Frame snapshot     │
            │  WS broadcast       │
            └─────────────────────┘
```

## How the Suspicious Behavior Heuristic Works

1. For each tracked person, the "hand region" is approximated as the lower-middle 40% of their bounding box
2. If the hand region overlaps (IoU ≥ 0.08) with a detected bag/backpack for 12+ consecutive frames → Alert
3. Per-person cooldown (8 seconds) prevents duplicate alerts

## Upgrading to Production

| Enhancement | How |
|---|---|
| Better accuracy | Swap `yolov8n` → `yolov8m` or `yolov8l` |
| Multi-camera | Run multiple `Detector` instances, one per stream |
| Re-identification | Add SOLIDER-REID model for cross-camera tracking |
| Action recognition | Add ACAR-Net for spatio-temporal action detection |
| GPU acceleration | Install `ultralytics[gpu]` + CUDA |
| TensorRT | Export model: `yolo export model=yolov8n.pt format=engine` |
| Database | Replace in-memory alerts with PostgreSQL |

## Tech Stack

- **Detection**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Tracking**: ByteTrack (built into Ultralytics)
- **Server**: [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org)
- **Video**: OpenCV
- **Frontend**: Vanilla HTML/CSS/JS (no dependencies)
