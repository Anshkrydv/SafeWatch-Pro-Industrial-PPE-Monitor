# 🦺 SafeWatch Pro – Industrial PPE Safety Monitor

![SafeWatch Dashboard](assets/dashboard_basic.png)

Real-time PPE compliance detection, alert generation, and incident logging
for industrial environments — powered by **YOLOv8**, **OpenCV**, and **Streamlit**.

## 🎯 Problem Statement

Industrial environments face safety risks due to missing PPE such as helmets, safety vests, gloves, and eye protection. Manual monitoring is inefficient and prone to delays.

SafeWatch Pro automates PPE compliance monitoring using computer vision, generating real-time alerts, logging incidents, and providing analytics dashboards for safety teams.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Live Video Feed** | Webcam, RTSP IP-camera, or built-in demo simulation |
| **PPE Detection** | Hard hat · Safety vest · Gloves · Boots · Face mask · Eye protection |
| **Violation Alerts** | Three-tier alerting (INFO / WARNING / CRITICAL) with escalation & cooldown |
| **Incident Logging** | SQLite persistence with CSV/JSON export |
| **Zone Management** | Per-zone PPE requirements, occupancy limits, and heatmap |
| **Analytics Dashboard** | Compliance trends, violation breakdown, severity distribution |
| **Demo Mode** | Animated synthetic scene — no camera or GPU needed |
 ---

## 📸 Dashboard Preview

### Live Monitoring

![Live Dashboard](assets/dashboard_basic.png)

### Alert Generation

![Alerts](assets/dashboard_working.png)

### Analytics Dashboard

![Analytics](assets/analytics1.png)
![Analytics](assets/analytics2.png)
![Analytics](assets/analytics3.png)

---
## 🏗 System Architecture

```text
Video Input
(Webcam / RTSP / MP4 / Demo)
            │
            ▼
YOLOv8 PPE Detection
            │
            ▼
Violation Detection
            │
            ▼
Alert Escalation
(INFO → WARNING → CRITICAL)
            │
            ▼
Incident Logging (SQLite)
            │
            ▼
Analytics Dashboard (Streamlit)
```
---

## 🏗 Project Structure

```
safety_monitor/
├── app.py              ← Streamlit UI (main entry point)
├── detector.py         ← YOLOv8 PPE detector + demo engine
├── alert_system.py     ← Tiered alert generation & escalation
├── incident_logger.py  ← SQLite incident persistence
├── config.py           ← All tunable parameters & class lists
├── requirements.txt
└── data/
    └── incidents.db    ← Auto-created at runtime
```

---
## ⚙ Tech Stack

| Category | Tools |
|----------|--------|
| Computer Vision | YOLOv8, OpenCV |
| Backend | Python, SQLite |
| Dashboard | Streamlit, Plotly |
| Data | Pandas, NumPy |
| Deployment | Git, GitHub |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU acceleration** (optional): install `torch` with CUDA support
> before installing `ultralytics`.

### 2. Run in demo mode (no camera required)

```bash
streamlit run app.py
```

Open <http://localhost:8501>, select **Demo (Simulation)** in the sidebar,
and press **▶ START**.

### 3. Connect a real camera

Select **Webcam** (index 0) or paste an **RTSP URL**, then press **▶ START**.

---

## 🤖 Using a Custom YOLOv8 Model

### Option A – Pre-trained Roboflow model (recommended)

1. Download the [Construction Safety dataset](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety) from Roboflow.
2. Train or export to YOLOv8 format.
3. Set the path:

```bash
export SW_MODEL_PATH=/path/to/best.pt
streamlit run app.py
```

### Option B – Fine-tune yourself

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")          # start from COCO backbone
model.train(
    data  = "construction_safety.yaml",
    epochs= 100,
    imgsz = 640,
)
```

---
## 🎥 Supported Inputs

✅ Webcam

✅ RTSP CCTV Stream

✅ MP4 Video Input

✅ Demo Simulation

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SW_MODEL_PATH` | `None` | Path to custom YOLOv8 weights |
| `SW_FRAME_WIDTH` | `800` | Capture width |
| `SW_FRAME_HEIGHT` | `480` | Capture height |
| `SW_TARGET_FPS` | `25` | Target capture FPS |
| `SW_DB_PATH` | `data/incidents.db` | SQLite database path |
| `SW_RETENTION_HOURS` | `72` | Hours to retain incidents |

---

## 🎛 Sidebar Controls

| Control | Effect |
|---|---|
| **Video Source** | Choose webcam index, RTSP URL, or demo |
| **PPE Requirements** | Toggle which items are mandatory |
| **Active Zones** | Enable / disable monitoring zones |
| **Violation Threshold** | Consecutive violations before escalation |
| **Min Compliance Rate** | Trigger CRITICAL alert if rate drops below |
| **Confidence / IOU** | YOLOv8 detection sensitivity |
| **Process Every N Frames** | Trade latency for CPU load |

---

## 📊 Detection Classes

### PPE Items (compliant)
`hard_hat` · `safety_vest` · `safety_gloves` · `safety_boots` · `face_mask` · `eye_protection`

### Violation Classes
`no_hard_hat` · `no_safety_vest` · `no_gloves` · `no_boots` · `no_face_mask` · `no_eye_prot`

---

## 🔌 RTSP Integration Example

```python
# For Hikvision cameras
rtsp_url = "rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101"

# For Dahua cameras
rtsp_url = "rtsp://admin:password@192.168.1.200:554/cam/realmonitor?channel=1&subtype=0"

# For generic ONVIF streams
rtsp_url = "rtsp://user:pass@10.0.0.5/stream1"
```

---

## 📋 Incident Export

Incidents auto-save to SQLite. Export from the **Incidents** tab:

- **CSV** – For spreadsheets / Power BI / Tableau
- Programmatic export:

```python
from incident_logger import IncidentLogger
logger = IncidentLogger()
logger.export_csv("report_2024.csv")
logger.export_json("report_2024.json")
```

---

## 🔒 Deployment Notes

- For **multi-camera** setups, run one Streamlit instance per camera or
  implement a frame broker (e.g., Kafka / Redis Streams).
- For **server deployment**, use `streamlit run app.py --server.port 8501 --server.address 0.0.0.0`.
- Add **authentication** with `streamlit-authenticator` for production.
- Store the database on **persistent shared storage** (NAS / S3 via Litestream)
  for multi-node resilience.

---

## 📄 License

MIT — free to use in commercial and personal projects.

---

## 🔮 Future Improvements

- Multi-camera support
- Kafka/Redis event streaming
- Cloud deployment
- Email/SMS alerts
- Edge deployment on Jetson Nano
- Mobile notifications

---
## 👨‍💻 Author

**Ansh Kumar**

GitHub:

https://github.com/Anshkrydv

---
