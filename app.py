"""
Real-Time Industrial Safety Monitoring System
Main Streamlit Application
"""
"""
Real-Time Industrial Safety Monitoring System
Main Streamlit Application
"""
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
import threading
from datetime import datetime, timedelta
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from collections import deque, defaultdict

from detector import PPEDetector
from alert_system import AlertSystem, AlertLevel
from incident_logger import IncidentLogger
from config import CONFIG

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SafeWatch Pro – Industrial PPE Monitor",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg-primary:    #0a0d12;
    --bg-secondary:  #111620;
    --bg-card:       #161c28;
    --accent-green:  #00ff88;
    --accent-amber:  #ffb800;
    --accent-red:    #ff3b5c;
    --accent-blue:   #3b82f6;
    --text-primary:  #e8eaf0;
    --text-muted:    #6b7280;
    --border:        #1f2937;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border);
}

/* Remove default streamlit padding */
.block-container { padding-top: 1rem; }

/* Metric cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 12px 12px 0 0;
}
.metric-card.green::before  { background: var(--accent-green); }
.metric-card.amber::before  { background: var(--accent-amber); }
.metric-card.red::before    { background: var(--accent-red); }
.metric-card.blue::before   { background: var(--accent-blue); }

.metric-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1;
}
.metric-value.green { color: var(--accent-green); }
.metric-value.amber { color: var(--accent-amber); }
.metric-value.red   { color: var(--accent-red); }
.metric-value.blue  { color: var(--accent-blue); }
.metric-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}

/* Alert banner */
.alert-critical {
    background: rgba(255,59,92,0.1);
    border: 1px solid rgba(255,59,92,0.4);
    border-left: 4px solid var(--accent-red);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #fca5a5;
}
.alert-warning {
    background: rgba(255,184,0,0.08);
    border: 1px solid rgba(255,184,0,0.3);
    border-left: 4px solid var(--accent-amber);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #fde68a;
}
.alert-info {
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.3);
    border-left: 4px solid var(--accent-blue);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #93c5fd;
}

/* Header */
.app-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.5rem 0 1rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.app-title { font-size: 1.6rem; font-weight: 800; margin: 0; }
.app-subtitle { font-size: 0.78rem; color: var(--text-muted); letter-spacing: 0.08em; }
.status-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
}
.status-dot.live   { background: var(--accent-green); box-shadow: 0 0 6px var(--accent-green); animation: pulse 2s infinite; }
.status-dot.paused { background: var(--accent-amber); }
.status-dot.off    { background: var(--text-muted); }

@keyframes pulse {
    0%,100% { opacity: 1; }
    50%      { opacity: 0.4; }
}

/* Zone badge */
.zone-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-right: 4px;
    margin-bottom: 4px;
}
.zone-safe    { background: rgba(0,255,136,0.1);  color: var(--accent-green); border: 1px solid rgba(0,255,136,0.3); }
.zone-warning { background: rgba(255,184,0,0.1);  color: var(--accent-amber); border: 1px solid rgba(255,184,0,0.3); }
.zone-danger  { background: rgba(255,59,92,0.1);  color: var(--accent-red);   border: 1px solid rgba(255,59,92,0.3); }

/* Dataframe styling */
[data-testid="stDataFrame"] { background: var(--bg-card); border-radius: 8px; }

/* Streamlit overrides */
.stButton button {
    background: transparent;
    border: 1px solid var(--accent-green);
    color: var(--accent-green);
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    transition: all 0.2s;
}
.stButton button:hover {
    background: var(--accent-green);
    color: var(--bg-primary);
}
</style>
""", unsafe_allow_html=True)


# ── Session State Init ──────────────────────────────────────────────────────────
def init_session_state():
    defaults = {
        "monitoring_active": False,
        "detector": None,
        "alert_system": None,
        "logger": None,
        "frame_count": 0,
        "violation_count": 0,
        "person_count": 0,
        "compliance_rate": 100.0,
        "compliance_history": deque(maxlen=60),
        "fps_history": deque(maxlen=30),
        "recent_alerts": deque(maxlen=20),
        "zone_status": {},
        "current_frame": None,
        "camera_source": 0,
        "selected_tab": "Live Monitor",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session_state()


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ System Configuration")
    st.divider()

    # Camera source
    source_type = st.radio("Video Source", ["Webcam", "RTSP Stream", "MP4 File", "Demo (Simulation)"], index=3)
    if source_type == "Webcam":
        cam_id = st.number_input("Camera Index", 0, 8, 0)
        st.session_state.camera_source = int(cam_id)
    elif source_type == "RTSP Stream":
        rtsp_url = st.text_input("RTSP URL", "rtsp://user:pass@192.168.1.100/stream1")
        st.session_state.camera_source = rtsp_url
    elif source_type == "MP4 File":
        mp4_path = st.text_input("Path to MP4 file", "video.mp4",
                                  help="Absolute or relative path to any MP4 / AVI / MOV file")
        if mp4_path and not Path(mp4_path).exists():
            st.warning(f"File not found: {mp4_path}")
        st.session_state.camera_source = mp4_path
        st.session_state.source_is_file = True
    else:
        st.session_state.camera_source = "demo"
        st.session_state.source_is_file = False

    st.divider()
    st.markdown("### 🦺 PPE Requirements")
    ppe_required = {}
    ppe_required["hard_hat"]       = st.checkbox("Hard Hat",         value=True)
    ppe_required["safety_vest"]    = st.checkbox("Safety Vest",      value=True)
    ppe_required["safety_gloves"]  = st.checkbox("Safety Gloves",    value=False)
    ppe_required["safety_boots"]   = st.checkbox("Safety Boots",     value=False)
    ppe_required["face_mask"]      = st.checkbox("Face Mask",        value=False)
    ppe_required["eye_protection"] = st.checkbox("Eye Protection",   value=False)

    st.divider()
    st.markdown("### 🏭 Zone Configuration")
    zones = st.multiselect(
        "Active Zones",
        ["Zone A – Assembly", "Zone B – Welding", "Zone C – Chemical", "Zone D – Loading"],
        default=["Zone A – Assembly", "Zone B – Welding"],
    )

    st.divider()
    st.markdown("### 🚨 Alert Thresholds")
    alert_threshold = st.slider("Violation Alert Threshold", 1, 10, 3,
                                help="Trigger alert after N consecutive violations")
    compliance_floor = st.slider("Min Compliance Rate (%)", 50, 100, 80,
                                 help="Alert if compliance drops below this")

    st.divider()
    st.markdown("### 🎛️ Detection Settings")
    conf_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.45, 0.05)
    iou_threshold  = st.slider("IOU Threshold",         0.1, 1.0, 0.45, 0.05)
    frame_skip     = st.slider("Process Every N Frames", 1, 5, 2)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ START", use_container_width=True):
            st.session_state.monitoring_active = True
            if st.session_state.detector is None:
                st.session_state.detector = PPEDetector(
                    conf=conf_threshold,
                    iou=iou_threshold,
                    #required_ppe=ppe_required,
                )
            if st.session_state.alert_system is None:
                st.session_state.alert_system = AlertSystem(
                    violation_threshold=alert_threshold,
                    compliance_floor=compliance_floor,
                )
            if st.session_state.logger is None:
                st.session_state.logger = IncidentLogger()
    with col2:
        if st.button("⏹ STOP", use_container_width=True):
            st.session_state.monitoring_active = False


# ── Header ───────────────────────────────────────────────────────────────────────
status_class = "live" if st.session_state.monitoring_active else "off"
status_label = "LIVE" if st.session_state.monitoring_active else "OFFLINE"

st.markdown(f"""
<div class="app-header">
  <div>
    <p class="app-title">🦺 SafeWatch <span style="color:#00ff88">Pro</span></p>
    <p class="app-subtitle">Industrial PPE Compliance & Safety Monitoring System</p>
  </div>
  <div style="margin-left:auto; text-align:right">
    <span class="status-dot {status_class}"></span>
    <span style="font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:{'#00ff88' if st.session_state.monitoring_active else '#6b7280'}">{status_label}</span>
    <br><span style="font-size:0.72rem; color:#6b7280">{datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Navigation Tabs ─────────────────────────────────────────────────────────────
tab_live, tab_analytics, tab_incidents, tab_zones = st.tabs([
    "📹 Live Monitor", "📊 Analytics", "📋 Incidents", "🗺️ Zone Overview"
])


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 1 – LIVE MONITOR
# ─────────────────────────────────────────────────────────────────────────────
with tab_live:
    # Metrics row
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        c = "green" if st.session_state.compliance_rate >= 80 else ("amber" if st.session_state.compliance_rate >= 60 else "red")
        st.markdown(f"""
        <div class="metric-card {c}">
          <div class="metric-label">Compliance Rate</div>
          <div class="metric-value {c}">{st.session_state.compliance_rate:.1f}%</div>
          <div class="metric-sub">↑ last 60 s avg</div>
        </div>""", unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card blue">
          <div class="metric-label">Persons Detected</div>
          <div class="metric-value blue">{st.session_state.person_count}</div>
          <div class="metric-sub">in frame</div>
        </div>""", unsafe_allow_html=True)

    with m3:
        vc = st.session_state.violation_count
        vc_color = "red" if vc > 0 else "green"
        st.markdown(f"""
        <div class="metric-card {vc_color}">
          <div class="metric-label">Active Violations</div>
          <div class="metric-value {vc_color}">{vc}</div>
          <div class="metric-sub">current frame</div>
        </div>""", unsafe_allow_html=True)

    with m4:
        fc = st.session_state.frame_count
        st.markdown(f"""
        <div class="metric-card amber">
          <div class="metric-label">Frames Processed</div>
          <div class="metric-value amber">{fc:,}</div>
          <div class="metric-sub">since session start</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Video + Alerts side by side
    vid_col, alert_col = st.columns([3, 1])

    with vid_col:
        frame_placeholder = st.empty()

    with alert_col:
        st.markdown("**🚨 Live Alerts**")
        alert_placeholder = st.empty()

    # Compliance trend
    st.markdown("**📈 Compliance Trend (last 60 s)**")
    chart_placeholder = st.empty()

    # ── Main monitoring loop (demo simulation) ──────────────────────────────
    if st.session_state.monitoring_active:
        detector      = st.session_state.detector
        alert_system  = st.session_state.alert_system
        logger        = st.session_state.logger

        # Open real detector for non-demo sources
        is_demo = st.session_state.camera_source == "demo"
        if not is_demo:
            from detector import PPEDetector as RealDetector
            real_detector = RealDetector(conf=conf_threshold, iou=iou_threshold)
            real_detector.open(st.session_state.camera_source)
        else:
            real_detector = None

        # Progress bar placeholder (shown for file sources only)
        progress_placeholder = st.empty()

        _iter = 0
        while st.session_state.monitoring_active:
            t0 = time.time()

            # Stop loop when video file reaches the end
            if real_detector and real_detector.is_file and real_detector.finished:
                st.info("Video finished. Press STOP or reload to process again.")
                break

            # Generate / capture frame
            if is_demo:
                frame, detections = detector.process_demo_frame(_iter)
                annotated = None   # draw_detections called below
            else:
                raw_frame = real_detector.read_frame()
                if raw_frame is None:
                    time.sleep(0.02)
                    _iter += 1
                    continue
                annotated, detections = real_detector.process(raw_frame)
                frame = raw_frame

                # Show progress bar for file playback
                if real_detector.is_file and real_detector.total_frames > 0:
                    pct  = real_detector.progress()
                    fn   = real_detector.current_frame_number()
                    prog_html = f"""
                    <div style="background:#1f2937;border-radius:6px;height:8px;margin-bottom:4px">
                      <div style="background:#00ff88;width:{pct*100:.1f}%;height:8px;border-radius:6px"></div>
                    </div>
                    <span style="font-family:monospace;font-size:0.72rem;color:#6b7280">
                      Frame {fn} / {real_detector.total_frames} &nbsp;({pct*100:.1f}%)
                    </span>"""
                    progress_placeholder.markdown(prog_html, unsafe_allow_html=True)

            st.session_state.frame_count += 1
            _iter += 1

            if frame is not None and _iter % frame_skip == 0:
                # Draw detections (demo path only; real path already has annotated)
                if is_demo:
                    annotated = detector.draw_detections(frame, detections)
                # (annotated already set by real_detector.process() for non-demo)

                # Stats
                persons    = detections.get("persons", [])
                violations = detections.get("violations", [])
                compliant  = len(persons) - len(violations)

                st.session_state.person_count    = len(persons)
                st.session_state.violation_count = len(violations)
                rate = (compliant / len(persons) * 100) if persons else 100.0
                st.session_state.compliance_rate = rate
                st.session_state.compliance_history.append(rate)

                # Alerts
                new_alerts = alert_system.evaluate(detections, rate)
                for a in new_alerts:
                    st.session_state.recent_alerts.appendleft(a)
                    logger.log_incident(a, detections)

                # FPS
                elapsed = time.time() - t0
                fps = 1.0 / elapsed if elapsed > 0 else 0
                st.session_state.fps_history.append(fps)

                # Render frame
                frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB",
                                        use_container_width=True,
                                        caption=f"FPS: {fps:.1f} | Frame #{st.session_state.frame_count}")

                # Render alerts panel
                alert_html = ""
                for a in list(st.session_state.recent_alerts)[:8]:
                    cls  = "alert-critical" if a["level"] == "CRITICAL" else \
                           "alert-warning"  if a["level"] == "WARNING"  else "alert-info"
                    icon = "🔴" if a["level"] == "CRITICAL" else \
                           "🟡" if a["level"] == "WARNING"  else "🔵"
                    alert_html += f"""
                    <div class="{cls}">
                      {icon} <b>{a['level']}</b><br>
                      {a['message']}<br>
                      <span style="font-size:0.68rem;opacity:0.7">{a['timestamp']}</span>
                    </div>"""
                alert_placeholder.markdown(alert_html or
                    '<div class="alert-info">✅ No active alerts</div>',
                    unsafe_allow_html=True)

                # Compliance chart
                if len(st.session_state.compliance_history) > 1:
                    hist = list(st.session_state.compliance_history)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=hist,
                        mode="lines",
                        fill="tozeroy",
                        line=dict(color="#00ff88", width=2),
                        fillcolor="rgba(0,255,136,0.08)",
                    ))
                    fig.add_hline(y=compliance_floor, line_dash="dash",
                                  line_color="#ffb800", opacity=0.6,
                                  annotation_text=f"Floor {compliance_floor}%",
                                  annotation_font_color="#ffb800")
                    fig.update_layout(
                        height=180, margin=dict(l=0, r=0, t=10, b=0),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        yaxis=dict(range=[0, 100], color="#6b7280",
                                   gridcolor="#1f2937", ticksuffix="%"),
                        xaxis=dict(color="#6b7280", gridcolor="#1f2937"),
                        showlegend=False,
                    )
                    chart_placeholder.plotly_chart(fig, use_container_width=True,
                                                   config={"displayModeBar": False},key=f"compliance_chart_{time.time()}")

            time.sleep(0.04)   # ~25 fps cap

    else:
        # Placeholder when not monitoring
        frame_placeholder.markdown("""
        <div style="background:#161c28; border:1px solid #1f2937; border-radius:12px;
                    display:flex; align-items:center; justify-content:center;
                    height:360px; flex-direction:column; gap:1rem;">
          <span style="font-size:3rem">📷</span>
          <p style="color:#6b7280; font-family:'JetBrains Mono',monospace; font-size:0.85rem">
            Press <b>▶ START</b> in the sidebar to begin monitoring
          </p>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 2 – ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
with tab_analytics:
    logger = st.session_state.logger
    if logger is None:
        st.info("Start monitoring to populate analytics.")
    else:
        df = logger.get_incidents_df()

        st.markdown("### 📊 Session Analytics")
        a1, a2, a3, a4 = st.columns(4)

        total_incidents   = len(df)
        critical_count    = len(df[df["level"] == "CRITICAL"]) if not df.empty else 0
        avg_compliance    = df["compliance_rate"].mean() if not df.empty else 100.0
        top_violation     = df["violation_type"].mode()[0] if not df.empty else "—"

        with a1:
            st.markdown(f"""<div class="metric-card red">
              <div class="metric-label">Total Incidents</div>
              <div class="metric-value red">{total_incidents}</div>
            </div>""", unsafe_allow_html=True)
        with a2:
            st.markdown(f"""<div class="metric-card amber">
              <div class="metric-label">Critical Alerts</div>
              <div class="metric-value amber">{critical_count}</div>
            </div>""", unsafe_allow_html=True)
        with a3:
            c2 = "green" if avg_compliance >= 80 else "amber"
            st.markdown(f"""<div class="metric-card {c2}">
              <div class="metric-label">Avg Compliance</div>
              <div class="metric-value {c2}">{avg_compliance:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with a4:
            st.markdown(f"""<div class="metric-card blue">
              <div class="metric-label">Top Violation</div>
              <div class="metric-value blue" style="font-size:1rem; padding-top:0.4rem">{top_violation}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if not df.empty:
            c_left, c_right = st.columns(2)

            with c_left:
                st.markdown("**Violations by Type**")
                vtype = df["violation_type"].value_counts().reset_index()
                vtype.columns = ["type", "count"]
                fig_bar = px.bar(
                    vtype, x="count", y="type", orientation="h",
                    color="count", color_continuous_scale=[[0,"#1f2937"],[1,"#ff3b5c"]],
                    template="plotly_dark",
                )
                fig_bar.update_layout(
                    height=280, margin=dict(l=0, r=0, t=0, b=0),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False, coloraxis_showscale=False,
                    yaxis_title="", xaxis_title="Count",
                )
                st.plotly_chart(fig_bar, use_container_width=True,
                                config={"displayModeBar": False},key="violations_bar")

            with c_right:
                st.markdown("**Alert Severity Distribution**")
                sev = df["level"].value_counts().reset_index()
                sev.columns = ["level", "count"]
                color_map = {"CRITICAL": "#ff3b5c", "WARNING": "#ffb800", "INFO": "#3b82f6"}
                fig_pie = px.pie(
                    sev, names="level", values="count",
                    color="level", color_discrete_map=color_map,
                    template="plotly_dark", hole=0.5,
                )
                fig_pie.update_layout(
                    height=280, margin=dict(l=0, r=0, t=0, b=0),
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(font=dict(color="#6b7280")),
                )
                st.plotly_chart(fig_pie, use_container_width=True,
                                config={"displayModeBar": False},key="severity_pie")

            # Timeline
            st.markdown("**Incidents Over Time**")
            df["ts"] = pd.to_datetime(df["timestamp"])
            df_t = df.set_index("ts").resample("30s")["level"].count().reset_index()
            df_t.columns = ["time", "count"]
            fig_line = px.area(df_t, x="time", y="count",
                               template="plotly_dark",
                               color_discrete_sequence=["#3b82f6"])
            fig_line.update_layout(
                height=200, margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="", yaxis_title="Incidents / 30s",
            )
            st.plotly_chart(fig_line, use_container_width=True,
                            config={"displayModeBar": False},key="timeline_chart")
        else:
            st.info("No incidents logged yet in this session.")


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 3 – INCIDENTS
# ─────────────────────────────────────────────────────────────────────────────
with tab_incidents:
    logger = st.session_state.logger
    st.markdown("### 📋 Incident Log")

    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    with col_f1:
        filter_level = st.selectbox("Filter by Level",
                                    ["All", "CRITICAL", "WARNING", "INFO"])
    with col_f2:
        filter_type = st.selectbox("Filter by Violation",
                                   ["All", "no_hard_hat", "no_safety_vest",
                                    "no_gloves", "low_compliance", "multiple_violations"])
    with col_f3:
        if st.button("🗑️ Clear Log", use_container_width=True):
            if logger:
                logger.clear()
            st.rerun()

    if logger:
        df = logger.get_incidents_df()
        if not df.empty:
            if filter_level != "All":
                df = df[df["level"] == filter_level]
            if filter_type != "All":
                df = df[df["violation_type"] == filter_type]

            # Color-coded level column
            def style_level(val):
                colors = {"CRITICAL": "#ff3b5c", "WARNING": "#ffb800", "INFO": "#3b82f6"}
                return f"color: {colors.get(val, '#e8eaf0')}; font-weight: bold"

            styled = df[["timestamp", "level", "violation_type", "persons_detected",
                         "violations_detected", "compliance_rate", "zone", "message"]
                       ].style.map(style_level, subset=["level"])
            st.dataframe(styled, use_container_width=True, height=420)

            # Export
            csv_data = df.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Export CSV",
                data=csv_data,
                file_name=f"safety_incidents_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
        else:
            st.info("No incidents to display.")
    else:
        st.info("Start monitoring to generate incident data.")


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 4 – ZONE OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
with tab_zones:
    st.markdown("### 🗺️ Zone Status Overview")

    zone_data = [
        {"zone": "Zone A – Assembly",  "persons": 4, "violations": 0, "status": "safe",    "compliance": 100},
        {"zone": "Zone B – Welding",   "persons": 2, "violations": 1, "status": "warning", "compliance": 50},
        {"zone": "Zone C – Chemical",  "persons": 3, "violations": 2, "status": "danger",  "compliance": 33},
        {"zone": "Zone D – Loading",   "persons": 0, "violations": 0, "status": "safe",    "compliance": 100},
    ]

    cols = st.columns(2)
    for i, z in enumerate(zone_data):
        badge_cls  = f"zone-{z['status']}"
        icon       = "✅" if z["status"] == "safe" else ("⚠️" if z["status"] == "warning" else "🚨")
        comp_color = "#00ff88" if z["compliance"] >= 80 else ("#ffb800" if z["compliance"] >= 50 else "#ff3b5c")

        with cols[i % 2]:
            st.markdown(f"""
            <div class="metric-card {'green' if z['status']=='safe' else ('amber' if z['status']=='warning' else 'red')}"
                 style="margin-bottom:1rem">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem">
                <b style="font-size:0.95rem">{icon} {z['zone']}</b>
                <span class="zone-badge {badge_cls}">{z['status'].upper()}</span>
              </div>
              <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:0.8rem; text-align:center">
                <div>
                  <div style="font-size:1.4rem; font-weight:700; font-family:'JetBrains Mono',monospace; color:#3b82f6">{z['persons']}</div>
                  <div style="font-size:0.65rem; color:#6b7280; text-transform:uppercase; letter-spacing:0.08em">Persons</div>
                </div>
                <div>
                  <div style="font-size:1.4rem; font-weight:700; font-family:'JetBrains Mono',monospace; color:#ff3b5c">{z['violations']}</div>
                  <div style="font-size:0.65rem; color:#6b7280; text-transform:uppercase; letter-spacing:0.08em">Violations</div>
                </div>
                <div>
                  <div style="font-size:1.4rem; font-weight:700; font-family:'JetBrains Mono',monospace; color:{comp_color}">{z['compliance']}%</div>
                  <div style="font-size:0.65rem; color:#6b7280; text-transform:uppercase; letter-spacing:0.08em">Compliance</div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("**🔑 PPE Compliance Heatmap by Zone**")
    zones_hm  = ["Zone A", "Zone B", "Zone C", "Zone D"]
    ppe_items = ["Hard Hat", "Safety Vest", "Gloves", "Boots", "Eye Protection"]
    heatmap_data = np.array([
        [100, 100,  50, 100, 100],
        [ 50, 100, 100,  75,  50],
        [ 33,  66,  33,  66,  33],
        [100, 100, 100, 100, 100],
    ])
    fig_hm = go.Figure(go.Heatmap(
        z=heatmap_data,
        x=ppe_items, y=zones_hm,
        colorscale=[[0,"#ff3b5c"],[0.5,"#ffb800"],[1,"#00ff88"]],
        zmin=0, zmax=100,
        text=[[f"{v}%" for v in row] for row in heatmap_data],
        texttemplate="%{text}",
        textfont={"size": 13, "color": "white"},
        showscale=True,
        colorbar=dict(ticksuffix="%", tickfont=dict(color="#6b7280")),
    ))
    fig_hm.update_layout(
        height=240, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#6b7280"),
        xaxis=dict(side="top"),
    )
    st.plotly_chart(fig_hm, use_container_width=True, config={"displayModeBar": False})


'''
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import time
import threading
from datetime import datetime, timedelta
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from collections import deque, defaultdict

from detector import PPEDetector
from alert_system import AlertSystem, AlertLevel
from incident_logger import IncidentLogger
from config import CONFIG

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SafeWatch Pro – Industrial PPE Monitor",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg-primary:    #0a0d12;
    --bg-secondary:  #111620;
    --bg-card:       #161c28;
    --accent-green:  #00ff88;
    --accent-amber:  #ffb800;
    --accent-red:    #ff3b5c;
    --accent-blue:   #3b82f6;
    --text-primary:  #e8eaf0;
    --text-muted:    #6b7280;
    --border:        #1f2937;
}

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border);
}

/* Remove default streamlit padding */
.block-container { padding-top: 1rem; }

/* Metric cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 12px 12px 0 0;
}
.metric-card.green::before  { background: var(--accent-green); }
.metric-card.amber::before  { background: var(--accent-amber); }
.metric-card.red::before    { background: var(--accent-red); }
.metric-card.blue::before   { background: var(--accent-blue); }

.metric-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1;
}
.metric-value.green { color: var(--accent-green); }
.metric-value.amber { color: var(--accent-amber); }
.metric-value.red   { color: var(--accent-red); }
.metric-value.blue  { color: var(--accent-blue); }
.metric-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}

/* Alert banner */
.alert-critical {
    background: rgba(255,59,92,0.1);
    border: 1px solid rgba(255,59,92,0.4);
    border-left: 4px solid var(--accent-red);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #fca5a5;
}
.alert-warning {
    background: rgba(255,184,0,0.08);
    border: 1px solid rgba(255,184,0,0.3);
    border-left: 4px solid var(--accent-amber);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #fde68a;
}
.alert-info {
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.3);
    border-left: 4px solid var(--accent-blue);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    color: #93c5fd;
}

/* Header */
.app-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.5rem 0 1rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.app-title { font-size: 1.6rem; font-weight: 800; margin: 0; }
.app-subtitle { font-size: 0.78rem; color: var(--text-muted); letter-spacing: 0.08em; }
.status-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
}
.status-dot.live   { background: var(--accent-green); box-shadow: 0 0 6px var(--accent-green); animation: pulse 2s infinite; }
.status-dot.paused { background: var(--accent-amber); }
.status-dot.off    { background: var(--text-muted); }

@keyframes pulse {
    0%,100% { opacity: 1; }
    50%      { opacity: 0.4; }
}

/* Zone badge */
.zone-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-right: 4px;
    margin-bottom: 4px;
}
.zone-safe    { background: rgba(0,255,136,0.1);  color: var(--accent-green); border: 1px solid rgba(0,255,136,0.3); }
.zone-warning { background: rgba(255,184,0,0.1);  color: var(--accent-amber); border: 1px solid rgba(255,184,0,0.3); }
.zone-danger  { background: rgba(255,59,92,0.1);  color: var(--accent-red);   border: 1px solid rgba(255,59,92,0.3); }

/* Dataframe styling */
[data-testid="stDataFrame"] { background: var(--bg-card); border-radius: 8px; }

/* Streamlit overrides */
.stButton button {
    background: transparent;
    border: 1px solid var(--accent-green);
    color: var(--accent-green);
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    transition: all 0.2s;
}
.stButton button:hover {
    background: var(--accent-green);
    color: var(--bg-primary);
}
</style>
""", unsafe_allow_html=True)


# ── Session State Init ──────────────────────────────────────────────────────────
def init_session_state():
    defaults = {
        "monitoring_active": False,
        "detector": None,
        "alert_system": None,
        "logger": None,
        "frame_count": 0,
        "violation_count": 0,
        "person_count": 0,
        "compliance_rate": 100.0,
        "compliance_history": deque(maxlen=60),
        "fps_history": deque(maxlen=30),
        "recent_alerts": deque(maxlen=20),
        "zone_status": {},
        "current_frame": None,
        "camera_source": 0,
        "selected_tab": "Live Monitor",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session_state()


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ System Configuration")
    st.divider()

    # Camera source
    source_type = st.radio("Video Source", ["Webcam", "RTSP Stream", "Demo (Simulation)"], index=2)
    if source_type == "Webcam":
        cam_id = st.number_input("Camera Index", 0, 8, 0)
        st.session_state.camera_source = int(cam_id)
    elif source_type == "RTSP Stream":
        rtsp_url = st.text_input("RTSP URL", "rtsp://user:pass@192.168.1.100/stream1")
        st.session_state.camera_source = rtsp_url
    else:
        st.session_state.camera_source = "demo"

    st.divider()
    st.markdown("### 🦺 PPE Requirements")
    ppe_required = {}
    ppe_required["hard_hat"]       = st.checkbox("Hard Hat",         value=True)
    ppe_required["safety_vest"]    = st.checkbox("Safety Vest",      value=True)
    ppe_required["safety_gloves"]  = st.checkbox("Safety Gloves",    value=False)
    ppe_required["safety_boots"]   = st.checkbox("Safety Boots",     value=False)
    ppe_required["face_mask"]      = st.checkbox("Face Mask",        value=False)
    ppe_required["eye_protection"] = st.checkbox("Eye Protection",   value=False)

    st.divider()
    st.markdown("### 🏭 Zone Configuration")
    zones = st.multiselect(
        "Active Zones",
        ["Zone A – Assembly", "Zone B – Welding", "Zone C – Chemical", "Zone D – Loading"],
        default=["Zone A – Assembly", "Zone B – Welding"],
    )

    st.divider()
    st.markdown("### 🚨 Alert Thresholds")
    alert_threshold = st.slider("Violation Alert Threshold", 1, 10, 3,
                                help="Trigger alert after N consecutive violations")
    compliance_floor = st.slider("Min Compliance Rate (%)", 50, 100, 80,
                                 help="Alert if compliance drops below this")

    st.divider()
    st.markdown("### 🎛️ Detection Settings")
    conf_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.45, 0.05)
    iou_threshold  = st.slider("IOU Threshold",         0.1, 1.0, 0.45, 0.05)
    frame_skip     = st.slider("Process Every N Frames", 1, 5, 2)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ START", use_container_width=True):
            st.session_state.monitoring_active = True
            if st.session_state.detector is None:
                st.session_state.detector = PPEDetector(
                    conf=conf_threshold,
                    iou=iou_threshold,
                    required_ppe=ppe_required,
                )
            if st.session_state.alert_system is None:
                st.session_state.alert_system = AlertSystem(
                    violation_threshold=alert_threshold,
                    compliance_floor=compliance_floor,
                )
            if st.session_state.logger is None:
                st.session_state.logger = IncidentLogger()
    with col2:
        if st.button("⏹ STOP", use_container_width=True):
            st.session_state.monitoring_active = False


# ── Header ───────────────────────────────────────────────────────────────────────
status_class = "live" if st.session_state.monitoring_active else "off"
status_label = "LIVE" if st.session_state.monitoring_active else "OFFLINE"

st.markdown(f"""
<div class="app-header">
  <div>
    <p class="app-title">🦺 SafeWatch <span style="color:#00ff88">Pro</span></p>
    <p class="app-subtitle">Industrial PPE Compliance & Safety Monitoring System</p>
  </div>
  <div style="margin-left:auto; text-align:right">
    <span class="status-dot {status_class}"></span>
    <span style="font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:{'#00ff88' if st.session_state.monitoring_active else '#6b7280'}">{status_label}</span>
    <br><span style="font-size:0.72rem; color:#6b7280">{datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Navigation Tabs ─────────────────────────────────────────────────────────────
tab_live, tab_analytics, tab_incidents, tab_zones = st.tabs([
    "📹 Live Monitor", "📊 Analytics", "📋 Incidents", "🗺️ Zone Overview"
])


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 1 – LIVE MONITOR
# ─────────────────────────────────────────────────────────────────────────────
with tab_live:
    # Metrics row
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        c = "green" if st.session_state.compliance_rate >= 80 else ("amber" if st.session_state.compliance_rate >= 60 else "red")
        st.markdown(f"""
        <div class="metric-card {c}">
          <div class="metric-label">Compliance Rate</div>
          <div class="metric-value {c}">{st.session_state.compliance_rate:.1f}%</div>
          <div class="metric-sub">↑ last 60 s avg</div>
        </div>""", unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card blue">
          <div class="metric-label">Persons Detected</div>
          <div class="metric-value blue">{st.session_state.person_count}</div>
          <div class="metric-sub">in frame</div>
        </div>""", unsafe_allow_html=True)

    with m3:
        vc = st.session_state.violation_count
        vc_color = "red" if vc > 0 else "green"
        st.markdown(f"""
        <div class="metric-card {vc_color}">
          <div class="metric-label">Active Violations</div>
          <div class="metric-value {vc_color}">{vc}</div>
          <div class="metric-sub">current frame</div>
        </div>""", unsafe_allow_html=True)

    with m4:
        fc = st.session_state.frame_count
        st.markdown(f"""
        <div class="metric-card amber">
          <div class="metric-label">Frames Processed</div>
          <div class="metric-value amber">{fc:,}</div>
          <div class="metric-sub">since session start</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Video + Alerts side by side
    vid_col, alert_col = st.columns([3, 1])

    with vid_col:
        frame_placeholder = st.empty()

    with alert_col:
        st.markdown("**🚨 Live Alerts**")
        alert_placeholder = st.empty()

    # Compliance trend
    st.markdown("**📈 Compliance Trend (last 60 s)**")
    chart_placeholder = st.empty()

    # ── Main monitoring loop (demo simulation) ──────────────────────────────
    if st.session_state.monitoring_active:
        detector      = st.session_state.detector
        alert_system  = st.session_state.alert_system
        logger        = st.session_state.logger

        _iter = 0
        while st.session_state.monitoring_active:
            t0 = time.time()

            # Generate / capture frame
            if st.session_state.camera_source == "demo":
                frame, detections = detector.process_demo_frame(_iter)
            else:
                frame, detections = detector.process_camera_frame(
                    st.session_state.camera_source
                )

            st.session_state.frame_count += 1
            _iter += 1

            if frame is not None and _iter % frame_skip == 0:
                # Draw detections
                annotated = detector.draw_detections(frame, detections)

                # Stats
                persons    = detections.get("persons", [])
                violations = detections.get("violations", [])
                compliant  = len(persons) - len(violations)

                st.session_state.person_count    = len(persons)
                st.session_state.violation_count = len(violations)
                rate = (compliant / len(persons) * 100) if persons else 100.0
                st.session_state.compliance_rate = rate
                st.session_state.compliance_history.append(rate)

                # Alerts
                new_alerts = alert_system.evaluate(detections, rate)
                for a in new_alerts:
                    st.session_state.recent_alerts.appendleft(a)
                    logger.log_incident(a, detections)

                # FPS
                elapsed = time.time() - t0
                fps = 1.0 / elapsed if elapsed > 0 else 0
                st.session_state.fps_history.append(fps)

                # Render frame
                frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB",
                                        use_container_width=True,
                                        caption=f"FPS: {fps:.1f} | Frame #{st.session_state.frame_count}")

                # Render alerts panel
                alert_html = ""
                for a in list(st.session_state.recent_alerts)[:8]:
                    cls  = "alert-critical" if a["level"] == "CRITICAL" else \
                           "alert-warning"  if a["level"] == "WARNING"  else "alert-info"
                    icon = "🔴" if a["level"] == "CRITICAL" else \
                           "🟡" if a["level"] == "WARNING"  else "🔵"
                    alert_html += f"""
                    <div class="{cls}">
                      {icon} <b>{a['level']}</b><br>
                      {a['message']}<br>
                      <span style="font-size:0.68rem;opacity:0.7">{a['timestamp']}</span>
                    </div>"""
                alert_placeholder.markdown(alert_html or
                    '<div class="alert-info">✅ No active alerts</div>',
                    unsafe_allow_html=True)

                # Compliance chart
                if len(st.session_state.compliance_history) > 1:
                    hist = list(st.session_state.compliance_history)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=hist,
                        mode="lines",
                        fill="tozeroy",
                        line=dict(color="#00ff88", width=2),
                        fillcolor="rgba(0,255,136,0.08)",
                    ))
                    fig.add_hline(y=compliance_floor, line_dash="dash",
                                  line_color="#ffb800", opacity=0.6,
                                  annotation_text=f"Floor {compliance_floor}%",
                                  annotation_font_color="#ffb800")
                    fig.update_layout(
                        height=180, margin=dict(l=0, r=0, t=10, b=0),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        yaxis=dict(range=[0, 100], color="#6b7280",
                                   gridcolor="#1f2937", ticksuffix="%"),
                        xaxis=dict(color="#6b7280", gridcolor="#1f2937"),
                        showlegend=False,
                    )
                    chart_placeholder.plotly_chart(fig,use_container_width=True,
                                        config={"displayModeBar": False},
                                        key=f"compliance_chart_{st.session_state.frame_count}")

            time.sleep(0.04)   # ~25 fps cap

    else:
        # Placeholder when not monitoring
        frame_placeholder.markdown("""
        <div style="background:#161c28; border:1px solid #1f2937; border-radius:12px;
                    display:flex; align-items:center; justify-content:center;
                    height:360px; flex-direction:column; gap:1rem;">
          <span style="font-size:3rem">📷</span>
          <p style="color:#6b7280; font-family:'JetBrains Mono',monospace; font-size:0.85rem">
            Press <b>▶ START</b> in the sidebar to begin monitoring
          </p>
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 2 – ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
with tab_analytics:
    logger = st.session_state.logger
    if logger is None:
        st.info("Start monitoring to populate analytics.")
    else:
        df = logger.get_incidents_df()

        st.markdown("### 📊 Session Analytics")
        a1, a2, a3, a4 = st.columns(4)

        total_incidents   = len(df)
        critical_count    = len(df[df["level"] == "CRITICAL"]) if not df.empty else 0
        avg_compliance    = df["compliance_rate"].mean() if not df.empty else 100.0
        top_violation     = df["violation_type"].mode()[0] if not df.empty else "—"

        with a1:
            st.markdown(f"""<div class="metric-card red">
              <div class="metric-label">Total Incidents</div>
              <div class="metric-value red">{total_incidents}</div>
            </div>""", unsafe_allow_html=True)
        with a2:
            st.markdown(f"""<div class="metric-card amber">
              <div class="metric-label">Critical Alerts</div>
              <div class="metric-value amber">{critical_count}</div>
            </div>""", unsafe_allow_html=True)
        with a3:
            c2 = "green" if avg_compliance >= 80 else "amber"
            st.markdown(f"""<div class="metric-card {c2}">
              <div class="metric-label">Avg Compliance</div>
              <div class="metric-value {c2}">{avg_compliance:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with a4:
            st.markdown(f"""<div class="metric-card blue">
              <div class="metric-label">Top Violation</div>
              <div class="metric-value blue" style="font-size:1rem; padding-top:0.4rem">{top_violation}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if not df.empty:
            c_left, c_right = st.columns(2)

            with c_left:
                st.markdown("**Violations by Type**")
                vtype = df["violation_type"].value_counts().reset_index()
                vtype.columns = ["type", "count"]
                fig_bar = px.bar(
                    vtype, x="count", y="type", orientation="h",
                    color="count", color_continuous_scale=[[0,"#1f2937"],[1,"#ff3b5c"]],
                    template="plotly_dark",
                )
                fig_bar.update_layout(
                    height=280, margin=dict(l=0, r=0, t=0, b=0),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False, coloraxis_showscale=False,
                    yaxis_title="", xaxis_title="Count",
                )
                st.plotly_chart(fig_bar, use_container_width=True,
                                config={"displayModeBar": False})

            with c_right:
                st.markdown("**Alert Severity Distribution**")
                sev = df["level"].value_counts().reset_index()
                sev.columns = ["level", "count"]
                color_map = {"CRITICAL": "#ff3b5c", "WARNING": "#ffb800", "INFO": "#3b82f6"}
                fig_pie = px.pie(
                    sev, names="level", values="count",
                    color="level", color_discrete_map=color_map,
                    template="plotly_dark", hole=0.5,
                )
                fig_pie.update_layout(
                    height=280, margin=dict(l=0, r=0, t=0, b=0),
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(font=dict(color="#6b7280")),
                )
                st.plotly_chart(fig_pie, use_container_width=True,
                                config={"displayModeBar": False})

            # Timeline
            st.markdown("**Incidents Over Time**")
            df["ts"] = pd.to_datetime(df["timestamp"])
            df_t = df.set_index("ts").resample("30s")["level"].count().reset_index()
            df_t.columns = ["time", "count"]
            fig_line = px.area(df_t, x="time", y="count",
                               template="plotly_dark",
                               color_discrete_sequence=["#3b82f6"])
            fig_line.update_layout(
                height=200, margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="", yaxis_title="Incidents / 30s",
            )
            st.plotly_chart(fig_line, use_container_width=True,
                            config={"displayModeBar": False})
        else:
            st.info("No incidents logged yet in this session.")


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 3 – INCIDENTS
# ─────────────────────────────────────────────────────────────────────────────
with tab_incidents:
    logger = st.session_state.logger
    st.markdown("### 📋 Incident Log")

    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    with col_f1:
        filter_level = st.selectbox("Filter by Level",
                                    ["All", "CRITICAL", "WARNING", "INFO"])
    with col_f2:
        filter_type = st.selectbox("Filter by Violation",
                                   ["All", "no_hard_hat", "no_safety_vest",
                                    "no_gloves", "low_compliance", "multiple_violations"])
    with col_f3:
        if st.button("🗑️ Clear Log", use_container_width=True):
            if logger:
                logger.clear()
            st.rerun()

    if logger:
        df = logger.get_incidents_df()
        if not df.empty:
            if filter_level != "All":
                df = df[df["level"] == filter_level]
            if filter_type != "All":
                df = df[df["violation_type"] == filter_type]

            # Color-coded level column
            def style_level(val):
                colors = {"CRITICAL": "#ff3b5c", "WARNING": "#ffb800", "INFO": "#3b82f6"}
                return f"color: {colors.get(val, '#e8eaf0')}; font-weight: bold"

            styled = df[["timestamp", "level", "violation_type", "persons_detected",
                         "violations_detected", "compliance_rate", "zone", "message"]
                       ].style.map(style_level, subset=["level"])
            st.dataframe(styled, use_container_width=True, height=420)

            # Export
            csv_data = df.to_csv(index=False).encode()
            st.download_button(
                "⬇️ Export CSV",
                data=csv_data,
                file_name=f"safety_incidents_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
        else:
            st.info("No incidents to display.")
    else:
        st.info("Start monitoring to generate incident data.")


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 4 – ZONE OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
with tab_zones:
    st.markdown("### 🗺️ Zone Status Overview")

    zone_data = [
        {"zone": "Zone A – Assembly",  "persons": 4, "violations": 0, "status": "safe",    "compliance": 100},
        {"zone": "Zone B – Welding",   "persons": 2, "violations": 1, "status": "warning", "compliance": 50},
        {"zone": "Zone C – Chemical",  "persons": 3, "violations": 2, "status": "danger",  "compliance": 33},
        {"zone": "Zone D – Loading",   "persons": 0, "violations": 0, "status": "safe",    "compliance": 100},
    ]

    cols = st.columns(2)
    for i, z in enumerate(zone_data):
        badge_cls  = f"zone-{z['status']}"
        icon       = "✅" if z["status"] == "safe" else ("⚠️" if z["status"] == "warning" else "🚨")
        comp_color = "#00ff88" if z["compliance"] >= 80 else ("#ffb800" if z["compliance"] >= 50 else "#ff3b5c")

        with cols[i % 2]:
            st.markdown(f"""
            <div class="metric-card {'green' if z['status']=='safe' else ('amber' if z['status']=='warning' else 'red')}"
                 style="margin-bottom:1rem">
              <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem">
                <b style="font-size:0.95rem">{icon} {z['zone']}</b>
                <span class="zone-badge {badge_cls}">{z['status'].upper()}</span>
              </div>
              <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:0.8rem; text-align:center">
                <div>
                  <div style="font-size:1.4rem; font-weight:700; font-family:'JetBrains Mono',monospace; color:#3b82f6">{z['persons']}</div>
                  <div style="font-size:0.65rem; color:#6b7280; text-transform:uppercase; letter-spacing:0.08em">Persons</div>
                </div>
                <div>
                  <div style="font-size:1.4rem; font-weight:700; font-family:'JetBrains Mono',monospace; color:#ff3b5c">{z['violations']}</div>
                  <div style="font-size:0.65rem; color:#6b7280; text-transform:uppercase; letter-spacing:0.08em">Violations</div>
                </div>
                <div>
                  <div style="font-size:1.4rem; font-weight:700; font-family:'JetBrains Mono',monospace; color:{comp_color}">{z['compliance']}%</div>
                  <div style="font-size:0.65rem; color:#6b7280; text-transform:uppercase; letter-spacing:0.08em">Compliance</div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown("**🔑 PPE Compliance Heatmap by Zone**")
    zones_hm  = ["Zone A", "Zone B", "Zone C", "Zone D"]
    ppe_items = ["Hard Hat", "Safety Vest", "Gloves", "Boots", "Eye Protection"]
    heatmap_data = np.array([
        [100, 100,  50, 100, 100],
        [ 50, 100, 100,  75,  50],
        [ 33,  66,  33,  66,  33],
        [100, 100, 100, 100, 100],
    ])
    fig_hm = go.Figure(go.Heatmap(
        z=heatmap_data,
        x=ppe_items, y=zones_hm,
        colorscale=[[0,"#ff3b5c"],[0.5,"#ffb800"],[1,"#00ff88"]],
        zmin=0, zmax=100,
        text=[[f"{v}%" for v in row] for row in heatmap_data],
        texttemplate="%{text}",
        textfont={"size": 13, "color": "white"},
        showscale=True,
        colorbar=dict(ticksuffix="%", tickfont=dict(color="#6b7280")),
    ))
    fig_hm.update_layout(
        height=240, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#6b7280"),
        xaxis=dict(side="top"),
    )
    st.plotly_chart(fig_hm, use_container_width=True, config={"displayModeBar": False})
'''