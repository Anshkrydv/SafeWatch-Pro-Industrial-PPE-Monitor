"""
Configuration Module
Central place for all tunable system parameters.
Override via environment variables where noted.
"""

import os

CONFIG = {
    # ── Video ──────────────────────────────────────────────────────────────
    "FRAME_WIDTH":      int(os.getenv("SW_FRAME_WIDTH",  "800")),
    "FRAME_HEIGHT":     int(os.getenv("SW_FRAME_HEIGHT", "480")),
    "TARGET_FPS":       int(os.getenv("SW_TARGET_FPS",   "25")),

    # ── Detection defaults ──────────────────────────────────────────────────
    "DEFAULT_CONF_THRESHOLD": 0.45,
    "DEFAULT_IOU_THRESHOLD":  0.45,
    "DEFAULT_REQUIRED_PPE": {
        "hard_hat":       True,
        "safety_vest":    True,
        "safety_gloves":  False,
        "safety_boots":   False,
        "face_mask":      False,
        "eye_protection": False,
    },

    # ── Alert system ────────────────────────────────────────────────────────
    "DEFAULT_VIOLATION_THRESHOLD": 3,
    "DEFAULT_COMPLIANCE_FLOOR":    80.0,
    "ALERT_COOLDOWN_SEC":          5.0,

    # ── Persistence ─────────────────────────────────────────────────────────
    "DB_PATH":                    os.getenv("SW_DB_PATH", "data/incidents.db"),
    "INCIDENT_RETENTION_HOURS":   int(os.getenv("SW_RETENTION_HOURS", "72")),

    # ── Model ───────────────────────────────────────────────────────────────
    # Point to a fine-tuned YOLOv8 weights file.
    # Use "yolov8n.pt" for baseline COCO model (no PPE classes).
    # Recommended: train on Roboflow "Construction Safety" dataset.
    "MODEL_PATH": os.getenv("SW_MODEL_PATH", None),

    # ── Zones ───────────────────────────────────────────────────────────────
    "ZONE_DEFINITIONS": {
        "Zone A – Assembly": {
            "roi": (0.0, 0.0, 0.5, 1.0),   # (x1%, y1%, x2%, y2%) of frame
            "required_ppe": ["hard_hat", "safety_vest"],
            "max_occupancy": 10,
        },
        "Zone B – Welding": {
            "roi": (0.5, 0.0, 1.0, 1.0),
            "required_ppe": ["hard_hat", "safety_vest", "face_mask", "eye_protection"],
            "max_occupancy": 4,
        },
        "Zone C – Chemical": {
            "roi": (0.25, 0.3, 0.75, 1.0),
            "required_ppe": ["hard_hat", "safety_vest", "safety_gloves", "face_mask"],
            "max_occupancy": 2,
        },
        "Zone D – Loading": {
            "roi": (0.0, 0.5, 1.0, 1.0),
            "required_ppe": ["hard_hat", "safety_vest", "safety_boots"],
            "max_occupancy": 6,
        },
    },
}

# ── Class lists ────────────────────────────────────────────────────────────────
# These match the label names in the recommended Roboflow dataset.
PPE_CLASSES = [
    "hard_hat",
    "safety_vest",
    "safety_gloves",
    "safety_boots",
    "face_mask",
    "eye_protection",
]

VIOLATION_CLASSES = [
    "no_hard_hat",
    "no_safety_vest",
    "no_gloves",
    "no_boots",
    "no_face_mask",
    "no_eye_prot",
]

ALL_CLASSES = ["person"] + PPE_CLASSES + VIOLATION_CLASSES
