"""
PPE Detector Module
Wraps YOLOv8 for real-time PPE compliance detection.
Includes a realistic demo simulation when no camera/model is available.
"""
"""
Real PPE Detector — YOLOv8 + OpenCV
Replaces the simulation-only version with genuine neural network inference
and live camera capture.
"""

import cv2
import numpy as np
import time
import math
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union

# ── YOLOv8 via Ultralytics ────────────────────────────────────────────────────
# pip install ultralytics
# This imports the YOLO class which wraps PyTorch model loading,
# preprocessing, inference, and NMS post-processing.
from ultralytics import YOLO


# ── PPE class names (must match your training dataset labels exactly) ─────────
PPE_CLASSES = {
    "Hardhat", "Safety Vest", "Gloves",
    "Boots", "Mask", "Eye Protection",
}
VIOLATION_CLASSES = {
    "NO-Hardhat", "NO-Safety Vest", "NO-Gloves",
    "NO-Boots", "NO-Mask", "NO-Eye Protection",
}
# Roboflow Construction Safety dataset maps:
# 0:Hardhat  1:Mask  2:NO-Hardhat  3:NO-Mask  4:NO-Safety Vest
# 5:Person   6:Safety Cone  7:Safety Vest  8:machinery  9:vehicle


@dataclass
class Detection:
    class_id:     int
    class_name:   str
    confidence:   float
    bbox:         Tuple[int, int, int, int]  # x1,y1,x2,y2
    is_person:    bool = False
    is_ppe:       bool = False
    is_violation: bool = False
    ppe_missing:  List[str] = field(default_factory=list)
    compliant:    bool = True


# ─────────────────────────────────────────────────────────────────────────────
class PPEDetector:
    """
    Real-time PPE detector using YOLOv8 + OpenCV.

    Flow per frame:
        1. cv2.VideoCapture reads a raw BGR frame from webcam / RTSP
        2. Frame is passed directly to YOLO() — Ultralytics handles:
               • letterbox resize to 640×640
               • normalisation (÷255, mean/std)
               • forward pass through YOLOv8 backbone + neck + head
               • Non-Maximum Suppression (NMS) with conf & iou thresholds
        3. Results contain bounding boxes + class ids + confidences
        4. We separate persons, PPE items, violation classes
        5. Each violation is spatially associated with the nearest person
        6. OpenCV draws annotated boxes back onto the original frame
    """

    # BGR colours per detection type
    COLORS = {
        "person":          (200, 200, 200),
        "Hardhat":         (0,   230,  50),
        "Safety Vest":     (0,   200, 255),
        "Gloves":          (180, 100, 255),
        "Boots":           (0,   165, 255),
        "Mask":            (255, 200,   0),
        "Eye Protection":  (50,  150, 255),
        # violations → red
        "NO-Hardhat":      (0,  50, 255),
        "NO-Safety Vest":  (0,  50, 255),
        "NO-Gloves":       (0,  50, 255),
        "NO-Boots":        (0,  50, 255),
        "NO-Mask":         (0,  50, 255),
        "NO-Eye Protection": (0, 50, 255),
    }

    def __init__(
        self,
        model_path: str  = "yolov8n.pt",   # swap for your fine-tuned best.pt
        conf:       float = 0.45,
        iou:        float = 0.45,
        device:     str   = "",             # "" = auto (GPU if available, else CPU)
        frame_size: Tuple[int,int] = (640, 640),
    ):
        self.conf       = conf
        self.iou        = iou
        self.device     = device
        self.frame_size = frame_size

        # ── Load YOLOv8 model ────────────────────────────────────────────────
        # YOLO() accepts:
        #   "yolov8n.pt"  → downloads COCO-pretrained nano model (~6 MB)
        #   "best.pt"     → your custom PPE-trained weights
        print(f"[PPEDetector] Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.model_names = self.model.names   # {0: 'Hardhat', 1: 'Mask', ...}
        print(f"[PPEDetector] Classes: {self.model_names}")

        # ── OpenCV VideoCapture ───────────────────────────────────────────────
        self._cap:    Optional[cv2.VideoCapture] = None
        self._source: Optional[Union[int, str]]  = None

        # File-mode flags (set properly in open())
        self.is_file:       bool  = False   # True when source is an MP4/AVI/etc.
        self.total_frames:  int   = 0       # total frame count (files only)
        self.video_fps:     float = 30.0    # native FPS of the file
        self.finished:      bool  = False   # True when file playback ended

        # FPS tracking
        self._fps_t = time.time()
        self._fps   = 0.0

    # ── Camera management ────────────────────────────────────────────────────
    def open(self, source: Union[int, str] = 0):
        """
        Open a video source.
        source = 0            → default webcam
        source = 1, 2, ...    → other USB cameras
        source = "rtsp://…"   → IP camera RTSP stream
        source = "video.mp4"  → local video file (MP4, AVI, MOV, MKV …)
        """
        if self._cap and self._cap.isOpened():
            self._cap.release()

        self._source  = source
        self.finished = False

        # Detect whether source is a local file path
        self.is_file = isinstance(source, str) and not source.startswith("rtsp")

        self._cap = cv2.VideoCapture(source)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        if self.is_file:
            # File mode: read native properties, don't override resolution.
            # CAP_PROP_FRAME_COUNT  → total frames in file (for progress bar)
            # CAP_PROP_FPS          → encoded frame rate (for pacing)
            self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_fps    = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[PPEDetector] File open: {actual_w}x{actual_h} "
                  f"@ {self.video_fps:.1f}fps | {self.total_frames} frames")
        else:
            # Camera mode: request resolution; driver decides actual FPS.
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
            self._cap.set(cv2.CAP_PROP_FPS,            30)
            # Small buffer = always newest frame, avoids processing stale frames
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.total_frames = 0     # unknown / infinite
            self.video_fps    = 30.0
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_f = self._cap.get(cv2.CAP_PROP_FPS)
            print(f"[PPEDetector] Camera open: {actual_w}x{actual_h} @ {actual_f:.0f}fps")

    def release(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()
        self._cap = None

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read one frame from the source using OpenCV.
        Returns a BGR numpy array (H, W, 3) or None.

        For FILE sources: ret=False means end-of-file, sets self.finished=True.
        For RTSP/webcam:  ret=False means dropped frame, triggers reconnect.
        """
        if self._cap is None or not self._cap.isOpened():
            return None

        ret, frame = self._cap.read()

        if not ret or frame is None:
            if self.is_file:
                self.finished = True
                print("[PPEDetector] Video file finished.")
            else:
                print("[PPEDetector] Frame read failed — reconnecting...")
                self._reconnect()
            return None

        return frame   # shape: (H, W, 3), dtype: uint8, channels: BGR

    def current_frame_number(self) -> int:
        """Return index of the last read frame (files only)."""
        if self._cap:
            return int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        return 0

    def seek(self, frame_number: int):
        """Jump to a specific frame index (files only)."""
        if self.is_file and self._cap:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            self.finished = False

    def progress(self) -> float:
        """Return playback progress 0.0-1.0 (files only)."""
        if self.is_file and self.total_frames > 0:
            return self.current_frame_number() / self.total_frames
        return 0.0

    def _reconnect(self):
        """Auto-reconnect for dropped RTSP/webcam streams (not for files)."""
        if not self.is_file and self._source is not None:
            time.sleep(1)
            self.open(self._source)

    # ── Core inference pipeline ───────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Run full PPE detection on a single BGR frame.

        Inside YOLO.__call__() the following happens automatically:
            1. letterbox(frame, 640) — pad frame to 640×640 keeping aspect ratio
            2. frame / 255.0         — normalise to [0,1]
            3. torch forward pass    — backbone (CSPDarknet) + neck (PANet) + head
            4. decode_predictions()  — convert raw outputs to (x,y,w,h,conf,cls)
            5. non_max_suppression() — remove duplicate boxes
            6. scale_coords()        — map 640×640 boxes back to original resolution

        We get back Results objects with .boxes containing:
            .xyxy   — absolute pixel coords (x1,y1,x2,y2)
            .conf   — confidence score
            .cls    — integer class id
        """
        t0 = time.time()

        # ── Step 1: YOLOv8 inference ─────────────────────────────────────────
        results = self.model(
            frame,
            conf    = self.conf,
            iou     = self.iou,
            device  = self.device,
            verbose = False,   # suppress per-frame console output
        )[0]   # [0] because we pass a single frame, not a batch

        # ── Step 2: Parse detections ─────────────────────────────────────────
        persons    = []
        ppe_items  = []
        violations = []

        for box in results.boxes:
            cls_id   = int(box.cls[0].item())
            cls_name = self.model_names[cls_id]
            conf_val = float(box.conf[0].item())

            # box.xyxy returns a tensor [[x1,y1,x2,y2]] — .tolist()[0] unpacks it
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            bbox = (x1, y1, x2, y2)

            det = Detection(
                class_id   = cls_id,
                class_name = cls_name,
                confidence = conf_val,
                bbox       = bbox,
            )

            if cls_name == "Person" or cls_name == "person":
                det.is_person = True
                persons.append(det)
            elif cls_name in PPE_CLASSES:
                det.is_ppe = True
                ppe_items.append(det)
            elif cls_name in VIOLATION_CLASSES:
                det.is_violation = True
                violations.append(det)
            # (other classes like 'machinery', 'vehicle' are ignored)

        # ── Step 3: Associate violations → nearest person ────────────────────
        # For each violation box, find the person whose bounding box center
        # is closest. Mark that person as non-compliant.
        self._associate(persons, violations)

        # ── Step 4: FPS calculation ──────────────────────────────────────────
        elapsed    = time.time() - t0
        self._fps  = 0.9 * self._fps + 0.1 * (1.0 / max(elapsed, 1e-6))  # EMA

        detections = {
            "persons":    persons,
            "ppe_items":  ppe_items,
            "violations": violations,
            "fps":        self._fps,
        }

        # ── Step 5: Draw annotations with OpenCV ─────────────────────────────
        annotated = self._annotate(frame.copy(), detections)

        return annotated, detections

    @staticmethod
    def _associate(persons: list, violations: list):
        """
        Spatial association: link each violation to the nearest person.

        Uses Euclidean distance between bounding box centres.
        This is a simple heuristic — production systems use IoU-based
        assignment or track IDs from a tracker like ByteTrack.
        """
        for v in violations:
            vx = (v.bbox[0] + v.bbox[2]) / 2
            vy = (v.bbox[1] + v.bbox[3]) / 2
            best, best_d = None, float("inf")
            for p in persons:
                px = (p.bbox[0] + p.bbox[2]) / 2
                py = (p.bbox[1] + p.bbox[3]) / 2
                d  = math.hypot(vx - px, vy - py)
                if d < best_d:
                    best, best_d = p, d
            if best is not None:
                best.compliant   = False
                best.ppe_missing.append(v.class_name)

    # ── OpenCV annotation ────────────────────────────────────────────────────
    def _annotate(self, frame: np.ndarray, detections: dict) -> np.ndarray:
        """
        Draw detections onto the frame using OpenCV drawing primitives.

        OpenCV drawing functions used:
            cv2.rectangle()  — bounding boxes + label backgrounds
            cv2.putText()    — class names, confidence scores
            cv2.line()       — HUD separator line
            cv2.addWeighted()— semi-transparent HUD overlay
        """
        persons    = detections["persons"]
        ppe_items  = detections["ppe_items"]
        violations = detections["violations"]
        fps        = detections.get("fps", 0)
        H, W       = frame.shape[:2]

        # ── Draw PPE items (green boxes) ─────────────────────────────────────
        for item in ppe_items:
            color = self.COLORS.get(item.class_name, (100, 200, 100))
            x1, y1, x2, y2 = item.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            self._label(frame, item.class_name, f"{item.confidence:.0%}",
                        x1, y1, color)

        # ── Draw persons ──────────────────────────────────────────────────────
        for p in persons:
            color  = (0, 220, 80) if p.compliant else (0, 50, 220)
            x1, y1, x2, y2 = p.bbox

            # Bounding box — 2px thick; green = safe, red = violation
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Main label: SAFE or list of missing items
            if p.compliant:
                main_label = "SAFE"
            else:
                short = [m.replace("NO-", "") for m in p.ppe_missing]
                main_label = f"MISSING: {', '.join(short)}"

            self._label(frame, main_label, f"{p.confidence:.0%}",
                        x1, y1, color, bold=True)

        # ── Draw violation boxes (separate red box + label) ───────────────────
        for v in violations:
            x1, y1, x2, y2 = v.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 50, 220), 1)

        # ── HUD overlay (bottom bar) ──────────────────────────────────────────
        frame = self._hud(frame, persons, fps)

        return frame

    @staticmethod
    def _label(
        frame, title: str, sub: str,
        x: int, y: int, color,
        bold: bool = False,
    ):
        """
        Draw a label box above a bounding box using:
            cv2.getTextSize()  → measure text width so box fits exactly
            cv2.rectangle()    → filled background for readability
            cv2.putText()      → white text on coloured background
        """
        font       = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.45
        thickness  = 2 if bold else 1

        (tw, th), baseline = cv2.getTextSize(title, font, font_scale, thickness)
        pad = 4
        # Background rectangle sits just above the bounding box top edge
        bg_y1 = max(0, y - th - 2 * pad)
        bg_y2 = y
        cv2.rectangle(frame, (x, bg_y1), (x + tw + 2 * pad, bg_y2), color, -1)
        # White text on top
        cv2.putText(frame, title,
                    (x + pad, bg_y2 - pad),
                    font, font_scale, (255, 255, 255), thickness,
                    cv2.LINE_AA)
        # Confidence score in small grey text below bbox bottom-left
        cv2.putText(frame, sub,
                    (x + 2, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1,
                    cv2.LINE_AA)

    @staticmethod
    def _hud(frame: np.ndarray, persons: list, fps: float) -> np.ndarray:
        """
        Semi-transparent HUD strip at the bottom of the frame.
        Uses cv2.addWeighted() to blend a filled rectangle over the frame:
            alpha * overlay + (1-alpha) * frame
        """
        H, W   = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, H - 44), (W, H), (10, 12, 18), -1)
        # blend: 0.75 opacity
        frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

        total     = len(persons)
        violators = sum(1 for p in persons if not p.compliant)
        compliant = total - violators
        rate      = (compliant / total * 100) if total else 100.0

        hud_items = [
            (f"FPS: {fps:.1f}",            (150, 150, 150)),
            (f"PERSONS: {total}",           (180, 200, 220)),
            (f"VIOLATIONS: {violators}",    (0, 50, 220) if violators else (0, 200, 80)),
            (f"COMPLIANCE: {rate:.0f}%",    (0, 200, 80) if rate >= 80 else (0, 100, 220)),
        ]
        x = 12
        for text, color in hud_items:
            cv2.putText(frame, text,
                        (x, H - 14),
                        cv2.FONT_HERSHEY_DUPLEX, 0.48, color, 1,
                        cv2.LINE_AA)
            x += 190

        return frame


# ─────────────────────────────────────────────────────────────────────────────
#  Standalone test — run this file directly to see inference on your webcam
#  python detector.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Change "yolov8n.pt" to your custom best.pt for real PPE detection
    source     = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    model_path = sys.argv[2] if len(sys.argv) > 2 else "yolov8n.pt"

    detector = PPEDetector(model_path=model_path, conf=0.45, iou=0.45)
    detector.open(source)

    print("Press Q to quit")
    while True:
        frame = detector.read_frame()
        if frame is None:
            continue

        annotated, dets = detector.process(frame)

        # cv2.imshow() opens a native OS window showing the annotated frame
        cv2.imshow("SafeWatch Pro – PPE Detection", annotated)

        # cv2.waitKey(1) processes GUI events and returns the key pressed
        # ord('q') = 113 — exit on Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    detector.release()
    cv2.destroyAllWindows()



'''
import cv2
import numpy as np
import time
import math
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from config import CONFIG, PPE_CLASSES, VIOLATION_CLASSES


@dataclass
class Detection:
    """Single object detection result."""
    class_id:   int
    class_name: str
    confidence: float
    bbox:       Tuple[int, int, int, int]   # x1, y1, x2, y2
    is_person:  bool = False
    is_ppe:     bool = False
    is_violation: bool = False
    ppe_missing: List[str] = field(default_factory=list)
    compliant:  bool = True


class PPEDetector:
    """
    YOLOv8-based PPE detector.

    In production  : loads a fine-tuned YOLOv8 model (e.g., from Roboflow
                     Construction-Safety dataset).
    In demo mode   : generates realistic synthetic detections for UI testing
                     without requiring GPU / model weights.
    """

    # Colour palette per class (BGR)
    COLORS = {
        "person":          (200, 200, 200),
        "hard_hat":        (0,   230,  50),
        "safety_vest":     (0,   200, 255),
        "safety_gloves":   (180, 100, 255),
        "safety_boots":    (0,   165, 255),
        "face_mask":       (255, 200,   0),
        "eye_protection":  (50,  150, 255),
        "no_hard_hat":     (0,    50, 255),
        "no_safety_vest":  (0,    50, 255),
        "no_gloves":       (0,    50, 255),
        "no_boots":        (0,    50, 255),
        "no_face_mask":    (0,    50, 255),
        "no_eye_prot":     (0,    50, 255),
    }

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf: float = 0.45,
        iou:  float = 0.45,
        required_ppe: Optional[Dict[str, bool]] = None,
    ):
        self.conf         = conf
        self.iou          = iou
        self.required_ppe = required_ppe or CONFIG["DEFAULT_REQUIRED_PPE"]
        self.model        = None
        self._cap         = None   # OpenCV VideoCapture
        self._demo_state  = {"t": 0.0}

        if model_path:
            self._load_model(model_path)

    # ── Model loading ────────────────────────────────────────────────────────
    def _load_model(self, path: str):
        try:
            from ultralytics import YOLO
            self.model = YOLO(path)
            print(f"[PPEDetector] Model loaded from {path}")
        except Exception as e:
            print(f"[PPEDetector] Could not load model: {e}. Using demo mode.")

    # ── Camera capture ───────────────────────────────────────────────────────
    def _ensure_capture(self, source: Union[int, str]) -> bool:
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(source)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["FRAME_WIDTH"])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["FRAME_HEIGHT"])
            self._cap.set(cv2.CAP_PROP_FPS,           CONFIG["TARGET_FPS"])
        return self._cap.isOpened()

    def release(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()
        self._cap = None

    # ── Real camera processing ───────────────────────────────────────────────
    def process_camera_frame(self, source: Union[int, str]) -> Tuple[Optional[np.ndarray], dict]:
        if not self._ensure_capture(source):
            return None, {}

        ret, frame = self._cap.read()
        if not ret:
            return None, {}

        return frame, self._infer(frame)

    def _infer(self, frame: np.ndarray) -> dict:
        """Run YOLOv8 inference (production path)."""
        if self.model is None:
            return {}

        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)[0]
        persons    = []
        ppe_items  = []
        violations = []

        for box in results.boxes:
            cls_id   = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bbox = (x1, y1, x2, y2)

            det = Detection(cls_id, cls_name, conf_val, bbox)

            if cls_name == "person":
                det.is_person = True
                persons.append(det)
            elif cls_name in PPE_CLASSES:
                det.is_ppe = True
                ppe_items.append(det)
            elif cls_name in VIOLATION_CLASSES:
                det.is_violation = True
                violations.append(det)

        # Associate violations with nearest person
        self._associate_violations(persons, violations)

        return {
            "persons":    persons,
            "ppe_items":  ppe_items,
            "violations": violations,
        }

    @staticmethod
    def _associate_violations(persons: list, violations: list):
        """Link each violation detection to the spatially closest person."""
        for v in violations:
            vx, vy = (v.bbox[0] + v.bbox[2]) / 2, (v.bbox[1] + v.bbox[3]) / 2
            best, best_d = None, float("inf")
            for p in persons:
                px = (p.bbox[0] + p.bbox[2]) / 2
                py = (p.bbox[1] + p.bbox[3]) / 2
                d  = math.hypot(vx - px, vy - py)
                if d < best_d:
                    best, best_d = p, d
            if best:
                best.compliant = False
                best.ppe_missing.append(v.class_name)

    # ── Demo mode ────────────────────────────────────────────────────────────
    def process_demo_frame(self, frame_idx: int) -> Tuple[np.ndarray, dict]:
        """
        Generate a synthetic industrial scene with animated workers and PPE
        state changes — no camera required.
        """
        t = frame_idx * 0.04          # simulated time in seconds
        W, H = CONFIG["FRAME_WIDTH"], CONFIG["FRAME_HEIGHT"]
        frame = self._draw_industrial_bg(W, H, t)

        # 3 synthetic workers with varying PPE compliance
        workers = self._gen_workers(t, W, H)

        persons    = []
        violations = []

        for w in workers:
            det = Detection(
                class_id   = 0,
                class_name = "person",
                confidence = 0.92,
                bbox       = w["bbox"],
                is_person  = True,
            )
            if not w["compliant"]:
                det.compliant    = False
                det.ppe_missing  = w["missing"]
                violations_for_w = []
                for m in w["missing"]:
                    vdet = Detection(
                        class_id     = 99,
                        class_name   = m,
                        confidence   = 0.85,
                        bbox         = w["bbox"],
                        is_violation = True,
                    )
                    violations_for_w.append(vdet)
                violations.extend(violations_for_w)
            persons.append(det)

        return frame, {"persons": persons, "violations": violations, "ppe_items": []}

    @staticmethod
    def _draw_industrial_bg(W: int, H: int, t: float) -> np.ndarray:
        """Paint a simple industrial floor scene."""
        frame = np.zeros((H, W, 3), dtype=np.uint8)

        # Background gradient
        for y in range(H):
            intensity = int(20 + 15 * y / H)
            frame[y, :] = (intensity, intensity + 5, intensity + 8)

        # Floor line
        cv2.line(frame, (0, int(H * 0.72)), (W, int(H * 0.72)), (50, 55, 60), 2)

        # Conveyor belt (animated)
        belt_y1, belt_y2 = int(H * 0.75), int(H * 0.82)
        cv2.rectangle(frame, (50, belt_y1), (W - 50, belt_y2), (35, 40, 45), -1)
        belt_offset = int(t * 60) % 40
        for x in range(50 + belt_offset, W - 50, 40):
            cv2.line(frame, (x, belt_y1), (x, belt_y2), (55, 60, 65), 1)

        # Machinery silhouette (left)
        cv2.rectangle(frame, (0, int(H * 0.35)), (80, int(H * 0.72)), (30, 35, 40), -1)
        cv2.rectangle(frame, (15, int(H * 0.25)), (65, int(H * 0.35)), (40, 45, 50), -1)

        # Machinery silhouette (right)
        cv2.rectangle(frame, (W - 80, int(H * 0.3)), (W, int(H * 0.72)), (30, 35, 40), -1)

        # Warning stripes on floor
        for i in range(8):
            x = 100 + i * 30
            stripe_color = (0, 80, 140) if i % 2 == 0 else (0, 60, 110)
            cv2.rectangle(frame, (x, int(H * 0.72)), (x + 15, int(H * 0.73)), stripe_color, -1)

        # Timestamp overlay
        ts = time.strftime("%H:%M:%S")
        cv2.putText(frame, f"DEMO FEED  {ts}", (10, 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (80, 200, 80), 1)

        return frame

    @staticmethod
    def _gen_workers(t: float, W: int, H: int) -> list:
        """
        Three workers with animated positions and time-varying PPE compliance.
        Worker B loses his hard hat after 5 seconds; Worker C is always non-compliant.
        """
        base_y = int(H * 0.55)

        # Worker A – fully compliant, walks slowly
        ax = int(W * 0.22 + 20 * math.sin(t * 0.4))
        wa = {
            "bbox":      (ax - 25, base_y - 80, ax + 25, base_y + 10),
            "compliant": True,
            "missing":   [],
        }

        # Worker B – loses hard hat at t=5, regains at t=15 (cycle 15 s)
        bx = int(W * 0.50 + 15 * math.sin(t * 0.6 + 1))
        b_missing = ["no_hard_hat"] if (t % 15) > 5 else []
        wb = {
            "bbox":      (bx - 25, base_y - 80, bx + 25, base_y + 10),
            "compliant": len(b_missing) == 0,
            "missing":   b_missing,
        }

        # Worker C – always missing vest + hard hat
        cx = int(W * 0.75 + 10 * math.sin(t * 0.3 + 2))
        wc = {
            "bbox":      (cx - 25, base_y - 80, cx + 25, base_y + 10),
            "compliant": False,
            "missing":   ["no_hard_hat", "no_safety_vest"],
        }

        return [wa, wb, wc]

    # ── Annotation ───────────────────────────────────────────────────────────
    def draw_detections(self, frame: np.ndarray, detections: dict) -> np.ndarray:
        """Overlay bounding boxes, labels, and compliance status on frame."""
        out = frame.copy()
        persons    = detections.get("persons", [])
        violations = detections.get("violations", [])

        # Draw persons
        for p in persons:
            color  = (0, 200, 80) if p.compliant else (0, 50, 220)
            x1, y1, x2, y2 = p.bbox

            # Draw worker silhouette (head + body)
            cx = (x1 + x2) // 2
            cy_head = y1 + 15
            # Head
            cv2.circle(out, (cx, cy_head), 14, color, 2)
            # Body
            cv2.rectangle(out, (cx - 18, cy_head + 14), (cx + 18, y2 - 5), color, 2)

            # Hard hat icon
            if "no_hard_hat" not in p.ppe_missing:
                cv2.ellipse(out, (cx, cy_head - 14), (16, 6), 0, 180, 360,
                            (0, 220, 80), -1)

            # Vest stripe
            if "no_safety_vest" not in p.ppe_missing:
                cv2.rectangle(out, (cx - 18, cy_head + 20), (cx + 18, cy_head + 35),
                              (0, 200, 240), -1)

            # Bounding box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            # Label
            label = "COMPLIANT" if p.compliant else f"VIOLATION: {', '.join(p.ppe_missing)}"
            font_scale = 0.45
            thickness  = 1
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX,
                                           font_scale, thickness)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            cv2.putText(out, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), thickness)

            # Confidence
            cv2.putText(out, f"{p.confidence:.0%}", (x1, y2 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

        # HUD overlay
        out = self._draw_hud(out, persons)
        return out

    @staticmethod
    def _draw_hud(frame: np.ndarray, persons: list) -> np.ndarray:
        """Draw heads-up display with summary stats."""
        H, W = frame.shape[:2]
        total      = len(persons)
        violators  = sum(1 for p in persons if not p.compliant)
        compliant  = total - violators
        rate       = (compliant / total * 100) if total else 100.0

        # Semi-transparent HUD panel (bottom)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, H - 40), (W, H), (10, 12, 18), -1)
        frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

        hud = [
            f"PERSONS: {total}",
            f"COMPLIANT: {compliant}",
            f"VIOLATIONS: {violators}",
            f"COMPLIANCE: {rate:.0f}%",
        ]
        x = 12
        for item in hud:
            color = (0, 220, 80) if "COMPLIANCE" not in item or rate >= 80 \
                    else (0, 180, 240) if "PERSONS" in item \
                    else (0, 50, 220) if violators > 0 and "VIOLATIONS" in item \
                    else (200, 200, 200)
            cv2.putText(frame, item, (x, H - 14),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, color, 1)
            x += 180

        return frame
'''