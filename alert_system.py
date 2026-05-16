"""
Alert System Module
Generates, de-duplicates, and escalates safety alerts based on detection results.
"""

import time
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional
from collections import defaultdict, deque
from config import CONFIG


class AlertLevel(str, Enum):
    INFO     = "INFO"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


# Alert message templates
_TEMPLATES = {
    "no_hard_hat":          ("Worker detected without hard hat in active zone.",       AlertLevel.CRITICAL),
    "no_safety_vest":       ("Worker detected without high-visibility safety vest.",   AlertLevel.CRITICAL),
    "no_gloves":            ("Worker operating without required safety gloves.",        AlertLevel.WARNING),
    "no_boots":             ("Worker without safety boots in hazard zone.",            AlertLevel.WARNING),
    "no_face_mask":         ("Worker not wearing required respiratory protection.",    AlertLevel.WARNING),
    "no_eye_prot":          ("Worker without eye protection near machinery.",          AlertLevel.WARNING),
    "low_compliance":       ("Site compliance rate dropped below acceptable threshold.", AlertLevel.CRITICAL),
    "multiple_violations":  ("Multiple simultaneous PPE violations detected.",         AlertLevel.CRITICAL),
    "zone_cleared":         ("Monitored zone now fully compliant.",                    AlertLevel.INFO),
    "high_occupancy":       ("Unusually high number of workers in zone.",              AlertLevel.INFO),
}


def _make_alert(
    violation_type: str,
    level: AlertLevel,
    message: str,
    extra: Optional[dict] = None,
) -> dict:
    return {
        "id":             f"{violation_type}_{int(time.time() * 1000)}",
        "level":          level.value,
        "violation_type": violation_type,
        "message":        message,
        "timestamp":      datetime.now().strftime("%H:%M:%S"),
        "acknowledged":   False,
        **(extra or {}),
    }


class AlertSystem:
    """
    Evaluates detection results and emits alerts with:
    - Severity tiering (INFO / WARNING / CRITICAL)
    - Cooldown de-duplication (prevents alert storms)
    - Escalation (repeated violations raise severity)
    - Compliance floor monitoring
    """

    def __init__(
        self,
        violation_threshold: int = 3,
        compliance_floor: float  = 80.0,
        cooldown_sec: float      = 5.0,
    ):
        self.violation_threshold = violation_threshold
        self.compliance_floor    = compliance_floor
        self.cooldown_sec        = cooldown_sec

        # Track consecutive violation counts per type
        self._consec: Dict[str, int]   = defaultdict(int)
        # Last alert timestamp per type for cooldown
        self._last_alert: Dict[str, float] = defaultdict(float)
        # Recent compliance for trend detection
        self._compliance_hist: deque  = deque(maxlen=20)
        # All-time alert log (for stats)
        self.alert_log: List[dict]     = []

    def evaluate(self, detections: dict, compliance_rate: float) -> List[dict]:
        """
        Evaluate a single frame's detections and return any new alerts.

        Args:
            detections:      Output from PPEDetector (persons / violations lists)
            compliance_rate: Current frame compliance rate (0–100)

        Returns:
            List of alert dicts (may be empty)
        """
        new_alerts: List[dict] = []
        now = time.time()

        persons    = detections.get("persons",    [])
        violations = detections.get("violations", [])

        # ── Per-person violation alerts ──────────────────────────────────────
        seen_types: set = set()
        for v in violations:
            vtype = v.class_name
            seen_types.add(vtype)
            self._consec[vtype] += 1

            # Cooldown check
            if now - self._last_alert[vtype] < self.cooldown_sec:
                continue

            template_msg, base_level = _TEMPLATES.get(vtype, (
                f"PPE violation detected: {vtype}", AlertLevel.WARNING
            ))

            # Escalate if recurring
            consec = self._consec[vtype]
            if consec >= self.violation_threshold * 3:
                level = AlertLevel.CRITICAL
                msg   = f"[ESCALATED x{consec}] {template_msg}"
            elif consec >= self.violation_threshold:
                level = AlertLevel.WARNING
                msg   = f"[REPEATED x{consec}] {template_msg}"
            else:
                level = base_level
                msg   = template_msg

            alert = _make_alert(vtype, level, msg, {
                "consecutive_count": consec,
                "persons_in_frame":  len(persons),
            })
            new_alerts.append(alert)
            self._last_alert[vtype] = now

        # Reset counters for types NOT seen this frame
        for vtype in list(self._consec.keys()):
            if vtype not in seen_types:
                self._consec[vtype] = max(0, self._consec[vtype] - 1)

        # ── Multiple simultaneous violations ─────────────────────────────────
        if len(seen_types) >= 3 and now - self._last_alert["multiple_violations"] > self.cooldown_sec * 2:
            alert = _make_alert(
                "multiple_violations",
                AlertLevel.CRITICAL,
                f"Multiple simultaneous PPE violations detected ({len(seen_types)} types across {len(persons)} workers).",
                {"violation_types": list(seen_types)},
            )
            new_alerts.append(alert)
            self._last_alert["multiple_violations"] = now

        # ── Compliance floor breach ───────────────────────────────────────────
        self._compliance_hist.append(compliance_rate)
        if (compliance_rate < self.compliance_floor
                and now - self._last_alert["low_compliance"] > self.cooldown_sec * 3):
            trend = "falling" if len(self._compliance_hist) >= 5 and \
                    self._compliance_hist[-1] < self._compliance_hist[-5] else "stable"
            alert = _make_alert(
                "low_compliance",
                AlertLevel.CRITICAL,
                (f"Compliance rate {compliance_rate:.0f}% is below the {self.compliance_floor:.0f}% "
                 f"floor. Trend: {trend}."),
                {"compliance_rate": compliance_rate, "trend": trend},
            )
            new_alerts.append(alert)
            self._last_alert["low_compliance"] = now

        # ── Zone cleared (all compliant) ─────────────────────────────────────
        if (persons and not violations
                and now - self._last_alert["zone_cleared"] > 30):
            alert = _make_alert(
                "zone_cleared",
                AlertLevel.INFO,
                f"Zone is now fully compliant. {len(persons)} worker(s) correctly equipped.",
            )
            new_alerts.append(alert)
            self._last_alert["zone_cleared"] = now

        # ── Log all new alerts ────────────────────────────────────────────────
        self.alert_log.extend(new_alerts)

        return new_alerts

    def acknowledge(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged by operator."""
        for a in self.alert_log:
            if a["id"] == alert_id:
                a["acknowledged"] = True
                return True
        return False

    def get_summary(self) -> dict:
        """Return summary statistics for the session."""
        total     = len(self.alert_log)
        by_level  = defaultdict(int)
        by_type   = defaultdict(int)
        for a in self.alert_log:
            by_level[a["level"]]          += 1
            by_type[a["violation_type"]]  += 1
        return {
            "total_alerts":       total,
            "by_level":           dict(by_level),
            "by_violation_type":  dict(by_type),
            "unacknowledged":     sum(1 for a in self.alert_log if not a["acknowledged"]),
        }

    def clear(self):
        """Reset state (new session)."""
        self._consec.clear()
        self._last_alert.clear()
        self._compliance_hist.clear()
        self.alert_log.clear()
