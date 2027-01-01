"""Fail-closed calibration helpers shared by the S1 and S2 detectors.

A missing, malformed or mismatched calibration file is never treated as if it had
passed: the detector returns an explicit uncalibrated status and writes no change
classes.  A calibration that ran but missed its false-alarm target is also closed for
detection, while retaining its minimum-detectable-area estimate for reporting.
"""
from __future__ import annotations

import math


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_calibration(cal, expected_members: list[str] | tuple[str, ...] | None = None) -> dict:
    """Validate a null-calibration JSON object.

    Returns a structured result; never raises on malformed input.
    """
    out = {"valid": False, "reason": "", "alpha": None, "null_far": None, "t_hi": None,
           "alpha_met": False}
    if not isinstance(cal, dict) or not cal:
        out["reason"] = "calibration file missing or empty"
        return out
    alpha = cal.get("alpha")
    if not _finite_number(alpha) or not (0 < alpha <= 1):
        out["reason"] = "calibration alpha is missing or invalid"
        return out
    null_far = cal.get("null_far_max_at_t_hi")
    if not _finite_number(null_far) or null_far < 0:
        out["reason"] = "calibration null_far_max_at_t_hi is missing or invalid"
        return out
    t_hi = cal.get("t_hi")
    if not _finite_number(t_hi):
        out["reason"] = "calibration t_hi is missing or invalid"
        return out
    members = cal.get("members")
    if not isinstance(members, list) or len(members) < 3:
        out["reason"] = "calibration must list at least 3 reference members"
        return out
    if expected_members is not None and list(members) != list(expected_members):
        out["reason"] = "calibration members do not match the current reference split"
        return out
    out.update(valid=True, reason="ok", alpha=float(alpha), null_far=float(null_far),
               t_hi=float(t_hi), alpha_met=float(null_far) <= float(alpha))
    return out


def s1_decision(cal, expected_members=None, *, allow_uncalibrated: bool = False,
                no_gate: bool = False) -> dict:
    """Decide whether S1 may issue a change detection."""
    v = validate_calibration(cal, expected_members)
    if not v["valid"]:
        if allow_uncalibrated:
            return {**v, "status": "uncalibrated_allowed", "detection_allowed": True,
                    "gate_threshold": None}
        return {**v, "status": "uncalibrated", "detection_allowed": False,
                "gate_threshold": None}
    gate = max(3.0 * v["null_far"], 5e-4)
    if not v["alpha_met"] and not (allow_uncalibrated or no_gate):
        return {**v, "status": "calibration_target_not_met", "detection_allowed": False,
                "gate_threshold": gate}
    return {**v, "status": "ready", "detection_allowed": True, "gate_threshold": gate}


def validate_s2_calibration(cal, alpha: float, expected_members=None) -> dict:
    """Validate the leave-one-out S2 null object (different shape from the S1 calibration)."""
    out = {"valid": False, "reason": "", "alpha": alpha, "null_far": None, "t_hi": None,
           "alpha_met": False}
    if not _finite_number(alpha) or not (0 < alpha <= 1):
        out["reason"] = "alpha must be in (0, 1]"
        return out
    if not isinstance(cal, dict) or not cal:
        out["reason"] = "S2 null calibration missing or empty"
        return out
    null_far = cal.get("null_far_max_at_t_hi")
    if not _finite_number(null_far) or null_far < 0:
        out["reason"] = "S2 null_far_max_at_t_hi is missing or invalid"
        return out
    t_hi = cal.get("t_hi")
    if not _finite_number(t_hi):
        out["reason"] = "S2 t_hi is missing or invalid"
        return out
    members = cal.get("members")
    if not isinstance(members, list) or len(members) < 3:
        out["reason"] = "S2 calibration must list at least 3 reference members"
        return out
    if expected_members is not None and list(members) != list(expected_members):
        out["reason"] = "S2 calibration members do not match the pre-event dates"
        return out
    out.update(valid=True, reason="ok", null_far=float(null_far), t_hi=float(t_hi),
               alpha_met=float(null_far) <= float(alpha))
    return out


def s2_decision(cal, alpha: float, expected_members=None, *,
                allow_uncalibrated: bool = False) -> dict:
    """Decide whether S2 may contribute classes to fusion."""
    v = validate_s2_calibration(cal, alpha, expected_members)
    if not v["valid"]:
        return {**v, "status": "uncalibrated", "detection_allowed": False,
                "calibrated": False, "gate_threshold": None}
    gate = max(3.0 * v["null_far"], 5e-4)
    target_met = v["alpha_met"]
    if not target_met and not allow_uncalibrated:
        return {**v, "status": "null_not_calibrated", "detection_allowed": False,
                "calibrated": False, "gate_threshold": gate}
    return {**v, "status": "ready", "detection_allowed": True,
            "calibrated": target_met, "gate_threshold": gate}


def s2_status(decision: dict, seed_frac: float, change_any: bool) -> str:
    """Final S2 status; detection can only be emitted when calibrated and gated."""
    if not decision.get("valid"):
        return "uncalibrated"
    if not decision.get("calibrated"):
        return "null_not_calibrated"
    gate = decision.get("gate_threshold")
    if gate is not None and seed_frac < gate:
        return "no_significant_change"
    return "change_detected" if change_any else "no_significant_change"


def s2_fusion_usable(info, raster_exists: bool) -> tuple[bool, str]:
    """Fail-closed decision for whether fusion may read the S2 class raster."""
    if not isinstance(info, dict) or not info:
        return False, "s2_status_missing"
    status = info.get("status")
    if info.get("calibrated") is not True:
        return False, f"s2_not_calibrated:{status}"
    if status not in ("change_detected", "no_significant_change"):
        return False, f"s2_status:{status}"
    if not raster_exists:
        return False, "s2_class_raster_missing"
    return True, "s2_calibrated"
