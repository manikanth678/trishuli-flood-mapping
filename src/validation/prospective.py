#!/usr/bin/env python3
"""Prospective evaluation protocol: freeze, verify and fail-closed scoring.

The Trishuli case study has no independent flood-extent ground truth, so its
detector cannot be prospectively validated on the event itself.  This module
provides the infrastructure for a *future* honest prospective test on a new,
independent labelled dataset:

  1. write a protocol JSON (pre-registration: target, label source, primary metric,
     chance baseline, minimum effect, bootstrap settings, exclusions, policies);
  2. freeze it to a write-once envelope containing its SHA-256 hash;
  3. collect independent unit-level labels/predictions bound to that exact hash;
  4. evaluate once with the pre-specified cluster bootstrap and decision rule.

Any missing field, hash mismatch, reported deviation, insufficient sample, changed
protocol or undefined metric produces status="invalid" and *no* success verdict.
The module never fetches data or labels and never tunes anything on the labels.

CLI:
    python -m src.validation.prospective freeze --protocol protocol.json --out frozen.json
    python -m src.validation.prospective verify --frozen frozen.json
    python -m src.validation.prospective evaluate --frozen frozen.json --observations obs.json --out result.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

from src.safety import atomic_write_json

PROTOCOL_VERSION = "1.0"
CANONICALIZATION = "json-sorted-keys-compact-utf8"
SUPPORTED_METRICS = ("recall", "precision", "f1", "iou")
SUPPORTED_UNITS = ("pixel_sample", "polygon", "chip", "event", "settlement", "unit")

DEFAULT_PROTOCOL: dict[str, Any] = {
    "protocol_version": PROTOCOL_VERSION,
    "study_id": "TEMPLATE-not-yet-frozen",
    "frozen_before_label_access": True,
    "target": {
        "name": "Template target (replace before freezing)",
        "region": "Unspecified region",
        "event_date": "2026-08-26",
        "bbox_wgs84": [84.95, 27.80, 85.55, 28.35],
        "sensor": "Sentinel-1",
        "label_definition": "Independent flood-extent labels not used to build or tune the detector",
    },
    "label_source": {
        "name": "To be named independent label provider",
        "independent_of_detector": True,
        "license": "To be recorded before freezing",
    },
    "primary_metric": "iou",
    "unit_of_analysis": "pixel_sample",
    "decision_rule": {
        "chance_baseline": 0.10,
        "minimum_effect": 0.05,
        "confidence_level": 0.95,
    },
    "bootstrap": {
        "resamples": 2000,
        "seed": 20270101,
        "cluster_field": "cluster",
        "min_units": 100,
        "min_clusters": 10,
    },
    "exclusions": ["Units outside the frozen target bbox or with missing labels"],
    "missing_data_policy": "Exclude units listed under exclusions before freezing; no post-hoc imputation",
    "deviations_policy": "Any reported deviation invalidates the evaluation; no success verdict is issued",
    "stopping_rule": "One evaluation on the frozen label set; no tuning after labels are opened",
    "negative_results_reporting": "Report not_supported and inconclusive outcomes with the same detail as supported outcomes",
    "code_reference": "base commit 9cc84a72ee0f7a07b699fe742f7f3184514f3c25 (pre-review working tree)",
    "data_reference": "To be recorded when an independent labelled dataset is obtained",
    "notes": [],
}

_TOP_KEYS = set(DEFAULT_PROTOCOL)
_TARGET_KEYS = {"name", "region", "event_date", "bbox_wgs84", "sensor", "label_definition"}
_LABEL_KEYS = {"name", "independent_of_detector", "license"}
_RULE_KEYS = {"chance_baseline", "minimum_effect", "confidence_level"}
_BOOT_KEYS = {"resamples", "seed", "cluster_field", "min_units", "min_clusters"}
_OBS_KEYS = {"study_id", "protocol_sha256", "collected_after_freeze", "units", "deviations"}
_UNIT_KEYS = {"unit_id", "cluster", "label", "prediction"}


class ProspectiveError(ValueError):
    """Raised by load/freeze helpers when a protocol cannot be trusted."""


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def protocol_sha256(protocol: dict) -> str:
    return hashlib.sha256(canonical_json(protocol).encode("utf-8")).hexdigest()


def example_protocol() -> dict:
    """Return a fresh copy of the documented template protocol."""
    return copy.deepcopy(DEFAULT_PROTOCOL)


def validate_protocol(protocol: Any) -> dict:
    """Validate a protocol object without raising. Returns {'valid', 'errors'}."""
    errors: list[str] = []
    if not isinstance(protocol, dict):
        return {"valid": False, "errors": ["protocol must be a JSON object"]}
    missing = sorted(_TOP_KEYS - set(protocol))
    unknown = sorted(set(protocol) - _TOP_KEYS)
    if missing:
        errors.append(f"missing top-level fields: {missing}")
    if unknown:
        errors.append(f"unknown top-level fields: {unknown}")

    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        errors.append(f"protocol_version must be {PROTOCOL_VERSION!r}")
    if not _nonempty_str(protocol.get("study_id")):
        errors.append("study_id must be a non-empty string")
    if protocol.get("frozen_before_label_access") is not True:
        errors.append("frozen_before_label_access must be true (boolean)")
    if protocol.get("primary_metric") not in SUPPORTED_METRICS:
        errors.append(f"primary_metric must be one of {list(SUPPORTED_METRICS)}")
    if protocol.get("unit_of_analysis") not in SUPPORTED_UNITS:
        errors.append(f"unit_of_analysis must be one of {list(SUPPORTED_UNITS)}")

    target = protocol.get("target")
    if not isinstance(target, dict):
        errors.append("target must be an object")
    else:
        if set(target) != _TARGET_KEYS:
            errors.append(f"target must have exactly keys {sorted(_TARGET_KEYS)}")
        for k in ("name", "region", "sensor", "label_definition"):
            if not _nonempty_str(target.get(k)):
                errors.append(f"target.{k} must be a non-empty string")
        try:
            date.fromisoformat(str(target.get("event_date")))
        except ValueError:
            errors.append("target.event_date must be an ISO date YYYY-MM-DD")
        bbox = target.get("bbox_wgs84")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(_is_number(x) for x in bbox)):
            errors.append("target.bbox_wgs84 must be [west, south, east, north] numbers")
        else:
            w, s, e, n = (float(x) for x in bbox)
            if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
                errors.append("target.bbox_wgs84 must satisfy -180<=w<e<=180 and -90<=s<n<=90")

    label_source = protocol.get("label_source")
    if not isinstance(label_source, dict):
        errors.append("label_source must be an object")
    else:
        if set(label_source) != _LABEL_KEYS:
            errors.append(f"label_source must have exactly keys {sorted(_LABEL_KEYS)}")
        for k in ("name", "license"):
            if not _nonempty_str(label_source.get(k)):
                errors.append(f"label_source.{k} must be a non-empty string")
        if label_source.get("independent_of_detector") is not True:
            errors.append("label_source.independent_of_detector must be true (boolean)")

    rule = protocol.get("decision_rule")
    if not isinstance(rule, dict):
        errors.append("decision_rule must be an object")
    else:
        if set(rule) != _RULE_KEYS:
            errors.append(f"decision_rule must have exactly keys {sorted(_RULE_KEYS)}")
        chance = rule.get("chance_baseline")
        if not _is_number(chance) or not (0.0 <= float(chance) <= 1.0):
            errors.append("decision_rule.chance_baseline must be a number in [0, 1]")
        effect = rule.get("minimum_effect")
        if not _is_number(effect) or not (0.0 <= float(effect) <= 1.0):
            errors.append("decision_rule.minimum_effect must be a number in [0, 1]")
        conf = rule.get("confidence_level")
        if not _is_number(conf) or not (0.50 <= float(conf) < 1.0):
            errors.append("decision_rule.confidence_level must be in [0.50, 1.0)")

    boot = protocol.get("bootstrap")
    if not isinstance(boot, dict):
        errors.append("bootstrap must be an object")
    else:
        if set(boot) != _BOOT_KEYS:
            errors.append(f"bootstrap must have exactly keys {sorted(_BOOT_KEYS)}")
        if not _is_int(boot.get("resamples")) or not (200 <= boot["resamples"] <= 100000):
            errors.append("bootstrap.resamples must be an integer in [200, 100000]")
        if not _is_int(boot.get("seed")) or boot["seed"] < 0:
            errors.append("bootstrap.seed must be a non-negative integer")
        if boot.get("cluster_field") != "cluster":
            errors.append("bootstrap.cluster_field must be 'cluster'")
        if not _is_int(boot.get("min_units")) or boot["min_units"] < 2:
            errors.append("bootstrap.min_units must be an integer >= 2")
        if not _is_int(boot.get("min_clusters")) or boot["min_clusters"] < 2:
            errors.append("bootstrap.min_clusters must be an integer >= 2")
        if _is_int(boot.get("min_units")) and _is_int(boot.get("min_clusters")) \
                and boot["min_units"] < boot["min_clusters"]:
            errors.append("bootstrap.min_units must be >= bootstrap.min_clusters")

    exclusions = protocol.get("exclusions")
    if not (isinstance(exclusions, list) and all(_nonempty_str(x) for x in exclusions)):
        errors.append("exclusions must be a list of non-empty strings")
    for k in ("missing_data_policy", "deviations_policy", "stopping_rule",
              "negative_results_reporting", "code_reference", "data_reference"):
        if not _nonempty_str(protocol.get(k)):
            errors.append(f"{k} must be a non-empty string")
    notes = protocol.get("notes", [])
    if not (isinstance(notes, list) and all(_nonempty_str(x) for x in notes)):
        errors.append("notes must be a list of non-empty strings")
    return {"valid": not errors, "errors": errors}


def _require_valid_protocol(protocol: Any) -> dict:
    v = validate_protocol(protocol)
    if not v["valid"]:
        raise ProspectiveError("invalid protocol: " + "; ".join(v["errors"]))
    return protocol


def freeze_protocol(protocol: dict, path: str | Path) -> dict:
    """Validate and write a write-once frozen protocol envelope atomically."""
    _require_valid_protocol(protocol)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen protocol: {path}")
    envelope = {
        "frozen": True,
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_sha256(protocol),
        "canonicalization": CANONICALIZATION,
        "protocol": copy.deepcopy(protocol),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, envelope)
    return envelope


def _check_envelope(envelope: Any) -> tuple[dict | None, list[str]]:
    errors: list[str] = []
    if not isinstance(envelope, dict):
        return None, ["frozen protocol file must contain a JSON object"]
    if envelope.get("frozen") is not True:
        errors.append("not a frozen protocol envelope (frozen must be true)")
    if envelope.get("canonicalization") != CANONICALIZATION:
        errors.append(f"canonicalization must be {CANONICALIZATION!r}")
    protocol = envelope.get("protocol")
    v = validate_protocol(protocol)
    errors.extend(v["errors"])
    if v["valid"]:
        h = protocol_sha256(protocol)
        if envelope.get("protocol_sha256") != h:
            errors.append("protocol SHA-256 does not match the stored protocol (tampered or changed)")
        if envelope.get("protocol_version") != protocol["protocol_version"]:
            errors.append("envelope protocol_version does not match the protocol")
    return (protocol if v["valid"] else None), errors


def load_frozen_protocol(path: str | Path) -> dict:
    """Load a frozen envelope, failing closed on tampering or schema errors."""
    path = Path(path)
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ProspectiveError(f"cannot read frozen protocol: {e}") from e
    _, errors = _check_envelope(envelope)
    if errors:
        raise ProspectiveError("; ".join(errors))
    return envelope


def verify_frozen_protocol(path: str | Path) -> dict:
    """Non-raising verification result for CLI/doctor use."""
    try:
        envelope = load_frozen_protocol(path)
    except ProspectiveError as e:
        return {"valid": False, "errors": [str(e)], "protocol_sha256": None}
    return {"valid": True, "errors": [], "protocol_sha256": envelope["protocol_sha256"],
            "study_id": envelope["protocol"]["study_id"],
            "protocol_version": envelope["protocol_version"]}


def validate_observations(protocol: dict, frozen_sha: str, observations: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(observations, dict):
        return ["observations must be a JSON object"]
    missing = sorted(_OBS_KEYS - set(observations))
    unknown = sorted(set(observations) - _OBS_KEYS)
    if missing:
        errors.append(f"missing observation fields: {missing}")
    if unknown:
        errors.append(f"unknown observation fields: {unknown}")
    if observations.get("study_id") != protocol.get("study_id"):
        errors.append("observations study_id does not match the frozen protocol")
    if observations.get("protocol_sha256") != frozen_sha:
        errors.append("observations protocol_sha256 does not match the frozen protocol")
    if observations.get("collected_after_freeze") is not True:
        errors.append("observations must attest collected_after_freeze=true")
    deviations = observations.get("deviations")
    if not isinstance(deviations, list) or not all(_nonempty_str(x) for x in deviations):
        errors.append("deviations must be a list of strings")
    elif deviations:
        errors.append(f"protocol deviations reported ({len(deviations)}); evaluation is invalid")
    units = observations.get("units")
    if not isinstance(units, list):
        errors.append("units must be a list")
        return errors
    seen_ids: set[str] = set()
    clusters: set[str] = set()
    for i, u in enumerate(units):
        if not isinstance(u, dict):
            errors.append(f"unit {i} must be an object")
            continue
        if set(u) != _UNIT_KEYS:
            errors.append(f"unit {i} must have exactly keys {sorted(_UNIT_KEYS)}")
            continue
        uid, cluster, label, pred = u.get("unit_id"), u.get("cluster"), u.get("label"), u.get("prediction")
        if not _nonempty_str(uid):
            errors.append(f"unit {i} has invalid unit_id")
        elif uid in seen_ids:
            errors.append(f"duplicate unit_id: {uid}")
        else:
            seen_ids.add(uid)
        if not _nonempty_str(cluster):
            errors.append(f"unit {i} has invalid cluster")
        else:
            clusters.add(cluster)
        for name, val in (("label", label), ("prediction", pred)):
            if not _is_int(val) or val not in (0, 1):
                errors.append(f"unit {i} {name} must be integer 0 or 1")
    boot = protocol["bootstrap"]
    if len(units) < boot["min_units"]:
        errors.append(f"insufficient units: {len(units)} < min_units {boot['min_units']}")
    if len(clusters) < boot["min_clusters"]:
        errors.append(f"insufficient clusters: {len(clusters)} < min_clusters {boot['min_clusters']}")
    return errors


def _metric_values(tp: int, fp: int, fn: int) -> dict:
    recall_den = tp + fn
    precision_den = tp + fp
    iou_den = tp + fp + fn
    vals = {
        "recall": (tp / recall_den) if recall_den else None,
        "precision": (tp / precision_den) if precision_den else None,
        "iou": (tp / iou_den) if iou_den else None,
        "f1": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
    }
    return vals


def _quantile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1 - weight) + sorted_vals[hi] * weight


def _invalid(protocol: dict | None, sha: str | None, reasons: list[str]) -> dict:
    return {
        "status": "invalid",
        "verdict": "invalid",
        "reasons": reasons,
        "study_id": (protocol or {}).get("study_id") if isinstance(protocol, dict) else None,
        "protocol_version": (protocol or {}).get("protocol_version") if isinstance(protocol, dict) else None,
        "protocol_sha256": sha,
    }


def evaluate_prospective(frozen: str | Path | dict, observations: dict) -> dict:
    """Evaluate collected unit-level labels against a frozen protocol.

    Fails closed: any protocol/envelope/observation problem returns
    status="invalid", verdict="invalid" and no success claim.
    """
    if isinstance(frozen, (str, Path)):
        try:
            envelope = load_frozen_protocol(frozen)
        except ProspectiveError as e:
            return _invalid(None, None, [str(e)])
    else:
        envelope = frozen
    protocol, errors = _check_envelope(envelope)
    if errors or protocol is None:
        return _invalid(protocol, None, errors or ["invalid frozen envelope"])
    sha = protocol_sha256(protocol)
    obs_errors = validate_observations(protocol, sha, observations)
    if obs_errors:
        return _invalid(protocol, sha, obs_errors)

    units = observations["units"]
    tp = sum(1 for u in units if u["label"] == 1 and u["prediction"] == 1)
    fp = sum(1 for u in units if u["label"] == 0 and u["prediction"] == 1)
    fn = sum(1 for u in units if u["label"] == 1 and u["prediction"] == 0)
    tn = sum(1 for u in units if u["label"] == 0 and u["prediction"] == 0)
    metric_name = protocol["primary_metric"]
    all_vals = _metric_values(tp, fp, fn)
    estimate = all_vals[metric_name]
    if estimate is None:
        return _invalid(protocol, sha, [f"primary metric {metric_name!r} is undefined for these units"])

    boot = protocol["bootstrap"]
    by_cluster: dict[str, list[tuple[int, int, int, int]]] = {}
    for u in units:
        c = u["cluster"]
        t = (int(u["label"] == 1 and u["prediction"] == 1), int(u["label"] == 0 and u["prediction"] == 1),
             int(u["label"] == 1 and u["prediction"] == 0), int(u["label"] == 0 and u["prediction"] == 0))
        by_cluster.setdefault(c, []).append(t)
    cluster_ids = sorted(by_cluster)
    cluster_counts = {c: tuple(sum(x[i] for x in by_cluster[c]) for i in range(4)) for c in cluster_ids}
    rng = random.Random(boot["seed"])
    samples: list[float] = []
    for _ in range(boot["resamples"]):
        chosen = [rng.choice(cluster_ids) for _ in cluster_ids]
        btp = sum(cluster_counts[c][0] for c in chosen)
        bfp = sum(cluster_counts[c][1] for c in chosen)
        bfn = sum(cluster_counts[c][2] for c in chosen)
        val = _metric_values(btp, bfp, bfn)[metric_name]
        if val is None:
            return _invalid(protocol, sha, ["bootstrap resample produced an undefined primary metric"])
        samples.append(val)
    samples.sort()
    rule = protocol["decision_rule"]
    tail = (1.0 - float(rule["confidence_level"])) / 2.0
    ci_lower = _quantile(samples, tail)
    ci_upper = _quantile(samples, 1.0 - tail)
    chance = float(rule["chance_baseline"])
    effect = float(rule["minimum_effect"])
    threshold = chance + effect
    if ci_lower > threshold:
        verdict = "supported"
    elif ci_upper <= threshold:
        verdict = "not_supported"
    else:
        verdict = "inconclusive"
    return {
        "status": "evaluated",
        "verdict": verdict,
        "reason": "pre-specified cluster-bootstrap rule applied",
        "study_id": protocol["study_id"],
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": sha,
        "primary_metric": metric_name,
        "estimate": estimate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "confidence_level": float(rule["confidence_level"]),
        "chance_baseline": chance,
        "minimum_effect": effect,
        "threshold": threshold,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "n_units": len(units),
        "n_clusters": len(cluster_ids),
        "bootstrap": {"resamples": boot["resamples"], "seed": boot["seed"],
                      "cluster_field": boot["cluster_field"]},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prospective evaluation protocol: freeze, verify, evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_freeze = sub.add_parser("freeze", help="validate and freeze a protocol write-once")
    p_freeze.add_argument("--protocol", required=True)
    p_freeze.add_argument("--out", required=True)
    p_verify = sub.add_parser("verify", help="verify a frozen protocol hash/schema")
    p_verify.add_argument("--frozen", required=True)
    p_eval = sub.add_parser("evaluate", help="fail-closed evaluation against a frozen protocol")
    p_eval.add_argument("--frozen", required=True)
    p_eval.add_argument("--observations", required=True)
    p_eval.add_argument("--out")
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        try:
            protocol = json.loads(Path(a.protocol).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(json.dumps({"status": "invalid", "errors": [f"cannot read protocol: {e}"]}, indent=2))
            return 1
        try:
            env = freeze_protocol(protocol, a.out)
        except (ProspectiveError, FileExistsError) as e:
            print(json.dumps({"status": "invalid", "errors": [str(e)]}, indent=2))
            return 1
        print(json.dumps({"status": "frozen", "protocol_sha256": env["protocol_sha256"], "out": str(a.out)}, indent=2))
        return 0

    if a.cmd == "verify":
        res = verify_frozen_protocol(a.frozen)
        print(json.dumps(res, indent=2))
        return 0 if res["valid"] else 1

    try:
        observations = json.loads(Path(a.observations).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        res = _invalid(None, None, [f"cannot read observations: {e}"])
    else:
        res = evaluate_prospective(a.frozen, observations)
    if a.out:
        atomic_write_json(Path(a.out), res)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["status"] == "evaluated" else 1


if __name__ == "__main__":
    sys.exit(main())
