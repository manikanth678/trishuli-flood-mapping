#!/usr/bin/env python3
"""Offline synthetic fixture demo (no downloads, no SNAP, no real data).

Builds a tiny synthetic 30 m grid in a temporary working directory and runs the
real CLI modules against it to demonstrate the fail-closed behaviour:

  * radar_mask marks finite pixels next to DEM nodata as UNKNOWN (code 4), not clear;
  * detect with a missing calibration file reports "uncalibrated";
  * detect with a calibration that missed its false-alarm target reports
    "calibration_target_not_met" and only writes UNKNOWN/unassessed classes;
  * s2_detect with a failing leave-one-out null reports "null_not_calibrated";
  * fuse refuses that S2 run and writes S1-only output (fused == S1).

Everything is written inside a temporary directory so historical outputs are never
touched.  Use --json for JSON on stdout and --out PATH to save the JSON summary.

    python tools/offline_fixture_demo.py
    python tools/offline_fixture_demo.py --json --out /tmp/offline_demo.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.safety import atomic_write_json  # noqa: E402

T = from_origin(300000, 3100000, 30, 30)
PROFILE = dict(driver="GTiff", width=200, height=200, count=1, crs="EPSG:32645",
               transform=T, dtype="float32", nodata=-9999.0, compress="deflate")
EVENT = "2026-08-26"


def _write(path: Path, arr: np.ndarray, *, dtype=None, nodata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(PROFILE)
    if dtype is not None:
        prof.update(dtype=dtype)
    if nodata is not None:
        prof.update(nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(prof["dtype"]), 1)


def _run(module: str, *args: str, cwd: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1")
    r = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=cwd, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{module} failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")


def _radar_check(work: Path) -> dict:
    """Run radar_mask CLI on a flat DEM with a NaN hole."""
    dem = np.full((40, 40), 500.0, np.float32)
    dem[15:20, 15:20] = np.nan
    dem_path = work / "radar_dem.tif"
    prof = dict(PROFILE, width=40, height=40, transform=from_origin(300000, 3100000, 30, 30))
    with rasterio.open(dem_path, "w", **prof) as dst:
        dst.write(dem, 1)
    geom = work / "radar_geom.json"
    geom.write_text(json.dumps({"incidence_deg": 39.0, "toward_sensor_azimuth_deg": 90.0}), encoding="utf-8")
    out = work / "radar_mask_demo.tif"
    _run("src.analysis.radar_mask", "--dem", dem_path, "--geom", geom, "--out", out, cwd=work)
    with rasterio.open(out) as src:
        code = src.read(1)
    nan_px = ~np.isfinite(dem)
    finite = ~nan_px
    halo = finite & (code == 4)
    # At least the ring immediately around the hole must be UNKNOWN, not clear.
    ring = np.zeros_like(nan_px)
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rolled = np.roll(np.roll(nan_px, dr, 0), dc, 1)
        ring |= rolled
    ring &= finite
    return {"nan_pixels": int(nan_px.sum()), "nan_pixels_masked_255": int((code[nan_px] == 255).sum()),
            "ring_pixels": int(ring.sum()), "ring_pixels_marked_unknown": int((ring & (code == 4)).sum()),
            "halo_pixels": int(halo.sum()), "ok_fraction": float((code[finite] == 0).mean())}


def _make_proc(work: Path) -> Path:
    proc = work / "proc"
    arr = np.arange(200 * 200, dtype=np.float32).reshape(200, 200)
    hand = np.where(np.arange(200)[:, None] >= 20, 5.0, 200.0).astype(np.float32)
    dem = (100.0 + np.arange(200)[:, None] * 0.5 + np.zeros((1, 200))).astype(np.float32)
    _write(proc / "hand_30m.tif", hand)
    _write(proc / "radar_mask_30m.tif", np.zeros((200, 200), np.uint8), dtype="uint8", nodata=255)
    _write(proc / "dem_30m.tif", dem)
    rng = np.random.default_rng(7)
    for split in ("pre", "placebo", "pre3", "pre4", "post"):
        for pol, base in (("VV", -10.0), ("VH", -17.0)):
            noise = rng.normal(0, 0.05, (200, 200)).astype(np.float32)
            _write(proc / f"s1_{split}_{pol}_30m.tif", base + noise)
    return proc


def _detect(work: Path, proc: Path, out: Path, calib: Path, track: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    _run("src.analysis.detect", "--proc-dir", proc, "--out-dir", out,
         "--calib", calib, "--ref", "pre,placebo,pre3,pre4", "--post", "post",
         "--track-id", track, cwd=work)
    info = json.loads((work / "outputs" / "diagnostics" / f"detect_{track}.json").read_text(encoding="utf-8"))
    with rasterio.open(out / "detect_class_30m.tif") as src:
        cls = src.read(1)
    values = {int(v): int((cls == v).sum()) for v in np.unique(cls)}
    return {"status": info["status"], "calibration_state": info.get("calibration_state"),
            "calibrated": info.get("calibrated"), "calibration_valid": info.get("calibration_valid"),
            "class_pixel_counts": values}


def _s2_inputs(work: Path) -> Path:
    s2 = work / "s2"
    rng = np.random.default_rng(11)
    rows, cols = np.mgrid[0:200, 0:200]
    base = {"ndvi": 0.40, "mndwi": -0.20, "bsi": -0.10}
    pre_dates = ["20260618", "20260705", "20260811", "20260812"]
    post_dates = ["20260827"]
    for name in pre_dates + post_dates:
        d = s2 / name
        d.mkdir(parents=True, exist_ok=True)
        _write(d / "clear_30m.tif", np.ones((200, 200), np.float32), nodata=255)
        for k, v in base.items():
            x = (v + rng.normal(0, 0.002, (200, 200))).astype(np.float32)
            if name == "20260705":
                # A deliberately poor pre-event reference date so the leave-one-out null fails.
                for r0 in range(50, 90, 10):
                    for c0 in range(50, 90, 10):
                        x[r0:r0 + 4, c0:c0 + 4] = {"ndvi": -0.5, "mndwi": 0.5, "bsi": 0.5}[k]
            _write(d / f"{k}_30m.tif", x)
    return s2


def build_demo(work: Path) -> dict:
    radar = _radar_check(work)
    proc = _make_proc(work)

    # 1) missing calibration file -> uncalibrated, fail closed
    out_uncal = work / "out_uncal"
    detect_missing = _detect(work, proc, out_uncal, work / "does_not_exist.json", "demo_uncal")

    # 2) calibration that missed its target -> calibration_target_not_met, fail closed
    calib_fail = work / "calib_fail.json"
    calib_fail.write_text(json.dumps({"alpha": 1e-4, "null_far_max_at_t_hi": 0.5, "t_hi": 4.0,
                                      "members": ["pre", "placebo", "pre3", "pre4"]}), encoding="utf-8")
    out_fail = work / "out_fail"
    detect_fail = _detect(work, proc, out_fail, calib_fail, "demo_fail")

    # 3) S2 null calibration fails -> null_not_calibrated, no S2 classes
    s2_dir = _s2_inputs(work)
    out_s2 = work / "out_s2"
    out_s2.mkdir(parents=True, exist_ok=True)
    _run("src.analysis.s2_detect", "--event", EVENT, "--s2-dir", s2_dir,
         "--proc-dir", proc, "--out-dir", out_s2, "--min-patch", "8", cwd=work)
    s2_info = json.loads((work / "outputs" / "diagnostics" / "s2_detect.json").read_text(encoding="utf-8"))

    # 4) fuse refuses the uncalibrated S2 result -> S1 only
    out_fuse = work / "out_fuse"
    out_fuse.mkdir(parents=True, exist_ok=True)
    _run("src.analysis.fuse", "--s1", out_fail / "detect_class_30m.tif",
         "--s2", out_s2 / "s2_class_30m.tif", "--s2-info", work / "outputs" / "diagnostics" / "s2_detect.json",
         "--fusion-info", work / "outputs" / "diagnostics" / "fusion.json", "--out-dir", out_fuse, cwd=work)
    fusion = json.loads((work / "outputs" / "diagnostics" / "fusion.json").read_text(encoding="utf-8"))
    with rasterio.open(out_fail / "detect_class_30m.tif") as a, rasterio.open(out_fuse / "fused_class_30m.tif") as b:
        fused_equals_s1_pixels = bool(np.array_equal(a.read(1), b.read(1)))

    checks = {
        "radar_ring_is_unknown": radar["ring_pixels"] > 0 and radar["ring_pixels_marked_unknown"] == radar["ring_pixels"],
        "radar_nan_is_255": radar["nan_pixels_masked_255"] == radar["nan_pixels"],
        "missing_calibration_closed": detect_missing["status"] == "uncalibrated"
            and detect_missing["calibrated"] is False and set(detect_missing["class_pixel_counts"]) <= {253, 254, 255},
        "failed_calibration_closed": detect_fail["status"] == "calibration_target_not_met"
            and detect_fail["calibrated"] is False and set(detect_fail["class_pixel_counts"]) <= {253, 254, 255},
        "s2_null_not_calibrated": s2_info["status"] == "null_not_calibrated"
            and s2_info.get("calibrated") is False
            and s2_info["area_km2"]["water"] == 0.0 and s2_info["area_km2"]["scar_total"] == 0.0,
        "fusion_s1_only": fusion["s2_used"] is False and fusion["fused_equals_s1"] is True
            and fused_equals_s1_pixels,
    }
    return {
        "demo": "offline synthetic fixture (not real data; historical outputs untouched)",
        "event_date": EVENT,
        "radar_mask": radar,
        "detect_missing_calibration": detect_missing,
        "detect_failed_calibration": detect_fail,
        "s2_failed_null": {"status": s2_info["status"], "calibrated": s2_info.get("calibrated"),
                           "seed_fraction": s2_info.get("seed_fraction"),
                           "null_far_max_at_t_hi": (s2_info.get("null") or {}).get("null_far_max_at_t_hi"),
                           "alpha": 0.001, "area_km2": s2_info["area_km2"]},
        "fusion_with_uncalibrated_s2": {"s2_used": fusion["s2_used"], "s2_decision": fusion["s2_decision"],
                                        "s2_status": fusion.get("s2_status"),
                                        "fused_equals_s1": bool(fusion["fused_equals_s1"] and fused_equals_s1_pixels),
                                        "flagged_km2": fusion["flagged_km2"]},
        "checks": checks,
        "checks_passed": all(checks.values()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the offline synthetic fail-closed demo")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--out", help="write the summary JSON to this path")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="trishuli_offline_demo_") as td:
        summary = build_demo(Path(td))
    if a.out:
        atomic_write_json(Path(a.out), summary)
    if a.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print("Offline synthetic fixture demo: " + ("PASS" if summary["checks_passed"] else "FAIL"))
        for k, v in summary["checks"].items():
            print(f"  [{'OK' if v else 'FAIL'}] {k}")
        print(f"  radar: {summary['radar_mask']['ring_pixels_marked_unknown']}/{summary['radar_mask']['ring_pixels']} "
              "finite pixels next to DEM nodata marked UNKNOWN (4)")
        print(f"  detect missing calibration: {summary['detect_missing_calibration']['status']}")
        print(f"  detect failed calibration: {summary['detect_failed_calibration']['status']}")
        print(f"  S2 failed null: {summary['s2_failed_null']['status']}")
        print(f"  fusion: s2_used={summary['fusion_with_uncalibrated_s2']['s2_used']}, "
              f"fused_equals_s1={summary['fusion_with_uncalibrated_s2']['fused_equals_s1']}")
    return 0 if summary["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
