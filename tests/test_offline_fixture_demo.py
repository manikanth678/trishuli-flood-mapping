"""The offline synthetic fixture demo runs end-to-end and proves fail-closed behaviour."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_offline_fixture_demo_reports_fail_closed_states(tmp_path):
    out = tmp_path / "summary.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "offline_fixture_demo.py"),
                        "--json", "--out", str(out)],
                       cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1"),
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads(out.read_text(encoding="utf-8"))
    assert s["checks_passed"] is True and all(s["checks"].values())
    assert s["radar_mask"]["ring_pixels"] > 0
    assert s["radar_mask"]["ring_pixels_marked_unknown"] == s["radar_mask"]["ring_pixels"]
    assert s["detect_missing_calibration"]["status"] == "uncalibrated"
    assert s["detect_missing_calibration"]["calibrated"] is False
    assert s["detect_failed_calibration"]["status"] == "calibration_target_not_met"
    assert s["detect_failed_calibration"]["calibrated"] is False
    assert {int(k) for k in s["detect_failed_calibration"]["class_pixel_counts"]} <= {253, 254, 255}
    assert s["s2_failed_null"]["status"] == "null_not_calibrated"
    assert s["s2_failed_null"]["calibrated"] is False
    assert s["fusion_with_uncalibrated_s2"]["s2_used"] is False
    assert s["fusion_with_uncalibrated_s2"]["fused_equals_s1"] is True
    # The repo's historical outputs must not have been touched by a temp-dir demo run.
    assert not (ROOT / "outputs" / "diagnostics" / "detect_demo_uncal.json").exists()
    assert not (ROOT / "outputs" / "diagnostics" / "detect_demo_fail.json").exists()
