"""Offline synthetic tests for SNAP cache identities, fail-closed gates, preflight, radar mask and impact fixes."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from affine import Affine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ----------------------------------------------------------------------------------------------- SNAP cache
def _snap_inputs(tmp_path, *, graph_text="<graph>v1</graph>", dem_bytes=b"dem-v1",
                 manifest_text="<safe>v1</safe>", bbox=(84.95, 27.8, 85.55, 28.35),
                 epsg="32645", spacing="10", margin=0.05):
    from src.processing import snap_cache as SC
    graph = tmp_path / "graph.xml"; graph.write_text(graph_text, encoding="utf-8")
    dem = tmp_path / "dem.tif"; dem.write_bytes(dem_bytes)
    safe = tmp_path / "S1A_IW_GRDH_1SDV_TEST.SAFE"; safe.mkdir(exist_ok=True)
    (safe / "manifest.safe").write_text(manifest_text, encoding="utf-8")
    params = SC.processing_params(safe_dir=safe, graph=graph, dem=dem, bbox=bbox, epsg=epsg,
                                  spacing=spacing, margin=margin)
    return SC, graph, dem, safe, params


def _fake_complete_scene(SC, tc_root, split, safe, key, *, companions=("VV", "VH")):
    dim = SC.keyed_output(tc_root, split, safe, key)
    dim.parent.mkdir(parents=True, exist_ok=True)
    dim.write_bytes(b"dim")
    data = SC.companion_dir(dim); data.mkdir(exist_ok=True)
    for pol in companions:
        (data / f"Sigma0_{pol}.img").write_bytes(b"img")
    return dim


def test_snap_cache_key_changes_with_every_parameter(tmp_path):
    SC, graph, dem, safe, p0 = _snap_inputs(tmp_path)
    base = SC.cache_key(p0)
    assert SC.cache_key(_snap_inputs(tmp_path, graph_text="<graph>v2</graph>")[4]) != base
    assert SC.cache_key(_snap_inputs(tmp_path, dem_bytes=b"dem-v2")[4]) != base
    assert SC.cache_key(_snap_inputs(tmp_path, manifest_text="<safe>v2</safe>")[4]) != base
    assert SC.cache_key(_snap_inputs(tmp_path, bbox=(84.95, 27.8, 85.56, 28.35))[4]) != base
    assert SC.cache_key(_snap_inputs(tmp_path, epsg="32644")[4]) != base
    assert SC.cache_key(_snap_inputs(tmp_path, spacing="30")[4]) != base
    assert SC.cache_key(_snap_inputs(tmp_path, margin=0.1)[4]) != base
    assert SC.keyed_output(tmp_path, "pre", safe, base).name != SC.keyed_output(tmp_path, "pre", safe, "0" * 64).name


def test_completed_scene_requires_manifest_key_and_companions(tmp_path):
    SC, graph, dem, safe, params = _snap_inputs(tmp_path)
    key = SC.cache_key(params)
    tc = tmp_path / "tc"
    mf = SC.manifest_path(tc, "pre", safe)
    dim = _fake_complete_scene(SC, tc, "pre", safe, key)
    SC.write_completion_manifest(mf, key=key, params=params, dim_path=dim)
    assert SC.validate_completed_scene(dim, mf, key) == (True, "ok")
    assert SC.validate_completed_scene(dim, mf, "other")[0] is False
    (SC.companion_dir(dim) / "Sigma0_VH.img").unlink()
    assert SC.validate_completed_scene(dim, mf, key) == (False, "companion raster missing: Sigma0_VH.img")
    # incomplete manifest is never trusted
    payload = json.loads(mf.read_text(encoding="utf-8")); payload["status"] = "running"
    mf.write_text(json.dumps(payload), encoding="utf-8")
    assert SC.validate_completed_scene(dim, mf, key)[0] is False


def test_discover_manifests_authoritative_and_legacy_only_without_manifests(tmp_path):
    SC, graph, dem, safe, params = _snap_inputs(tmp_path)
    run_params = SC.run_params(graph=graph, dem=dem, bbox=(84.95, 27.8, 85.55, 28.35),
                               epsg="32645", spacing="10", margin=0.05)
    tc = tmp_path / "tc"; split_dir = tc / "pre"; split_dir.mkdir(parents=True)
    legacy = split_dir / "OLD.dim"; legacy.write_bytes(b"old")
    dims, warns = SC.discover_scene_dims(tc, "pre", expected_run_params=run_params)
    assert dims == [legacy] and any("legacy unmanifested" in w for w in warns)

    # Once a manifest exists, invalid/stale manifests fail closed and the legacy .dim is ignored.
    bad_mf = split_dir / "STALE.manifest.json"
    bad_mf.write_text(json.dumps({"status": "complete", "params": {**params, "spacing": 30.0},
                                  "cache_key": SC.cache_key({**params, "spacing": 30.0}),
                                  "output_dim": "STALE.dim"}), encoding="utf-8")
    dims, warns = SC.discover_scene_dims(tc, "pre", expected_run_params=run_params)
    assert dims == [] and any("parameters differ" in w for w in warns)

    # Valid manifest + companions is discovered; unsafe output names are refused.
    key = SC.cache_key(params)
    valid = _fake_complete_scene(SC, tc, "pre", safe, key)
    mf = SC.manifest_path(tc, "pre", safe)
    SC.write_completion_manifest(mf, key=key, params=params, dim_path=valid)
    dims, warns = SC.discover_scene_dims(tc, "pre", expected_run_params=run_params)
    assert dims == [valid]

    evil = split_dir / "EVIL.manifest.json"
    evil.write_text(json.dumps({"status": "complete", "params": params, "cache_key": key,
                                "output_dim": "../escape.dim"}), encoding="utf-8")
    dims, warns = SC.discover_scene_dims(tc, "pre", expected_run_params=run_params)
    assert dims == [valid] and any("unsafe output filename" in w for w in warns)


def test_process_scene_caches_cleans_failed_and_interrupted_runs(tmp_path, monkeypatch):
    from src.processing import s1_preprocess as P
    SC, graph, dem, safe, params = _snap_inputs(tmp_path)
    tc = tmp_path / "tc"
    key = SC.cache_key(params)
    out = SC.keyed_output(tc, "pre", safe, key)
    calls = {"n": 0}

    def fake_run(cmd, capture_output=True, text=True):
        calls["n"] += 1
        target = Path(next(x.split("=", 1)[1] for x in cmd if x.startswith("-Poutput=")))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"dim")
        data = SC.companion_dir(target); data.mkdir(exist_ok=True)
        (data / "Sigma0_VV.img").write_bytes(b"img")
        (data / "Sigma0_VH.img").write_bytes(b"img")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr(P.subprocess, "run", fake_run)
    assert P.process_scene(safe=safe, split="pre", gpt="gpt", params=params, tc_root=tc) == "processed"
    assert calls["n"] == 1 and SC.manifest_path(tc, "pre", safe).exists()
    assert P.process_scene(safe=safe, split="pre", gpt="gpt", params=params, tc_root=tc) == "cached"
    assert calls["n"] == 1

    # A changed graph parameter is a different cache key and runs gpt again.
    params2 = dict(params, graph_sha256="f" * 64,
                   **{k: v for k, v in SC.run_params(graph=graph, dem=dem, bbox=(84.95, 27.8, 85.55, 28.35),
                                                     epsg="32645", spacing="30", margin=0.05).items()
                      if k != "graph_sha256"})
    out2 = SC.keyed_output(tc, "pre", safe, SC.cache_key(params2))
    assert out2 != out
    assert P.process_scene(safe=safe, split="pre", gpt="gpt", params=params2, tc_root=tc) == "processed"
    assert calls["n"] == 2 and SC.manifest_path(tc, "pre", safe).exists()

    # "no overlap" removes partial output and leaves no manifest
    def fake_no_overlap(cmd, capture_output=True, text=True):
        target = Path(next(x.split("=", 1)[1] for x in cmd if x.startswith("-Poutput=")))
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(b"partial")
        (SC.companion_dir(target)).mkdir(exist_ok=True)
        (SC.companion_dir(target) / "Sigma0_VV.img").write_bytes(b"x")
        return subprocess.CompletedProcess(cmd, 1, "", "Region does not intersect product")

    SC.manifest_path(tc, "pre", safe).unlink()
    SC.remove_partial_output(out2)
    monkeypatch.setattr(P.subprocess, "run", fake_no_overlap)
    assert P.process_scene(safe=safe, split="pre", gpt="gpt", params=params2, tc_root=tc) == "no_overlap"
    assert not out2.exists() and not SC.companion_dir(out2).exists()
    assert not SC.manifest_path(tc, "pre", safe).exists()

    # gpt deleting/truncating an output fails closed
    def fake_incomplete(cmd, capture_output=True, text=True):
        target = Path(next(x.split("=", 1)[1] for x in cmd if x.startswith("-Poutput=")))
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(b"dim")
        (SC.companion_dir(target)).mkdir(exist_ok=True)
        (SC.companion_dir(target) / "Sigma0_VV.img").write_bytes(b"x")      # VH missing
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(P.subprocess, "run", fake_incomplete)
    with pytest.raises(RuntimeError, match="incomplete"):
        P.process_scene(safe=safe, split="pre", gpt="gpt", params=params2, tc_root=tc)
    assert not out2.exists() and not SC.companion_dir(out2).exists()
    assert not SC.manifest_path(tc, "pre", safe).exists()


def test_s1_to_grid_split_sources_fails_closed_on_invalid_manifest(tmp_path):
    from src.processing import snap_cache as SC
    from src.processing.s1_to_grid import split_sources
    SC_, graph, dem, safe, params = _snap_inputs(tmp_path)
    run_params = SC.run_params(graph=graph, dem=dem, bbox=(84.95, 27.8, 85.55, 28.35),
                               epsg="32645", spacing="10", margin=0.05)
    tc = tmp_path / "tc"; d = tc / "pre"; d.mkdir(parents=True)
    legacy = d / "OLD.dim"; legacy.write_bytes(b"old")
    assert split_sources(tc, "pre", run_params) == [legacy]
    (d / "BAD.manifest.json").write_text(json.dumps({"status": "complete", "params": {**params, "graph_sha256": "x"},
                                                     "cache_key": "x", "output_dim": "BAD.dim"}), encoding="utf-8")
    with pytest.raises(SystemExit):
        split_sources(tc, "pre", run_params)


# ----------------------------------------------------------------------------------------------- gates / fusion
def test_s1_calibration_gate_fails_closed():
    from src.analysis import gates
    ok_cal = {"alpha": 0.001, "null_far_max_at_t_hi": 0.0003, "t_hi": 4.0,
              "members": ["pre", "placebo", "pre3"]}
    assert gates.s1_decision({})["status"] == "uncalibrated"
    assert gates.s1_decision({})["detection_allowed"] is False
    assert gates.s1_decision({}, allow_uncalibrated=True)["status"] == "uncalibrated_allowed"
    assert gates.s1_decision({"alpha": 0.001, "null_far_max_at_t_hi": 0.002, "t_hi": 4.0,
                              "members": ["pre", "placebo", "pre3"]})["status"] == "calibration_target_not_met"
    missed = gates.s1_decision({"alpha": 0.001, "null_far_max_at_t_hi": 0.002, "t_hi": 4.0,
                                "members": ["pre", "placebo", "pre3"]})
    assert missed["detection_allowed"] is False and missed["alpha_met"] is False
    ok = gates.s1_decision(ok_cal, ["pre", "placebo", "pre3"])
    assert ok["status"] == "ready" and ok["detection_allowed"] and ok["alpha_met"]
    assert ok["gate_threshold"] == pytest.approx(max(3 * 0.0003, 5e-4))
    # members mismatch and malformed values are invalid
    assert gates.s1_decision(ok_cal, ["pre", "placebo", "pre4"])["valid"] is False
    assert gates.validate_calibration({"alpha": "x", "null_far_max_at_t_hi": 0.0, "t_hi": 4.0,
                                       "members": ["a", "b", "c"]})["valid"] is False
    assert gates.validate_calibration({"alpha": 0.001, "null_far_max_at_t_hi": float("nan"), "t_hi": 4.0,
                                       "members": ["a", "b", "c"]})["valid"] is False


def test_s2_gate_and_fusion_usability_fail_closed(tmp_path):
    from src.analysis import gates
    from src.analysis.fuse import s2_fusion_plan
    good = {"null_far_max_at_t_hi": 0.0002, "t_hi": 4.0, "members": ["a", "b", "c"]}
    bad = {**good, "null_far_max_at_t_hi": 0.01}
    assert gates.s2_decision(None, 0.001)["status"] == "uncalibrated"
    d_bad = gates.s2_decision(bad, 0.001, ["a", "b", "c"])
    assert d_bad["status"] == "null_not_calibrated" and d_bad["calibrated"] is False and not d_bad["detection_allowed"]
    d_ok = gates.s2_decision(good, 0.001, ["a", "b", "c"])
    assert d_ok["status"] == "ready" and d_ok["calibrated"] is True and d_ok["detection_allowed"]
    assert gates.s2_decision(good, 0.001, ["a", "b", "x"])["valid"] is False
    assert gates.s2_status({"valid": False}, 0.0, True) == "uncalibrated"
    assert gates.s2_status(d_bad, 1.0, True) == "null_not_calibrated"
    assert gates.s2_status(d_ok, 0.0, True) == "no_significant_change"
    assert gates.s2_status(d_ok, 1.0, False) == "no_significant_change"
    assert gates.s2_status(d_ok, 1.0, True) == "change_detected"

    raster = tmp_path / "s2.tif"; raster.write_bytes(b"x")
    assert gates.s2_fusion_usable(None, True) == (False, "s2_status_missing")
    assert gates.s2_fusion_usable({"status": "change_detected", "calibrated": False}, True)[0] is False
    assert gates.s2_fusion_usable({"status": "change_detected", "calibrated": True}, False) == (False, "s2_class_raster_missing")
    assert gates.s2_fusion_usable({"status": "change_detected", "calibrated": True}, True)[0] is True
    assert s2_fusion_plan({"status": "null_not_calibrated", "calibrated": False}, raster) == (False, "s2_not_calibrated:null_not_calibrated")
    with pytest.raises(SystemExit):
        s2_fusion_plan({"status": "change_detected", "calibrated": True}, tmp_path / "missing.tif")
    assert s2_fusion_plan({"status": "change_detected", "calibrated": True}, raster)[0] is True


def test_detect_cli_missing_malformed_and_failed_calibration_write_no_classes(tmp_path):
    import rasterio
    proc = tmp_path / "proc"; proc.mkdir()
    H = W = 60
    T = Affine(30, 0, 300000, 0, -30, 3100000)

    def put(name, arr, dtype="float32", nodata=-9999.0):
        with rasterio.open(proc / name, "w", driver="GTiff", height=H, width=W, count=1, dtype=dtype,
                           crs="EPSG:32645", transform=T, nodata=nodata) as d:
            d.write(arr.astype(dtype), 1)

    rng = np.random.default_rng(0)
    put("hand_30m.tif", np.full((H, W), 10.0))
    put("radar_mask_30m.tif", np.zeros((H, W)), dtype="uint8", nodata=255)
    put("dem_30m.tif", np.full((H, W), 1000.0))
    for split in ("pre", "placebo", "pre3", "post"):
        for pol in ("VV", "VH"):
            put(f"s1_{split}_{pol}_30m.tif", rng.normal(-10.0, 0.5, (H, W)).astype("float32"))
    env = dict(os.environ, PYTHONPATH=str(ROOT))

    def run_detect(calib_text=None):
        calib = tmp_path / "cal.json"
        if calib_text is None:
            calib.unlink(missing_ok=True)
        else:
            calib.write_text(calib_text, encoding="utf-8")
        out_dir = proc / f"out_{abs(hash(str(calib_text)))}"; out_dir.mkdir(exist_ok=True)
        cmd = [sys.executable, "-m", "src.analysis.detect", "--ref", "pre,placebo,pre3", "--post", "post",
               "--proc-dir", str(proc), "--out-dir", str(out_dir), "--calib", str(calib),
               "--auto-water", "--track-id", "offline_test"]
        subprocess.run(cmd, cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
        diag = json.loads((tmp_path / "outputs/diagnostics/detect_offline_test.json").read_text(encoding="utf-8"))
        with rasterio.open(out_dir / "detect_class_30m.tif") as s:
            cls = s.read(1)
        return diag, cls

    diag, cls = run_detect(None)
    assert diag["status"] == "uncalibrated" and diag["calibration_valid"] is False and diag["calibrated"] is False
    assert not np.isin(cls, (0, 1, 2, 3)).any() and (cls == 253).any()
    diag, cls = run_detect("{not json")
    assert diag["status"] == "uncalibrated"
    diag, cls = run_detect(json.dumps({"alpha": 0.001, "null_far_max_at_t_hi": 0.0001, "t_hi": 4.0,
                                       "members": ["pre", "placebo", "pre4"]}))
    assert diag["status"] == "uncalibrated"
    diag, cls = run_detect(json.dumps({"alpha": 0.001, "null_far_max_at_t_hi": 0.01, "t_hi": 4.0,
                                       "members": ["pre", "placebo", "pre3"]}))
    assert diag["status"] == "calibration_target_not_met" and diag["calibrated"] is False
    assert not np.isin(cls, (0, 1, 2, 3)).any() and (cls == 253).any()


# ----------------------------------------------------------------------------------------------- preflight / radar / impact
def test_preflight_pc_route_ok_and_snap_fail_is_reported(monkeypatch, tmp_path):
    from src import preflight
    res = preflight.run_preflight("pc", cwd=tmp_path, min_free_gb=0.0001)
    assert res["source"] == "pc"
    names = {c["name"]: c for c in res["checks"]}
    assert names["pyrosm_optional"]["required"] is False
    assert names["python"]["ok"] is True
    assert res["ok"] is True
    assert "pc_route_scope" in names
    text = preflight.format_text(res)
    assert "Preflight (pc route): OK" in text

    monkeypatch.setattr(preflight, "gpt_path", lambda: None)
    monkeypatch.delenv("COPERNICUS_USER", raising=False); monkeypatch.delenv("COPERNICUS_PASS", raising=False)
    res_snap = preflight.run_preflight("snap", cwd=tmp_path, min_free_gb=0.0001)
    n = {c["name"]: c for c in res_snap["checks"]}
    assert res_snap["ok"] is False and n["snap_gpt"]["ok"] is False and n["cdse_credentials"]["ok"] is False
    tiny = preflight.run_preflight("pc", cwd=tmp_path, min_free_gb=1e9)
    assert tiny["ok"] is False and {c["name"]: c for c in tiny["checks"]}["disk_space"]["ok"] is False


def test_radar_mask_marks_nan_halo_as_poor_lia_not_ok():
    from src.analysis.radar_mask import compute_mask
    dem = np.full((40, 40), 1000.0, np.float32)
    dem[15:20, 15:20] = np.nan
    code = compute_mask(dem, float(np.radians(40)), 0.0, 30.0)
    assert code[17, 17] == 255
    # pixels directly next to the nodata block have undefined gradients -> code 4, not 0
    assert code[14, 15] == 4 and code[15, 14] == 4 and code[20, 19] == 4
    assert code[0, 0] == 0 and code[35, 35] == 0


def test_impact_route_observation_and_bridge_policy_effect():
    from src.processing.cutoff_v2 import route_observation, bridge_policy_effect
    assert route_observation(None) is None
    assert route_observation(1.0) == "full" and route_observation(0.45) == "partial" and route_observation(0.0) == "none"
    base = {"hospital_cut_off": 4, "hospital_degraded": 0}
    rows = [{"thr": "base", "morph": 0, "bridges": "fail", **base},
            {"thr": "base", "morph": 0, "bridges": "survive", **base},
            {"thr": "low", "morph": 0, "bridges": "fail", "hospital_cut_off": 9, "hospital_degraded": 0},
            {"thr": "low", "morph": 0, "bridges": "survive", "hospital_cut_off": 9, "hospital_degraded": 0}]
    eff = bridge_policy_effect(rows)
    assert eff["binding"] is False and eff["differing_scenarios"] == []
    rows[3]["hospital_cut_off"] = 8
    eff = bridge_policy_effect(rows)
    assert eff["binding"] is True and eff["differing_fields"] == ["hospital_cut_off"]


def test_damage_roads_motorable_counts_and_surface_change_aliases():
    import geopandas as gpd
    import shapely
    from src.processing.damage_v2 import buildings, roads_and_bridges
    cls = np.zeros((100, 100), np.uint8)
    cls[10:12, 10:12] = 1               # flood-like box x 300-360, y 2640-2700
    cls[20:22, 10:12] = 2               # other surface-change box x 300-360, y 2340-2400
    T = Affine(30, 0, 0, 0, -30, 3000)
    M = {"cls": cls, "T": T, "crs": None, "flood": cls == 1, "debris": cls == 2}
    roads = gpd.GeoDataFrame({
        "motorable": [True, False, True, True],
        "bridge": ["", "", "", "yes"],
        "tunnel": ["", "", "", ""],
        "geometry": [shapely.LineString([(300, 2670), (360, 2670)]),   # motorable, in mask
                     shapely.LineString([(300, 2650), (360, 2650)]),   # non-motorable, in mask
                     shapely.LineString([(500, 500), (560, 500)]),     # motorable, outside
                     shapely.LineString([(300, 2370), (360, 2370)])],  # bridge, exposed
    })
    res, geo, tot = roads_and_bridges(roads, M)
    r0 = res["0m"]
    assert r0["roads"] == 2 and r0["motorable_roads"] == 1
    assert r0["road_km"] == pytest.approx(0.12, abs=1e-6)
    assert r0["motorable_road_km"] == pytest.approx(0.06, abs=1e-6)
    assert r0["bridges"] == 1
    assert tot["roads_total"] == 3 and tot["motorable_roads_total"] == 2
    assert tot["motorable_road_km_total"] == pytest.approx(0.12, abs=1e-6)
    assert tot["bridges_total"] == 1

    b = gpd.GeoDataFrame({"osm_id": [1, 2], "geometry": [
        shapely.box(310, 2650, 330, 2670),     # overlaps flood-like class
        shapely.box(310, 2350, 330, 2370),     # overlaps other surface change
    ]})
    g = shapely.make_valid(b.geometry.to_numpy())
    summ, aff = buildings(b, g, M)
    assert summ["overlap"] == 2
    assert summ["overlap_flood_like"] == summ["overlap_flood"] == 1
    assert summ["overlap_other_surface_change"] == summ["overlap_debris"] == 1
    assert set(aff["cause"]) == {"flood_like", "other_surface_change"}
    assert set(aff["legacy_cause"]) == {"flood", "debris"}


def test_textbits_range_axes_and_cause_labels():
    from src.report import textbits as T
    assert T.bridge_axis_binding({}) is None
    rows = [{"thr": "base", "morph": 0, "bridges": "fail", "hospital_cut_off": 4},
            {"thr": "base", "morph": 0, "bridges": "survive", "hospital_cut_off": 4}]
    cut = {"summary": {"cut_off": 4}, "sensitivity": {"scenarios": rows, "range": {"hospital_cut_off": [4, 4]}}}
    assert T.bridge_axis_binding(cut) is False
    assert "non-binding" in T.range_axes_text(cut, True)
    rows[1]["hospital_cut_off"] = 3
    assert T.bridge_axis_binding(cut) is True
    assert "binding in at least one scenario" in T.range_axes_text(cut, True)
    assert "skipped" in T.range_axes_text(cut, False)
    assert T.cause_label("flood_like") == "flood-like change"
    assert T.cause_label("other_surface_change") == "other surface change"


def test_dashboard_headline_surface_change_and_reachability_wording():
    from src.report import dashboard as D
    from src.report import attribution as A
    imp = {"buildings": {"total": 100, "overlap": 2, "overlap_flood": 1, "overlap_debris": 1,
                         "not_assessed": 80, "unobservable": 10, "within_30m": 2, "within_60m": 2},
           "roads_bridges": {"exposure_by_tolerance": {
               "0m": {"roads": 5, "road_km": 1.0, "motorable_roads": 4, "motorable_road_km": 0.8, "bridges": 1}}},
           "total_bridges": 2, "sensitivity": {"scenarios": {"low": {}, "base": {}, "high": {}},
                                               "range": {"buildings_overlap": [0, 3]}}}
    det = {"status": "change_detected", "track": "asc85", "calibrated": True, "alpha_met": True,
           "area_km2": {"flood_water": 0.1, "surface_dark": 0.2, "surface_bright": 0.05}}
    rows = [{"thr": "base", "morph": 0, "bridges": "fail", "hospital_cut_off": 4},
            {"thr": "base", "morph": 0, "bridges": "survive", "hospital_cut_off": 4}]
    cutj = {"summary": {"total_settlements": 100, "cut_off": 4, "hospital_no_pre_flood_path": 10,
                        "hospital_reachable": 80, "hospital_reachable_route_full": 20,
                        "hospital_reachable_unconfirmed": 60, "bridge_policy_binding": False},
            "sensitivity": {"scenarios": rows, "range": {"hospital_cut_off": [2, 6]}}}
    t = " ".join(D.headline(det, imp, cutj, None, {"note": "x"}, None))
    assert "4" in t and "motorable segments" in t and "not confirmed reachable" in t
    assert "non-binding in every scenario" in t and A.EMS in t
