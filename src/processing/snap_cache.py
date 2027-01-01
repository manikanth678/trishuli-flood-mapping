"""Validated, parameter-aware cache identities for SNAP terrain-corrected scenes.

A filename alone is not a cache identity: the same SAFE scene processed with another
graph, DEM, bbox, EPSG or pixel spacing is a different product.  This module derives a
stable key from those inputs and only accepts a cached BEAM-DIMAP scene when its
completion manifest matches the key and every expected companion raster is present.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.safety import SafetyError, atomic_write_json, is_within, sha256_file, sha256_json

DEFAULT_GRAPH = Path("graphs/s1_grd_sigma0_tc.xml")
DEFAULT_DEM = Path("data/raw/dem/dem_glo30_wgs84.tif")
EXPECTED_POLARISATIONS = ("VV", "VH")


def region_wkt(bbox: tuple[float, float, float, float] | list[float], margin: float) -> str:
    w, s, e, n = map(float, bbox)
    m = float(margin)
    return (f"POLYGON(({w-m} {s-m}, {e+m} {s-m}, {e+m} {n+m}, {w-m} {n+m}, "
            f"{w-m} {s-m}))")


def run_params(*, graph: Path, dem: Path, bbox, epsg, spacing: float | str, margin: float) -> dict:
    """Parameters shared by every scene in one run (content-hashed graph and DEM)."""
    graph, dem = Path(graph), Path(dem)
    if not graph.is_file():
        raise FileNotFoundError(f"SNAP graph missing: {graph}")
    if not dem.is_file():
        raise FileNotFoundError(f"DEM missing: {dem}")
    bbox_f = [float(x) for x in bbox]
    return {
        "graph": graph.as_posix(),
        "graph_sha256": sha256_file(graph),
        "dem": dem.as_posix(),
        "dem_sha256": sha256_file(dem),
        "bbox": bbox_f,
        "region": region_wkt(bbox_f, margin),
        "margin": float(margin),
        "epsg": str(epsg),
        "spacing": float(spacing),
        "polarisations": list(EXPECTED_POLARISATIONS),
    }


def processing_params(*, safe_dir: Path, graph: Path, dem: Path, bbox, epsg,
                      spacing: float | str, margin: float) -> dict:
    """Canonical parameters and content hashes that completely identify one processed scene."""
    safe_dir = Path(safe_dir)
    manifest = safe_dir / "manifest.safe"
    if not manifest.is_file():
        raise FileNotFoundError(f"SAFE manifest missing: {manifest}")
    return {
        **run_params(graph=graph, dem=dem, bbox=bbox, epsg=epsg, spacing=spacing, margin=margin),
        "scene": safe_dir.name,
        "manifest_sha256": sha256_file(manifest),
    }


def manifest_matches_run(m: dict, expected_run_params: dict) -> bool:
    p = m.get("params")
    return isinstance(p, dict) and all(p.get(k) == v for k, v in expected_run_params.items())


def cache_key(params: dict) -> str:
    return sha256_json(params)


def companion_dir(dim_path: Path) -> Path:
    return Path(dim_path).with_suffix(".data")


def manifest_path(tc_root: Path, split: str, safe_dir: Path) -> Path:
    return Path(tc_root) / split / f"{Path(safe_dir).stem}.manifest.json"


def keyed_output(tc_root: Path, split: str, safe_dir: Path, key: str) -> Path:
    return Path(tc_root) / split / f"{Path(safe_dir).stem}__{key[:16]}.dim"


def validate_completed_scene(dim_path: Path, manifest_file: Path, key: str,
                             polarisations: tuple[str, ...] = EXPECTED_POLARISATIONS) -> tuple[bool, str]:
    """Return (True, 'ok') only for a complete, matching keyed output with all companions."""
    dim_path, manifest_file = Path(dim_path), Path(manifest_file)
    if not manifest_file.is_file():
        return False, "completion manifest missing"
    try:
        m = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return False, f"completion manifest unreadable: {e}"
    if m.get("status") != "complete":
        return False, f"manifest status is {m.get('status')!r}"
    if m.get("cache_key") != key:
        return False, "cache key mismatch"
    if m.get("output_dim") != dim_path.name:
        return False, "output filename does not match manifest"
    if not dim_path.is_file() or dim_path.stat().st_size == 0:
        return False, "output .dim missing or empty"
    data_dir = companion_dir(dim_path)
    if not data_dir.is_dir():
        return False, "companion .data directory missing"
    for pol in polarisations:
        img = data_dir / f"Sigma0_{pol}.img"
        if not img.is_file() or img.stat().st_size == 0:
            return False, f"companion raster missing: {img.name}"
    return True, "ok"


def write_completion_manifest(manifest_file: Path, *, key: str, params: dict,
                              dim_path: Path) -> Path:
    payload = {
        "schema_version": 1,
        "status": "complete",
        "cache_key": key,
        "params": params,
        "output_dim": Path(dim_path).name,
        "companion_dir": companion_dir(dim_path).name,
        "companion_rasters": [f"Sigma0_{p}.img" for p in EXPECTED_POLARISATIONS],
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return atomic_write_json(manifest_file, payload)


def remove_partial_output(dim_path: Path) -> None:
    """Remove only the keyed output pair (never an arbitrary path)."""
    dim_path = Path(dim_path)
    if dim_path.exists() and dim_path.is_file():
        dim_path.unlink()
    data_dir = companion_dir(dim_path)
    if data_dir.exists() and data_dir.is_dir():
        import shutil
        shutil.rmtree(data_dir)


def resolve_manifest_scene(tc_root: Path, split: str, manifest_file: Path, *,
                           expected_run_params: dict) -> tuple[Path | None, str]:
    """Validate one discovered per-scene manifest; never trust paths outside the split folder."""
    try:
        m = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return None, f"{manifest_file.name}: unreadable ({e})"
    if m.get("status") != "complete":
        return None, f"{manifest_file.name}: incomplete status {m.get('status')!r}"
    if not manifest_matches_run(m, expected_run_params):
        return None, f"{manifest_file.name}: parameters differ from the current run (rerun the snap stage with --clean)"
    key = m.get("cache_key")
    if not isinstance(key, str) or key != cache_key(m.get("params") or {}):
        return None, f"{manifest_file.name}: cache key does not match its parameters"
    out_name = m.get("output_dim", "")
    if not out_name or Path(out_name).name != out_name or "/" in out_name or "\\" in out_name:
        return None, f"{manifest_file.name}: unsafe output filename"
    dim = Path(tc_root) / split / out_name
    if not is_within(Path(tc_root) / split, dim):
        return None, f"{manifest_file.name}: output escapes the cache folder"
    ok, why = validate_completed_scene(dim, Path(manifest_file), key)
    if not ok:
        return None, f"{manifest_file.name}: {why}"
    return dim, "ok"


def discover_scene_dims(tc_root: Path, split: str, *,
                        expected_run_params: dict) -> tuple[list[Path], list[str]]:
    """Return usable .dim files and warnings for one split.

    When any completion manifest exists the manifest set is authoritative (fail closed on
    invalid/stale entries); the legacy ``*.dim`` glob is used only when no manifest exists
    at all, and the caller must surface that provenance warning.
    """
    split_dir = Path(tc_root) / split
    manifests = sorted(split_dir.glob("*.manifest.json"))
    if manifests:
        dims, warnings = [], []
        for mf in manifests:
            dim, why = resolve_manifest_scene(tc_root, split, mf,
                                              expected_run_params=expected_run_params)
            if dim is not None:
                dims.append(dim)
            else:
                warnings.append(why)
        return dims, warnings
    legacy = sorted(d for d in split_dir.glob("*.dim") if d.is_file())
    return legacy, (["using legacy unmanifested SNAP outputs; parameter provenance not verified"]
                    if legacy else [])
