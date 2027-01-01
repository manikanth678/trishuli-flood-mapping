"""Read-only environment preflight / doctor for the pipeline.

    python -m src.preflight --source snap|pc [--json] [--write outputs/diagnostics/preflight.json]

Reports Python, required/optional packages, SNAP/credentials, disk space and data presence.
No secrets are printed or written.  Exit code 1 when a required check for the chosen route fails.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path

from src.safety import atomic_write_json, redact_secrets

REQUIRED_MODULES = ["numpy", "pandas", "scipy", "shapely", "pyproj", "rasterio", "geopandas",
                    "networkx", "requests", "folium"]
OPTIONAL_MODULES = ["pyogrio", "fiona", "rioxarray", "xarray", "skimage", "sklearn",
                    "matplotlib", "torch", "torchvision", "segmentation_models_pytorch",
                    "pystac_client", "planetary_computer", "odc.stac", "markdown", "pypdf",
                    "pysheds", "pptx", "osmium", "pyrosm"]


def gpt_path() -> str | None:
    for c in (os.environ.get("GPT"), shutil.which("gpt"), r"C:\Program Files\esa-snap\bin\gpt.exe"):
        if c and Path(c).exists():
            return str(c)
    return None


def _module_ok(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def run_preflight(source: str = "snap", *, cwd: Path | None = None, min_free_gb: float | None = None) -> dict:
    cwd = Path(cwd or Path.cwd())
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str, required: bool = True):
        checks.append({"name": name, "ok": bool(ok), "required": bool(required), "detail": detail})

    py_ok = sys.version_info >= (3, 10)
    add("python", py_ok, f"{platform.python_version()} (tested with 3.12; >=3.10 required)")
    if sys.version_info < (3, 12):
        add("python_recommended", False, "Python 3.12 is the pinned/tested runtime", required=False)

    missing = [m for m in REQUIRED_MODULES if not _module_ok(m)]
    add("python_packages", not missing,
        "all required packages importable" if not missing else f"missing required modules: {missing}")
    optional_missing = [m for m in OPTIONAL_MODULES if not _module_ok(m)]
    add("optional_packages", True,
        "all optional packages present" if not optional_missing else f"optional modules absent: {optional_missing}",
        required=False)
    add("pyrosm_optional", _module_ok("pyrosm"),
        "pyrosm present" if _module_ok("pyrosm") else
        "pyrosm absent (optional: legacy OSM PBF helper only; ohsome/pre-downloaded GeoJSON routes do not need it)",
        required=False)
    add("git", bool(shutil.which("git")), "git on PATH" if shutil.which("git") else "git not found", required=False)

    need = min_free_gb if min_free_gb is not None else (40.0 if source == "snap" else 5.0)
    try:
        free_gb = shutil.disk_usage(cwd).free / 1e9
        add("disk_space", free_gb >= need, f"{free_gb:.1f} GB free; {need:g} GB needed for {source} route")
    except OSError as e:
        add("disk_space", False, f"cannot inspect disk: {e}")

    if source == "snap":
        g = gpt_path()
        add("snap_gpt", bool(g), f"SNAP gpt found: {g}" if g else "SNAP gpt not found (set GPT or use --s1-source pc)")
        missing_env = [v for v in ("COPERNICUS_USER", "COPERNICUS_PASS") if not os.environ.get(v)]
        add("cdse_credentials", not missing_env,
            "COPERNICUS_USER / COPERNICUS_PASS set" if not missing_env else
            f"missing environment variables: {missing_env} (use --s1-source pc for cross-check-only route)")
    else:
        add("pc_route_scope", True, "PC RTC route is cross-check only; no CDSE credentials or SNAP required",
            required=False)

    data_checks = {
        "selection": cwd / "data/raw/sentinel1/selection.json",
        "osm_roads": cwd / "data/raw/osm/roads.geojson",
        "dem": cwd / "data/raw/dem/dem_glo30_wgs84.tif",
        "processed_detect": cwd / "data/processed/detect_class_30m.tif",
    }
    present = [k for k, p in data_checks.items() if p.exists()]
    add("local_data", True, f"present: {present or 'none'} (raw data are gitignored and downloaded on demand)",
        required=False)

    ok = all(c["ok"] for c in checks if c["required"])
    return {"ok": ok, "source": source, "checks": checks,
            "warnings": [c["name"] for c in checks if not c["ok"] and not c["required"]]}


def format_text(result: dict) -> str:
    lines = [f"Preflight ({result['source']} route): {'OK' if result['ok'] else 'FAILED'}"]
    for c in result["checks"]:
        mark = "OK  " if c["ok"] else ("FAIL" if c["required"] else "WARN")
        lines.append(f"  [{mark}] {c['name']}: {c['detail']}")
    return redact_secrets("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Environment preflight / doctor")
    ap.add_argument("--source", choices=["snap", "pc"], default="snap")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", help="write the JSON report to this path")
    ap.add_argument("--min-free-gb", type=float, default=None)
    a = ap.parse_args()
    res = run_preflight(a.source, min_free_gb=a.min_free_gb)
    if a.write:
        atomic_write_json(Path(a.write), res)
    print(json.dumps(res, indent=2) if a.json else format_text(res))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
