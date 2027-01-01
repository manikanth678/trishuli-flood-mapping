# Setup, Offline Verification & Pipeline Workflow

Full environment setup, offline verification, environment variables, and end-to-end execution commands for **Trishuli Flood Damage Mapping**. For quick orientation, start at [`README.md`](../README.md). For runtime timings and live-demo fallbacks, see [`judges_day.md`](judges_day.md).

Tested runtime: **Python 3.12** (pinned in [`.python-version`](../.python-version)), Windows 10/11 or Linux, 16 GB RAM.

---

## 1. Environments & dependency files

| File | Purpose |
|---|---|
| [`requirements.txt`](../requirements.txt) | Canonical exact pins for the full runtime stack (geospatial, ML/PyTorch, STAC, report tools). Omits optional `pyrosm` (requires MSVC build tools on Windows; legacy PBF helper only). |
| [`requirements_win.txt`](../requirements_win.txt) | Windows pointer (`-r requirements.txt`) so Windows and Linux pins cannot drift. |
| [`requirements-ci.txt`](../requirements-ci.txt) | Minimal pinned subset for offline tests, compile checks, and CI (includes `torch==2.14.1`, `rioxarray==0.23.0`, `xarray==2026.9.0`; excludes SNAP, notebooks, `torchvision`, `segmentation-models-pytorch`, and report extras). |

### Minimal offline environment (CI & tests — no credentials, no downloads, no GPU)

Install CPU-only PyTorch first on Windows and Linux so Linux does not pull CUDA wheels from PyPI, then install `requirements-ci.txt`. The `torch==2.14.1+cpu` wheel command below is **verified on Windows and Linux, not macOS** (macOS is not tested in CI; omit the `+cpu` line and run `python -m pip install -r requirements-ci.txt` directly for `torch==2.14.1`).

**Windows CMD**

```cmd
git clone https://github.com/manikanth678/trishuli-flood-mapping.git
cd trishuli-flood-mapping
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
python -m pip install -r requirements-ci.txt
```

**Linux** (verified in CI; not macOS)

```bash
git clone https://github.com/manikanth678/trishuli-flood-mapping.git
cd trishuli-flood-mapping
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
python -m pip install -r requirements-ci.txt
```

### Full runtime environment (training, Sentinel-2, reports)

- **Windows:** `python -m pip install -r requirements_win.txt`
- **Linux / macOS:** `python -m pip install -r requirements.txt`

---

## 2. Offline checks & synthetic fixture demo

All three checks run without CDSE credentials, SNAP, raw archives, or a GPU, and never touch historical outputs:

```bash
python -m src.preflight --source pc     # Read-only doctor: Python, packages, disk, local data
python tools/offline_fixture_demo.py    # Synthetic 200x200 grid exercising fail-closed states
python -m pytest tests -q               # Full offline suite (data-dependent tests skip if absent)
```

What `tools/offline_fixture_demo.py` verifies in a temporary directory:
- `radar_mask` marks finite pixels bordering DEM nodata as `4` (`UNKNOWN`), not `0` (clear).
- `detect` with missing calibration writes `uncalibrated` (no change classes).
- `detect` with a missed false-alarm target writes `calibration_target_not_met` (no change classes).
- `s2_detect` with a failing leave-one-out null writes `null_not_calibrated` (`0.0 km²`).
- `fuse` refuses uncalibrated S2 and produces S1-only output (`fused_equals_s1=True`).

GitHub Actions (`.github/workflows/offline-tests.yml`) runs these exact two-step CPU-only install commands, `compileall -q src tools`, non-blocking `src.preflight --source pc --json`, and `pytest tests -q` on both `ubuntu-latest` and `windows-latest`.

---

## 3. Environment variables (read from environment only; never commit secrets)

| Variable | Required for | Read by |
|---|---|---|
| `COPERNICUS_USER`, `COPERNICUS_PASS` | SNAP route: Sentinel-1 GRD download from Copernicus Data Space Ecosystem (<https://dataspace.copernicus.eu/>) | `src/preflight.py`, `src/run.py`, `src/fetch/fetch_sentinel1.py` |
| `GPT` | SNAP route only if ESA SNAP `gpt` is not on `PATH` or at `C:\Program Files\esa-snap\bin\gpt.exe` | `src/preflight.py`, `src/processing/s1_preprocess.py` |
| `OHSOME_API_KEY` | Optional: exact pre-event OSM snapshot via ohsome (otherwise dated Geofabrik Nepal extract) | `src/download/fetch_osm.py` |
| `CHROME` | Optional: Chrome/Edge binary path for headless screenshots / PDF page gate | `src/report/pdf_gate.py`, `tools/screenshot.py` |

- **Windows CMD:** `set "COPERNICUS_USER=you@example.com"` and `set "COPERNICUS_PASS=..."`
- **Linux / macOS:** `export COPERNICUS_USER="you@example.com"` and `export COPERNICUS_PASS="..."`

---

## 4. Full pipeline routes & flags (`python -m src.run`)

| Route | Command | Requirements & status |
|---|---|---|
| **SNAP (headline)** | `python -m src.run --bbox 84.95,27.80,85.55,28.35 --event-date 2026-08-26 --name trishuli --profile fast --clean` | CDSE login, ESA SNAP `gpt`, ~40 GB free disk. Cached-archive laptop timing: `1,578 s` ([`outputs/step11_snap_timings.json`](../outputs/step11_snap_timings.json)). |
| **PC RTC (cross-check only)** | Add `--s1-source pc` | No CDSE login, no SNAP, ~5 GB free disk. **Failed** pre-registered equivalence test (`outputs/validation/route_equivalence.json`); always labelled cross-check only. Timing breakdown: [`judges_day.md`](judges_day.md). |

Flags:
- `--profile fast` — skips Sentinel-2, threshold-sensitivity runs, and AI inference while retaining null calibration.
- `--from-stage <name>` — validates `<name>` against the route/profile and resumes using existing `selection.json`.
- `--clean` — archives prior run state to a collision-safe `runs/<stamp>/` folder (never moves `models/`).
- `--restore runs/<stamp>` — validates every archive entry against an allowlist (rejects symlinks and traversal) before restoring.

`./run_all.sh` is a thin bash wrapper delegating to `python -m src.run`.

---

## 5. Pipeline stages (`src/run.py`)

| # | Stage | Module | Route | Key outputs |
|---|---|---|---|---|
| 1 | `select_s1` | `src.fetch.select_s1` | both | `data/raw/sentinel1/selection.json` (single relative orbit/pass, up to 4 refs + post) |
| 2 | `fetch_s1` | `src.fetch.fetch_sentinel1` | SNAP | `data/raw/sentinel1/<split>/*.zip` (bounded streaming downloads) |
| 3 | `unzip_s1` | `src.run.unzip_s1` | SNAP | `*.SAFE` (traversal/symlink/bomb/size-verified extraction) |
| 4 | `check_stack` | `src.processing.check_stack` | SNAP | Fatal orbit/pass checks; time-of-day & mixed-platform warnings |
| 5 | `osm` | `src.download.fetch_osm` | both | `data/raw/osm/*.geojson`, `manifest.json` |
| 6 | `dem` | `src.fetch.fetch_dem` | both | `data/raw/dem/dem_glo30_wgs84.tif` (Copernicus GLO-30) |
| 7 | `snap` / `grid` | `src.processing.s1_preprocess`, `s1_to_grid` | SNAP | Keyed σ⁰ TC `.dim` + completion manifests; 30 m UTM VV/VH dB rasters |
| 7' | `pc_stack` | `src.processing.pc_stack` | PC | Same 30 m raster layout from RTC γ⁰ (cross-check only) |
| 8 | `geometry`, `hand`, `radar_mask` | `src.analysis.*` | both | Look geometry, `hand_30m.tif`, `radar_mask_30m.tif` |
| 9 | `null_calibration` | `src.analysis.calibrate_null` | both (≥3 refs) | `outputs/diagnostics/step4_null_calibration.json` |
| 10 | `detect` | `src.analysis.detect` | both | `detect_class_30m.tif`, `outputs/diagnostics/detect_<track>.json` |
| 11 | `s2_search`, `s2_ingest`, `s2_detect` | `src.fetch` / `processing` / `analysis` | full | Gated Sentinel-2 optical branch (`null_not_calibrated` on Trishuli) |
| 12 | `fuse` | `src.analysis.fuse` | both | `fused_class_30m.tif`, `outputs/diagnostics/fusion.json` |
| 13 | `sens_masks`, `ai_scenes` | `tools/make_sens_masks.py`, `src.modeling.predict_scene` | full | Sensitivity masks; AI water probability (SNAP route) |
| 14 | `damage`, `cutoff` | `src.processing.damage_v2`, `cutoff_v2` | both | `outputs/impact_summary.json`, `outputs/cutoff_settlements.json` |
| 15 | `dashboard`, `situation_map`, `report` | `src.report.*`, `tools/make_situation_map.py` | both | `outputs/dashboard/index.html`, `outputs/reports/situation_report_{EN,NE}.md` |

Standalone scripts outside `src/run.py`: class-level nulls (`tools/class_nulls.py`), EMSR927 check (`src/validation/emsr927_validate.py`), 6-page report (`tools/build_report.py`), water-model training/evaluation (`src/modeling/train_segmentation.py`, `evaluate.py`), Himalayan chip tooling (`tools/chip_windows.py`, `make_himalaya_chips.py`, `label_chips.py`, `himalaya_path2.py`), and the prospective evaluation CLI (`src/validation/prospective.py`).
