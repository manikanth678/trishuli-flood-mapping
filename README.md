# Trishuli Flood Damage Mapping

**Track B — Multimodal AI Hackathon 2026 (reliability & reproducibility review)**

> **Original hackathon deliverables (preserved intact):** [`docs/REPORT.pdf`](docs/REPORT.pdf) (`docs/REPORT.md`), [`FINAL_REPORT.md`](FINAL_REPORT.md), [`MODEL_CARD.md`](MODEL_CARD.md), [`docs/validation_log.md`](docs/validation_log.md), [`docs/step3_outcome.md`](docs/step3_outcome.md), [`docs/qa_sheet.md`](docs/qa_sheet.md), [`docs/judges_day.md`](docs/judges_day.md).

Reproducible geospatial ML pipeline investigating the **26 August 2026 Trishuli–Bhote Koshi flash flood (Rasuwa District, Nepal)** using free Sentinel-1 SAR, Copernicus GLO-30 DEM, pre-event OpenStreetMap (`ohsome` snapshot `2026-07-27`), and Copernicus EMS Rapid Mapping (`EMSR927`, checking only). Code licence: MIT ([`LICENSE`](LICENSE)). Data credits & licences: [`ATTRIBUTION.md`](ATTRIBUTION.md).

> **Honest status.** Educational prototype, not an operational tool. It is **not** a validated flood-extent product and produces no live alerts. The historical Sentinel-1 SNAP change detector (frozen at git tag `detector-frozen`) flags **0.31 km²** of water-like backscatter change (*not* confirmed flood extent) plus **2.29 km²** dark and **0.54 km²** bright surface change on a 199.9 km² valley floor (`HAND ≤ 30 m`). EMSR927 damage-point recall is indistinguishable from chance in both scored AOIs; EMSR927 landslide polygons are not flood ground truth; Sentinel-2 optical null calibration failed (`null_not_calibrated`, leaving fused output S1-only); the Planetary Computer RTC route failed equivalence and remains cross-check only; a Sen1Floods11 water model is not separable from pre-event nulls on the corridor; and ~92% of buildings are **UNKNOWN** (outside the assessed or radar-observable floor), not safe.

---

## Problem & architecture

Post-event flood mapping in steep Himalayan gorges fails silently unless radar geometry, multi-temporal null calibration, sensor cross-checks, and unassessed domains are treated as first-class outputs. This pipeline enforces same-track multi-temporal SAR stacking, leave-one-out false-alarm calibration, explicit `UNKNOWN` raster codes (`253` not assessed, `254` radar-unobservable, `255` no data), and fail-closed gates.

```mermaid
flowchart LR
  S1["Sentinel-1 GRD (CDSE)<br/>same track, 4 refs + post"] --> SNAP["SNAP sigma0 TC +<br/>SHA-256 cache manifest"]
  PC["Sentinel-1 RTC (PC)<br/>cross-check only"] -.->|"failed equivalence"| DET
  DEM["Copernicus GLO-30 DEM"] --> SNAP
  DEM --> RM["HAND + Radar Mask<br/>(nodata halo = UNKNOWN)"]
  OSM["Pre-event OSM<br/>(ohsome 2026-07-27)"] --> RM
  SNAP --> CAL["Leave-one-out null calibration<br/>(alpha = 0.001)"]
  RM --> CAL
  CAL --> DET["S1 robust-z detector<br/>(fail-closed if uncalibrated)"]
  S2["Sentinel-2 L2A<br/>(full profile)"] --> S2G["S2 null gate<br/>(null_not_calibrated)"]
  DET --> FUSE["Fusion (S1-only when S2 fails)"]
  S2G -.->|"excluded"| FUSE
  FUSE --> IMP["Exposure & hospital cut-off<br/>(exposure != damage)"]
  OSM --> IMP
  IMP --> OUT["Dashboard & EN/NE reports"]
  PROSP["Prospective protocol<br/>(SHA-256 freeze/verify/eval)"] -.->|"future independent labels"| DET
```

**Detector raster classes** (`detect_class_30m.tif`, `fused_class_30m.tif`):
- `0` no change on assessed floor · `1` flood-like (water-like backscatter change, not confirmed open water) · `2` surface change (dark) · `3` surface change (bright)
- `253` not assessed (above `HAND ≤ 30 m` floor, or all valid pixels when calibration fails closed) · `254` radar-unobservable (layover, shadow, cast shadow, poor/undefined LIA) · `255` no data.

---

## 3-minute offline demo (no credentials, no downloads, no GPU)

Tested with Python **3.12** (see [`.python-version`](.python-version)). Works on Windows CMD and Linux/macOS using the pinned dependencies in [`requirements.txt`](requirements.txt) (or the lighter offline CI subset [`requirements-ci.txt`](requirements-ci.txt)).

### Windows CMD

```cmd
git clone https://github.com/manikanth678/trishuli-flood-mapping.git
cd trishuli-flood-mapping
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
pip install -r requirements-ci.txt
python -m src.preflight --source pc
python tools\offline_fixture_demo.py
python -m pytest tests -q
```

### Linux / macOS

```bash
git clone https://github.com/manikanth678/trishuli-flood-mapping.git
cd trishuli-flood-mapping
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
pip install -r requirements-ci.txt
python -m src.preflight --source pc
python tools/offline_fixture_demo.py
python -m pytest tests -q
```

What each step does:
1. `python -m src.preflight --source pc` — read-only doctor checking Python, dependencies, disk space, optional `pyrosm`, and local data presence without printing secrets.
2. `python tools/offline_fixture_demo.py` — builds a synthetic 200×200 grid in a temp folder and verifies fail-closed behaviour (radar nodata halo marked `UNKNOWN`, missing/failed S1 calibration, failed S2 null calibration, and S1-only fusion) without touching historical outputs.
3. `python -m pytest tests -q` — runs the offline test suite (data/torch-dependent tests skip cleanly when absent).

For the full runtime stack (including `torch`, `segmentation-models-pytorch`, report builders, and STAC clients):
- Windows: `pip install -r requirements_win.txt` (references [`requirements.txt`](requirements.txt) directly so pins cannot drift; omits optional `pyrosm`, which requires MSVC build tools).
- Linux/macOS: `pip install -r requirements.txt`.

---

## Key historical results & negative results

All metrics below are preserved historical hackathon baselines verified against committed JSON artifacts. Code reliability fixes in this review were **not** rerun on missing raw Sentinel-1 archives and claim no new event numbers.

| Area | Metric | Historical Value | Honest Interpretation / Status |
|---|---|---|---|
| Water model (`smp_resnet34`, Sen1Floods11) | Pooled IoU [95% chip CI] | Val **0.672** [0.593, 0.738]; Test **0.682** [0.565, 0.770]; Bolivia (n=15) **0.680** [0.463, 0.801] | Open water only; test chips share training events. Bolivia is the only unseen-region split (wide CI; 3-seed mean `0.702 ± 0.020`). Baseline old checkpoint: val `0.575`, test `0.612`, Bolivia `0.666`. |
| Himalayan labelled chips | Usable chips | **0 of 20** pre-registered | Incomplete, not evaluated. Clear-sky scan kept 0/20 at ≥70% clear; path-2 clear-pixel amendment logged before labelling. |
| AI corridor test (prediction-only) | Main − tributary predicted-water excess | **0.86%** vs max null **0.76%** (1.13×) | **Negative result:** not separable from pre-event nulls. Does not independently confirm flooding. |
| AI vs Sentinel-2 MNDWI | Pseudo-reference IoU / P / R | Post `0.06 / 0.51 / 0.07` (n=31,000); Pre `0.03 / 0.49 / 0.03` (n=22,127) | Cannot arbitrate (agreement, not accuracy; precision ≈ 0.5 on both pre and post). |
| Step 4 S1 detector (`detector-frozen`) | `t_hi`, target vs achieved FAR, areas | `t_hi=4.0`; target `α=1e-3`, achieved worst LOO FAR `3.5e-4` (mean `1.3e-4`); seed `1.09e-2` vs gate `1.05e-3`; min detectable `0.211 km²`; **0.31 km²** flood-like, **2.29 km²** dark, **0.54 km²** bright | **Unvalidated:** 0.31 km² water-like backscatter change is **NOT confirmed flood extent**. Pre-event null check reuses a calibration scene (`pre`). |
| Class-level nulls (>3× rule) | Event vs max leave-one-out null (km²) | Flood-like `0.306 vs 0.0144` (21.2×); dark `2.294 vs 0.0396` (57.9×); bright `0.542 vs 0.0918` (5.9×) | Separable from the four pre-event nulls, yet neither the AI water model nor S2 confirms open water. |
| EMSR927 damage-point recall (0 m) | Assessed domain [95% block CI] vs chance | AOI03 hold-out: **22.6%** [10.8, 32.7%] vs **9.1%**; AOI05: **7.9%** [1.9, 17.9%] vs **8.0%** | **Negative result:** indistinguishable from blob-relocation chance at 0, 30, 60, and 100 m in both AOIs. AOI01/AOI02 detect nothing. |
| EMSR927 landslide polygons | Strict P / R / IoU (proxy only) | `flood_or_debris` (classes 1–3) — AOI03: `0.93 / 0.17 / 0.17`; AOI05: `0.99 / 0.24 / 0.24`; AOI01/02: `0`. `debris` only (2–3) — AOI03: `0.92 / 0.17 / 0.16`; AOI05: `0.99 / 0.20 / 0.20` | **Proxy only:** GRA products contain landslide polygons and damage points, **not** flood extent. VH exceedances: `9.9%` on polygons vs `0.01%` off polygons. |
| Sentinel-2 optical & fusion | Calibration status | `null_not_calibrated` (FAR max `1.6–5.4%` vs `α=0.1%`; floor clear `12.4%`) | **Failed gate:** S2 contributes nothing; fused product equals S1-only. |
| Planetary Computer RTC route | Route-equivalence test | Verdict: **FAIL** (flagged `3.53 vs 3.14 km²`, IoU `0.362`; bright class `2.5×` vs SNAP `5.9×`; flood-like `0.05 vs 0.31 km²`) | **Cross-check only**, never the headline. Fixed −16/−22 dB gates suit σ⁰, not brighter γ⁰. |
| Infrastructure exposure | Buildings, roads, bridges | **556** buildings (range `244–1,078`) of `189,503` (6 flood-like, 550 surface change); `11.8 km` motorable road (`6.4–22.0`); **20** of `385` bridges (`12–30`) | **Exposure only, not damage.** `160,971` not assessed + `13,161` unobservable ≈ **92% UNKNOWN**, not clear. Bridges are exposed, not failed. |
| Hospital reachability | Settlements cut off (modeled) | **4** of `446` (range `2–12`); `301` reachable; `141` no pre-flood route | **Modeled scenario, no cut-off ground truth.** Bridge fail/survive axis is non-binding across all 18 sensitivity scenarios. |

---

## Full pipeline reproducibility (SNAP headline vs PC cross-check)

### Environment variables (read from environment only; never commit secrets)

| Variable | Needed for | Read by |
|---|---|---|
| `COPERNICUS_USER`, `COPERNICUS_PASS` | SNAP route: CDSE Sentinel-1 GRD download (free account at <https://dataspace.copernicus.eu/>) | `src/preflight.py`, `src/run.py`, `src/fetch/fetch_sentinel1.py` |
| `GPT` | SNAP route if ESA SNAP `gpt` is not on `PATH` or at `C:\Program Files\esa-snap\bin\gpt.exe` | `src/preflight.py`, `src/processing/s1_preprocess.py` |
| `OHSOME_API_KEY` | Optional: exact pre-event OSM snapshot via ohsome (otherwise dated Geofabrik extract) | `src/download/fetch_osm.py` |
| `CHROME` | Optional: Chrome/Edge binary path for headless screenshots / PDF gate | `src/report/pdf_gate.py`, `tools/screenshot.py` |

- Windows CMD: `set "COPERNICUS_USER=you@example.com"` and `set "COPERNICUS_PASS=..."`
- Linux/macOS: `export COPERNICUS_USER="you@example.com"` and `export COPERNICUS_PASS="..."`

### Routes & commands

| Route | Command | Requirements & status |
|---|---|---|
| **SNAP (headline)** | `python -m src.run --bbox 84.95,27.80,85.55,28.35 --event-date 2026-08-26 --name trishuli --profile fast --clean` | CDSE login, ESA SNAP `gpt`, ~40 GB free disk. Recorded clean-clone run with cached S1 archives: `1,578 s` ([`outputs/step11_snap_timings.json`](outputs/step11_snap_timings.json)). |
| **PC RTC (cross-check only)** | add `--s1-source pc` | No CDSE login, no SNAP, ~5 GB free disk. **Failed equivalence test**; always labelled cross-check only. `14–18 min` on 4 CPU cores ([`outputs/validation/dry_runs.json`](outputs/validation/dry_runs.json)). |

Useful flags:
- `--profile fast` skips Sentinel-2, threshold sensitivity runs, and AI inference while retaining null calibration.
- `--from-stage <name>` validates the stage name against the route/profile and resumes using existing `selection.json` (fails cleanly if missing or invalid).
- `--clean` moves any existing run state to a collision-safe `runs/<stamp>/` archive (never moves `models/`).
- `--restore runs/<stamp>` validates every archive entry against an allowlist (rejects symlinks and traversal) before moving anything.

### Pipeline stages (`src/run.py`)

`select_s1` → (`fetch_s1` → `unzip_s1` → `check_stack`) → `osm` → `dem` → (`snap` → `grid` | `pc_stack`) → `geometry` → `hand` → `radar_mask` → `null_calibration` (≥3 refs) → `detect` → (full: `s2_search` → `s2_ingest` → `s2_detect`) → `fuse` → (full: `sens_masks`, `ai_scenes` on SNAP) → `damage` → `cutoff` → `dashboard` → `situation_map` → `report`.

---

## Prospective evaluation protocol (future independent datasets)

Because the Trishuli event lacks independent flood-extent ground truth, no detector tuning is performed on `EMSR927`. [`src/validation/prospective.py`](src/validation/prospective.py) implements a write-once SHA-256-sealed protocol for future prospective evaluation:

```bash
python -m src.validation.prospective freeze --protocol protocol.json --out frozen.json
python -m src.validation.prospective verify --frozen frozen.json
python -m src.validation.prospective evaluate --frozen frozen.json --observations obs.json --out result.json
```

Any missing field, SHA-256 mismatch, reported deviation, duplicate unit, insufficient units/clusters, or undefined metric fails closed with `status="invalid"` and no success verdict.

---

## Reliability improvements & known limits

Fixed in this reliability review (verified offline with synthetic tests and `tools/offline_fixture_demo.py`):
- **Parameter-aware SNAP cache** (`src/processing/snap_cache.py`, `s1_preprocess.py`, `s1_to_grid.py`): replaces the old filename-only skip with SHA-256 cache keys over graph, DEM, SAFE manifest, bbox, EPSG, spacing, and margin, completion manifests, companion raster checks, and partial-output cleanup.
- **Precise-orbit fail-fast** (`graphs/s1_grd_sigma0_tc.xml`): `Apply-Orbit-File` `continueOnFail` set to `false`.
- **Fail-closed calibration & fusion** (`src/analysis/gates.py`, `detect.py`, `s2_detect.py`, `fuse.py`): missing/malformed/mismatched calibration writes `uncalibrated`; missed target writes `calibration_target_not_met`; uncalibrated S2 is excluded.
- **Radar-mask nodata halo** (`src/analysis/radar_mask.py`): finite pixels bordering DEM nodata are marked `4` (UNKNOWN), not `0` (clear).
- **Safety & CI** (`src/safety.py`, `src/run.py`, `fetch_emsr927.py`, `fetch_dem.py`, `fetch_sentinel1.py`, `.github/workflows/offline-tests.yml`): atomic writes, traversal/symlink/bomb/partial-extraction ZIP guards, streaming download caps, allowlisted restore paths, secret redaction, pinned `requirements*.txt`, and Ubuntu/Windows offline CI.

Remaining real limits:
- Single SAR track (`relOrbit 85`, ascending) and 30 m grid; narrow gorges and fast-draining floods (<2 days) limit observability.
- No independent flood-extent ground truth exists for the 26 Aug 2026 event; Himalayan hand-labelled chips remain 0/20 usable.
- Pre-event null test in historical outputs reuses `pre`, which was also in the calibration set.
- `FINAL_REPORT.md` preserves an earlier pre-Step-6/8 snapshot (`3` flooded buildings, `379` reachable settlements, val IoU `0.523`); canonical current artifacts are `outputs/impact_summary.json`, `outputs/cutoff_settlements.json`, and `outputs/ai/smp_resnet34/metrics.json`.
- Committed historical figures `outputs/figures/01_flood_mask.png`, `03_backscatter_change.png`, `06_emsr927_validation.png`, and `docs/figures/dashboard.png` reflect stale pre-rebuild or buggy plots; refer to `outputs/figures/bidur_pre_vv.png`, `bidur_post_vv.png`, `step3_profile_event.png`, `emsr927_AOI03_overlay.png`, `cutoff_map.png`, `outputs/diagnostics/step4_detect_overview.png`, and `docs/figures/scenario_range.png` instead.
- `src/processing/flood_detect_v2.py` stays deprecated only for unit tests importing `lee_filter_db` and `otsu_or_fallback`.
- Tracked repository size is ~230 MB (396 tracked files at `9cc84a7`), dominated by committed model checkpoints (`outputs/ai/smp_resnet34/model.pt` 97.9 MB, `models/flood_unet_resnet34_fp16.pt` 49.0 MB), `outputs/presentation.pptx` (13.5 MB), and PNG figures. Raw Sentinel-1, DEM, OSM, and EMSR927 archives remain gitignored.

---

## Attribution & licences

- Contains modified Copernicus Sentinel data 2026.
- Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
- © OpenStreetMap contributors.
- European Union, Copernicus Emergency Management Service data (EMSR927, checking only).

Educational prototype, not an operational tool. Code: MIT ([`LICENSE`](LICENSE)). Data retain their own licences; full details in [`ATTRIBUTION.md`](ATTRIBUTION.md).
