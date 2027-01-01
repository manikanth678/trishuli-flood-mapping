# Trishuli Flood Damage Mapping

Post-event geospatial ML pipeline analyzing the **26 August 2026 Trishuli–Bhote Koshi flash flood (Rasuwa District, Nepal)** from free Sentinel-1 SAR, Copernicus GLO-30 DEM, and pre-event OpenStreetMap (`ohsome` snapshot `2026-07-27`), with Copernicus EMS (`EMSR927`) used for checking only.

> **Educational prototype, not an operational tool.** Output is a multi-temporal SAR change-detection and modeled exposure product — **not** a validated flood extent, **not** confirmed damage, and produces no live alerts.

![Interactive dashboard recording showing real layer toggles, radar-unobservable and out-of-domain UNKNOWN masks, main-stem flood path, and a cut-off settlement popup](docs/figures/dashboard_demo.gif)

*Recorded from the real committed dashboard (`outputs/dashboard/index.html`) showing actual interactions: overview & legend → collapsed map → radar-unobservable `UNKNOWN` mask → outside-valley-floor `UNKNOWN` mask → main-stem corridor (geometry only) → real cut-off settlement popup (`42.23 km` before, route observation `0.29`). All building/road/bridge counts and cut-off markers represent **unconfirmed modeled exposure**, not verified damage or failure. Basemap: © OpenStreetMap contributors. Credits: Copernicus Sentinel data 2026, Copernicus WorldDEM-30, EU Copernicus EMS (EMSR927, checking only).*

---

## Features

- **Multi-temporal SAR calibration:** same-track Sentinel-1 GRD stacking (ESA SNAP σ⁰ terrain correction), robust-z change detection, and leave-one-out pre-event null calibration (`t_hi = 4.0`, target `α = 1e-3`, achieved worst LOO FAR `3.5e-4`).
- **Explicit `UNKNOWN` domain masking:** separates unassessed slopes (`HAND > 30 m`, code `253`) and radar layover/shadow/nodata halos (code `254` / `4`) from clear valley floor (`0`).
- **Fail-closed sensor & safety guards:** SHA-256 parameter-aware SNAP cache manifests, precise-orbit fail-fast, fail-closed S1/S2 calibration and fusion, bounded ZIP/archive/download validation, allowlisted `--restore`, and secret redaction.
- **Exposure & reachability scenarios:** intersects OSM buildings, roads, and bridges across threshold × mask ±1 px × bridge-policy scenarios; tracks unassessed routes (`no_pre_flood_path`), route observation fraction, and non-binding bridge policy.
- **Offline verification & prospective evaluation:** synthetic 200×200 fixture demo (`tools/offline_fixture_demo.py`), read-only doctor (`src.preflight`), Ubuntu/Windows GitHub Actions CI, and a write-once SHA-256 prospective evaluation CLI (`src/validation/prospective.py`).

## Architecture

```mermaid
flowchart LR
  S1["Sentinel-1 GRD (CDSE)<br/>same track, 4 refs + post"] --> SNAP["SNAP sigma0 TC +<br/>SHA-256 cache manifest"]
  PC["Sentinel-1 RTC (PC)<br/>cross-check only"] -.->|"failed equivalence"| DET
  DEM["Copernicus GLO-30 DEM"] --> SNAP
  DEM --> RM["HAND + Radar Mask<br/>(nodata halo = UNKNOWN)"]
  OSM["Pre-event OSM<br/>(ohsome 2026-07-27)"] --> RM
  SNAP --> CAL["Leave-one-out null calibration<br/>(target alpha = 0.001)"]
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

## Quick start (offline, ~3 min, Python 3.12)

No CDSE credentials, SNAP installation, large downloads, or GPU required. On Windows and Linux, install the CPU-only PyTorch wheel first so Linux avoids pulling CUDA wheels (verified on Windows and Linux, not macOS; on macOS, omit the `+cpu` line and run `pip install -r requirements-ci.txt` directly):

```bash
git clone https://github.com/manikanth678/trishuli-flood-mapping.git
cd trishuli-flood-mapping
python3.12 -m venv .venv && source .venv/bin/activate   # Windows CMD: py -3.12 -m venv .venv && .venv\Scripts\activate.bat
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
python -m pip install -r requirements-ci.txt
python -m src.preflight --source pc
python tools/offline_fixture_demo.py
python -m pytest tests -q
```

For full runtime dependencies, environment variables, SNAP/PC commands, flags (`--profile fast`, `--from-stage`, `--clean`, `--restore`), and all 15 pipeline stages, see [`docs/setup.md`](docs/setup.md).

## Verified historical results

Preserved hackathon baselines verified against committed JSON artifacts (reliability fixes in this branch were verified on synthetic offline fixtures and not rerun on missing raw archives):

| Component | Key result | Honest interpretation |
|---|---|---|
| Step 4 S1 detector (`detector-frozen`) | `t_hi = 4.0`; target `α = 1e-3`, achieved worst LOO FAR `3.5e-4` (mean `1.3e-4`); min detectable `0.211 km²`; **0.31 km²** flood-like, **2.29 km²** dark, **0.54 km²** bright | **Unvalidated:** `0.31 km²` water-like backscatter change is **not** confirmed flood extent. Class nulls (`>3×` rule) separate all 3 classes from 4 pre-event nulls; null check reuses `pre`. |
| EMSR927 damage-point recall (0 m) | AOI03 hold-out: `22.6% [10.8, 32.7%]` vs chance `9.1%`; AOI05: `7.9% [1.9, 17.9%]` vs chance `8.0%` | **Negative result:** indistinguishable from blob-relocation chance at 0, 30, 60, and 100 m. AOI01/02 detect nothing. |
| EMSR927 landslide polygons (proxy) | `flood_or_debris` (1–3) — AOI03: `P 0.93 / R 0.17 / IoU 0.17`; AOI05: `0.99 / 0.24 / 0.24`; `debris` (2–3) — AOI03: `0.92 / 0.17 / 0.16` | **Proxy only:** GRA products hold landslide polygons, not flood extent. |
| Sentinel-2 branch & fusion | `null_not_calibrated` (LOO FAR `1.6–5.4%` vs `α = 0.1%`; floor clear `12.4%`) | **Failed gate:** excluded from fusion; fused output is S1-only. |
| Planetary Computer RTC route | Route-equivalence verdict: **FAIL** (`3.53 vs 3.14 km²`, IoU `0.362`; bright `2.5×` vs SNAP `5.9×`; flood-like `0.05 vs 0.31 km²`) | **Cross-check only**, never the headline. |
| Water model (`smp_resnet34`, `ai-frozen`) | Pooled IoU [95% CI]: val `0.672 [0.593, 0.738]`, test `0.682 [0.565, 0.770]`, Bolivia `n=15` `0.680 [0.463, 0.801]` (3-seed `0.702 ± 0.020`) | Open water only; test shares training events. Himalayan chips: **0/20** usable. Corridor excess `0.86%` vs max null `0.76%` (**not separable**). |
| Infrastructure exposure | `556` buildings (`244–1,078`) of `189,503`; `11.8 km` motorable road (`6.4–22.0`); `20/385` bridges (`12–30`) | **Exposure only, not damage.** `~92%` of buildings (`160,971` not assessed + `13,161` unobservable) are `UNKNOWN`, not safe. |
| Hospital reachability | `4/446` modeled cut-off (`2–12`); `301` reachable; `141` no pre-flood OSM route | **Modeled scenario, no ground truth.** Bridge fail/survive axis is non-binding across all 18 scenarios. |

## Limitations

- Single SAR track (`relOrbit 85`, ascending), 30 m grid, and one post-event scene 2 days after the flood.
- No independent flood-extent ground truth exists for the 26 Aug 2026 event; Himalayan hand-labelled chips remain incomplete (`0/20`).
- Pre-event null test reuses `pre` (a calibration scene); AI vs Sentinel-2 MNDWI pseudo-reference (`P ≈ 0.5` pre and post) cannot arbitrate.
- OSM is a pre-event snapshot (`2026-07-27`); unobserved hillside road segments are never confirmed passable.
- Historical `FINAL_REPORT.md` reflects an earlier pre-Step-6/8 snapshot; see [`docs/methodology.md`](docs/methodology.md) for details.

## Documentation

| Doc | Contents |
|---|---|
| [`docs/setup.md`](docs/setup.md) | Environments, offline demo/CI, env vars, SNAP vs PC routes, 15 pipeline stages |
| [`docs/methodology.md`](docs/methodology.md) | Raster class codes, reliability/security safeguards, validation map, prospective CLI, artifact notes |
| [`docs/REPORT.pdf`](docs/REPORT.pdf) ([source](docs/REPORT.md)) | Original 6-page hackathon report |
| [`FINAL_REPORT.md`](FINAL_REPORT.md) · [`MODEL_CARD.md`](MODEL_CARD.md) | Original hackathon final report and Sen1Floods11 model card |
| [`docs/validation_log.md`](docs/validation_log.md) · [`docs/step3_outcome.md`](docs/step3_outcome.md) · [`docs/ems_inventory.md`](docs/ems_inventory.md) | Dated validation history, Step 3 exploratory outcome, EMSR927 inventory |
| [`docs/qa_sheet.md`](docs/qa_sheet.md) · [`docs/judges_day.md`](docs/judges_day.md) · [`docs/demo_script.md`](docs/demo_script.md) | Judging Q&A, stage timings & fallbacks, 3-minute demo script |

## Credits & licences

- Contains modified Copernicus Sentinel data 2026.
- Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
- © OpenStreetMap contributors.
- European Union, Copernicus Emergency Management Service data (EMSR927, checking only).

Educational prototype, not an operational tool. Code: MIT ([`LICENSE`](LICENSE)). Data retain their own licences; full details in [`ATTRIBUTION.md`](ATTRIBUTION.md).
