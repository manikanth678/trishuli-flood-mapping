# Methodology, Reliability Safeguards & Evaluation Protocol

Concise reference for raster semantics, engineering safeguards, validation artifacts, and prospective evaluation. Original hackathon scientific narratives are preserved intact in [`../FINAL_REPORT.md`](../FINAL_REPORT.md), [`REPORT.pdf`](REPORT.pdf), [`../MODEL_CARD.md`](../MODEL_CARD.md), [`validation_log.md`](validation_log.md), [`step3_outcome.md`](step3_outcome.md), and [`qa_sheet.md`](qa_sheet.md).

---

## 1. Raster class semantics

Codes written to `detect_class_30m.tif` and `fused_class_30m.tif`:

| Code | Label | Domain status | Meaning |
|---|---|---|---|
| `0` | No change on assessed floor | Assessed | Valley floor (`HAND ≤ 30 m`), radar-observable, no patch exceeding thresholds. |
| `1` | Flood-like | Detected (unvalidated) | Both VV and VH robust z below `−t_hi` with post backscatter below fixed gates (`−16/−22 dB`). Water-like backscatter change, **not** confirmed open water. |
| `2` | Surface change (dark) | Detected (unvalidated) | VH robust z below `−t_hi` on non-water pixels (descriptive; debris, sediment, or scars). |
| `3` | Surface change (bright) | Detected (unvalidated) | Combined VV/VH robust z above `+t_hi` (includes isolated far-north high-elevation false detections). |
| `253` | Not assessed | `UNKNOWN` | Outside the `HAND ≤ 30 m` floor, or all valid pixels when calibration fails closed. Never counted as clear/safe. |
| `254` | Radar-unobservable | `UNKNOWN` | Layover, shadow, cast shadow, poor/undefined local incidence angle, or DEM-nodata boundary halo. |
| `255` | No data | Missing | Outside raster coverage or missing DEM/SAR input. |

---

## 2. Reliability & safety safeguards

These code-level hardening changes govern future runs and were verified on synthetic offline fixtures. Historical hackathon outputs and frozen git tags (`detector-frozen`, `ai-frozen`, `s2-frozen*`, `step3-frozen`, `v0-baseline`, `v1.0-submission`, `v2.0`) were **not** modified or rerun on missing raw archives.

- **Parameter-aware SNAP caching (`src/processing/snap_cache.py`, `s1_preprocess.py`, `s1_to_grid.py`):** Replaces filename-only skipping with SHA-256 keys covering graph XML, DEM, SAFE `manifest.safe`, bbox, margin, EPSG, spacing, and polarisations. Enforces atomic completion manifests and non-empty `Sigma0_VV.img` / `Sigma0_VH.img` companions, removes partial/interrupted outputs, and falls back to legacy unmanifested `.dim` folders only with an explicit warning when zero manifests exist.
- **Precise-orbit fail-fast (`graphs/s1_grd_sigma0_tc.xml`):** Sets `Apply-Orbit-File` `continueOnFail=false` so SNAP cannot silently geocode without precise orbit files.
- **Fail-closed calibration & fusion (`src/analysis/gates.py`, `detect.py`, `s2_detect.py`, `fuse.py`):** Missing, malformed, or mismatched calibration files emit `uncalibrated` with no change classes (`253`, never `0`). Missed false-alarm targets emit `calibration_target_not_met`. Non-calibrated S2 is excluded so fusion remains S1-only; a calibrated `change_detected` S2 run missing its raster fails fatally.
- **Radar-mask boundary safety (`src/analysis/radar_mask.py`):** Finite DEM pixels bordering DEM nodata produce undefined gradients and are marked code `4` (poor/undefined LIA = `UNKNOWN`), not `0` (clear).
- **Archive, ZIP, download & log safety (`src/safety.py`, `src/run.py`, `src/download/fetch_emsr927.py`, `src/fetch/fetch_dem.py`, `src/fetch/fetch_sentinel1.py`):** Atomic text/JSON writes, allowlisted `--restore` entries (rejects traversal and symlinks), bounded ZIP validation/extraction (traversal, absolute paths, symlinks, compression ratio, partial-extract cleanup), streaming download size caps, collision-safe `runs/<stamp>/` archiving, strict `--from-stage` validation, `profile` mismatch refusal in `refuse_dirty`, and best-effort secret redaction.
- **Impact & reporting clarity (`src/processing/cutoff_v2.py`, `damage_v2.py`, `src/report/textbits.py`, `dashboard.py`, `situation_report.py`):** Explicit `flood_like` / `other_surface_change` values (legacy aliases retained), per-tolerance motorable road counts, `route_observation` (`full`/`partial`/`none`) and `reachability_confirmed` flags, and `bridge_policy_effect()` reporting whether the bridge fail/survive axis binds any sensitivity scenario.

---

## 3. Historical validation & evidence map

All event metrics in [`README.md`](../README.md) come from committed historical JSON artifacts:

- **S1 null calibration & detection:** `outputs/diagnostics/step4_null_calibration.json`, `detect_asc85.json`, `detect_null_pre.json` (caveat: `null_pre` reuses `pre`, a calibration member), `outputs/validation/class_nulls.json`.
- **EMSR927 check-only validation (no flood-extent layer; checking only):** `outputs/validation/emsr927_validation.json`, `outputs/validation/step3_landslide_check_final.json`, [`ems_inventory.md`](ems_inventory.md). Single-pixel null findings from retired `null_recall_aoi.py` are **withdrawn** (see [`validation_log.md`](validation_log.md), Step 7).
- **Sentinel-2 optical branch:** `outputs/diagnostics/s2_detect.json` (`null_not_calibrated`, post-event floor clear `12.4%`, LOO FAR `1.6–5.4%` vs target `α = 0.1%`).
- **Route-equivalence test (SNAP vs Planetary Computer RTC):** `outputs/validation/route_equivalence.json` (`verdict: FAIL`, pre-registered in [`validation_log.md`](validation_log.md), 2026-10-12).
- **Water-segmentation model (Sen1Floods11 v1.1, open water only):** [`../MODEL_CARD.md`](../MODEL_CARD.md), `outputs/ai/smp_resnet34/metrics.json`, `outputs/validation/seeds_summary.json`, `outputs/validation/ai_corridor.json`, `outputs/validation/ai_vs_s2.json`, `outputs/validation/himalaya_chip_windows.json`, `outputs/validation/himalaya_label_agreement.json`.
- **Exposure & hospital reachability (modeled scenarios, no cut-off ground truth):** `outputs/impact_summary.json`, `outputs/cutoff_settlements.json`.
- **Flood-path corridor (geometry only, no hydraulics):** `outputs/flood_path/`, `outputs/flood_path_trib/`.

---

## 4. Prospective evaluation protocol (future independent datasets)

Because the 26 Aug 2026 Trishuli event has no independent flood-extent ground truth, no detector parameter is tuned on `EMSR927`. [`src/validation/prospective.py`](../src/validation/prospective.py) provides a write-once SHA-256-sealed protocol for future prospective tests:

```bash
python -m src.validation.prospective freeze --protocol protocol.json --out frozen.json
python -m src.validation.prospective verify --frozen frozen.json
python -m src.validation.prospective evaluate --frozen frozen.json --observations obs.json --out result.json
```

Any missing field, SHA-256 mismatch, reported deviation, duplicate unit, insufficient sample/clusters, or undefined metric fails closed with `status="invalid"` and issues no success verdict.

---

## 5. Known artifact drift & repository notes

- [`../FINAL_REPORT.md`](../FINAL_REPORT.md) preserves an earlier pre-Step-6/8 snapshot (`3` flooded buildings, `379` reachable / `67` no-path settlements, old val IoU `0.523`). Canonical later artifacts are `outputs/impact_summary.json`, `outputs/cutoff_settlements.json`, and `outputs/ai/smp_resnet34/metrics.json`.
- Legacy figures `outputs/figures/01_flood_mask.png`, `03_backscatter_change.png`, `06_emsr927_validation.png`, and `docs/figures/dashboard.png` reflect stale pre-rebuild or buggy renders; use `outputs/figures/bidur_pre_vv.png`, `bidur_post_vv.png`, `step3_profile_event.png`, `emsr927_AOI03_overlay.png`, `cutoff_map.png`, `outputs/diagnostics/step4_detect_overview.png`, and `docs/figures/scenario_range.png` instead.
- `src/processing/flood_detect_v2.py` is deprecated and kept only for unit tests importing `lee_filter_db` and `otsu_or_fallback`.
- Tracked repository size at `9cc84a7` is ~230 MB (396 tracked files), dominated by committed checkpoints (`outputs/ai/smp_resnet34/model.pt` 97.9 MB, `models/flood_unet_resnet34_fp16.pt` 49.0 MB), `outputs/presentation.pptx` (13.5 MB), and PNG figures. Raw Sentinel-1, DEM, OSM, and EMSR927 archives are gitignored.
- Historical `outputs/dashboard/index.html` predates the `cutoff_v2` route-observation summary wording; clicking one cut-off settlement in the historical file displays an unlabelled OSM name (`nan`).
