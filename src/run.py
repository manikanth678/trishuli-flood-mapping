#!/usr/bin/env python3
"""One entry point (Step 10.4): every stage with fail-fast, timing and resume.

    python -m src.run --bbox W,S,E,N --event-date YYYY-MM-DD [--name X] [--profile fast|full] [--s1-source snap|pc]
                      [--clean] [--from-stage NAME]
    python -m src.run --restore runs/<stamp>          # put an archived run (e.g. the cached case study) back

--s1-source snap (default, the headline route): CDSE GRD download + SNAP sigma0 terrain correction. Needs
    COPERNICUS_USER / COPERNICUS_PASS in the environment, SNAP gpt and ~40 GB free.
--s1-source pc: Planetary Computer Sentinel-1 RTC (gamma0), no login, no SNAP. Replaces fetch_s1 / unzip_s1 / check_stack /
    snap / grid with src.processing.pc_stack, which writes the same s1_{split}_{pol}_30m.tif files on the same grid.
    Outputs are labelled "PC RTC gamma0 (Sentinel-1 RTC, third-party processed from GRD), cross-check only": it failed the Step 11 route-equivalence test on the case study
    (docs/validation_log.md, 2026-10-12), so it is a cross-check only, never the SNAP headline.
--profile fast skips Sentinel-2, the threshold-sensitivity runs and the AI layer, but keeps the null-calibrated gate.

A run directory that holds another run (different bbox / event / source / profile in run.json, or stale scenes) is
refused: mixed scenes would silently corrupt the stacks. --clean archives the previous run under runs/<stamp>/ first
(never models/). Every module CLI called below was checked against its argparse."""
import argparse, json, os, shutil, subprocess, sys, time, zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from src import preflight as preflight_mod
from src.safety import (SafetyError, atomic_write_json, extract_zip_safely, is_within,
                        map_archive_entry, validate_relative_parts, validate_zip)

PY = sys.executable
mod = lambda m, *a: [PY, "-m", m, *map(str, a)]
S1 = "data/raw/sentinel1"                                                           # the folder every S1 stage reads
REF_SPLITS = ["pre", "placebo", "pre3", "pre4"]                                    # nearest pre-event date first
CLEAN = [f"{S1}/{s}" for s in REF_SPLITS + ["post", "pc_annotation"]] + [f"{S1}/selection.json", f"{S1}/pc_source.json",
         "data/raw/osm", "data/raw/s2", "data/raw/dem", "data/interim", "data/processed", "outputs", "run.json"]  # never 'models'
OPTIONAL = {"s2_search", "s2_ingest", "s2_detect", "ai_scenes", "situation_map"}
PC_LABEL = "PC RTC gamma0 (Sentinel-1 RTC, third-party processed from GRD), cross-check only"
ALLOWED_ARCHIVE_PARTS = {tuple(Path(p).parts) for p in CLEAN}
KNOWN_STAGES = {"select_s1", "fetch_s1", "unzip_s1", "check_stack", "osm", "dem", "pc_stack", "snap", "grid",
                "geometry", "hand", "radar_mask", "null_calibration", "detect", "s2_search", "s2_ingest",
                "s2_detect", "fuse", "sens_masks", "ai_scenes", "damage", "cutoff", "dashboard", "situation_map", "report"}


def gpt_found():
    return bool(os.environ.get("GPT") or shutil.which("gpt") or Path(r"C:\Program Files\esa-snap\bin\gpt.exe").exists())


def preflight(source):
    res = preflight_mod.run_preflight(source)
    if not res["ok"]:
        failed = [c for c in res["checks"] if c["required"] and not c["ok"]]
        sys.exit("preflight failed:\n" + "\n".join(f"  {c['name']}: {c['detail']}" for c in failed))


def _next_archive_dir() -> Path:
    runs = Path("runs"); runs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = runs / stamp
    i = 1
    while dst.exists():
        dst = runs / f"{stamp}_{i}"; i += 1
    dst.mkdir(parents=True, exist_ok=False)
    return dst


def archive():
    dst = _next_archive_dir()
    for p in map(Path, CLEAN):
        if p.exists():
            shutil.move(str(p), str(dst / "__".join(p.parts)))
    print("previous run archived to", dst)
    return dst


def _validated_restore_entries(src: Path) -> list[tuple[Path, tuple[str, ...]]]:
    """Validate every archive entry before anything is moved. Reject traversal and unknown paths."""
    entries = list(src.iterdir())
    if not entries:
        raise SafetyError("archive folder is empty")
    plans = []
    for f in entries:
        if f.is_symlink():
            raise SafetyError(f"symlink is not allowed in an archived run: {f.name!r}")
        parts = map_archive_entry(f.name, ALLOWED_ARCHIVE_PARTS)
        if not is_within(src, f):
            raise SafetyError(f"archive entry escapes archive folder: {f.name!r}")
        # A directory entry may contain nested files; verify none are symlinks.
        if f.is_dir():
            for sub in f.rglob("*"):
                if sub.is_symlink() or not is_within(src, sub):
                    raise SafetyError(f"unsafe nested entry in archive: {sub}")
        plans.append((f, parts))
    return plans


def restore(src):
    src = Path(src)
    if not src.is_dir():
        sys.exit(f"{src} is not an archived run folder")
    try:
        plans = _validated_restore_entries(src)
    except SafetyError as e:
        sys.exit(f"restore refused: {e}")
    if any(Path(p).exists() for p in CLEAN):
        archive()
    for f, parts in plans:
        dst = Path(*parts)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(dst))
    print("restored", src)


def refuse_dirty(a):
    """Refuse a run directory that already holds a different run, including a different profile."""
    p = Path("run.json")
    if not p.exists():
        if Path(f"{S1}/selection.json").exists() or Path("data/processed/s1_post_VV_30m.tif").exists() \
                or Path("data/interim").exists():
            sys.exit("this folder holds data from a run without run.json (e.g. the case study): rerun with --clean")
        return
    try:
        old = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"dirty run directory: run.json is unreadable ({e}): rerun with --clean")
    diffs = []
    if old.get("bbox") != a.bbox: diffs.append(f"bbox {old.get('bbox')}")
    if old.get("event_date") != a.event_date: diffs.append(f"event {old.get('event_date')}")
    if old.get("s1_source", "snap") != a.s1_source: diffs.append(f"source {old.get('s1_source', 'snap')}")
    if old.get("profile") != a.profile: diffs.append(f"profile {old.get('profile')}")
    if diffs:
        sys.exit("dirty run directory: run.json is for " + ", ".join(diffs) + ": rerun with --clean")


def check_clean(sel, splits, dates):
    for sp, d in zip(splits, dates):
        want = {p["name"] for p in sel["products"][d]}
        if not Path(S1, sp).exists():
            continue
        for f in Path(S1, sp).glob("*"):
            if f.suffix in (".zip", ".SAFE") and f.name.removesuffix(".zip") not in want:
                sys.exit(f"stale file {f}: rerun with --clean")


def _zip_layout(z: Path):
    """Return (infos, single_top_dir_or_None)."""
    infos = validate_zip(z)
    files = [i for i in infos if not i.is_dir()]
    tops = {PurePosixPath(i.filename).parts[0] for i in files}
    top = next(iter(tops)) if len(tops) == 1 else None
    return infos, top


def _extracted_ok(z: Path, parent: Path) -> bool:
    infos, _ = _zip_layout(z)
    for info in infos:
        if info.is_dir():
            continue
        rel = PurePosixPath(info.filename)
        target = parent.joinpath(*rel.parts)
        try:
            if not is_within(parent, target) or not target.is_file() or target.stat().st_size != info.file_size:
                return False
        except OSError:
            return False
    return True


def unzip_s1(splits, s1_root=S1):
    """Validate, extract atomically and never reuse a partial extraction."""
    root = Path(s1_root)
    for sp in splits:
        for z in sorted((root / sp).glob("*.zip")):
            try:
                infos, top = _zip_layout(z)
            except SafetyError as e:
                raise SystemExit(f"ZIP rejected for {z.name}: {e}")
            existing = [z.parent / t for t in (z.stem, z.stem + ".SAFE") if (z.parent / t).exists()]
            if existing:
                if not _extracted_ok(z, z.parent):
                    raise SystemExit(f"incomplete or corrupt extracted SAFE for {z.name}: remove it and rerun")
                continue
            pending = z.parent / f".{z.stem}.extract-tmp"
            if pending.exists(): shutil.rmtree(pending)
            try:
                extract_zip_safely(z, pending)
                for item in sorted(pending.iterdir()):
                    dst = z.parent / item.name
                    if not is_within(z.parent, dst):
                        raise SafetyError(f"extracted entry escapes destination: {item.name}")
                    if dst.exists():
                        raise SafetyError(f"extraction would overwrite existing path: {dst}")
                    shutil.move(str(item), str(dst))
                pending.rmdir()
            except SafetyError as e:
                shutil.rmtree(pending, ignore_errors=True)
                raise SystemExit(f"ZIP rejected for {z.name}: {e}")
            if not _extracted_ok(z, z.parent):
                raise SystemExit(f"extraction incomplete after unpacking {z.name}")


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except (OSError, json.JSONDecodeError):
        return default


def update_run(**kw):
    p = Path("run.json"); d = _read_json(p, {})
    if not isinstance(d, dict): d = {}
    d.update(kw)
    atomic_write_json(p, d)


def stages(a, sel, epsg, track):
    refs = REF_SPLITS[:len(sel["pre"])]; splits = refs + ["post"]
    R, S, b, full, pc = ",".join(refs), ",".join(splits), a.bbox, a.profile == "full", a.s1_source == "pc"
    st = []
    if not pc:
        st += [("fetch_s1", mod("src.fetch.fetch_sentinel1", "--selection", f"{S1}/selection.json", "--download")),
               ("unzip_s1", lambda: unzip_s1(splits)),
               ("check_stack", mod("src.processing.check_stack", S))]
    st += [("osm", mod("src.download.fetch_osm", "--bbox", b, "--event-date", a.event_date, "--out", "data/raw/osm")),
           ("dem", mod("src.fetch.fetch_dem", "--bbox", b))]
    if pc:
        st += [("pc_stack", mod("src.processing.pc_stack", "--bbox", b, "--epsg", epsg, "--selection", f"{S1}/selection.json",
                                *([] if full else ["--no-10m"]))),
               ("geometry", mod("src.analysis.geometry", "--bbox", b, "--ann-dir", f"{S1}/pc_annotation/pre"))]
    else:
        st += [("snap", mod("src.processing.s1_preprocess", "--bbox", b, "--epsg", epsg, "--splits", S)),
               ("grid", mod("src.processing.s1_to_grid", "--bbox", b, "--epsg", epsg, "--splits", S)),
               ("geometry", mod("src.analysis.geometry", "--bbox", b))]
    st += [("hand", mod("src.analysis.hand")), ("radar_mask", mod("src.analysis.radar_mask"))]
    if len(refs) >= 3: st.append(("null_calibration", mod("src.analysis.calibrate_null", "--ref", R)))
    st.append(("detect", mod("src.analysis.detect", "--ref", R, "--post", "post", "--track-id", track)))
    if full:
        st += [("s2_search", mod("src.fetch.s2_search", "--bbox", b, "--event-date", a.event_date, "--n-pre", 6)),
               ("s2_ingest", lambda: mod("src.processing.s2_ingest", "--bbox", b, "--epsg", epsg, "--dates", Path("data/raw/s2/dates.txt").read_text().strip())),
               ("s2_detect", mod("src.analysis.s2_detect", "--event", a.event_date))]
    st += [("fuse", mod("src.analysis.fuse"))]
    if full:
        st += [("sens_masks", [PY, "tools/make_sens_masks.py", "--ref", R]),
               ("ai_scenes", mod("src.modeling.predict_scene", "--run", "models", "--splits", S) if not pc else None)]
    st += [("damage", mod("src.processing.damage_v2")), ("cutoff", mod("src.processing.cutoff_v2")),
           ("dashboard", mod("src.report.dashboard")),
           ("situation_map", [PY, "tools/make_situation_map.py"]),
           ("report", [PY, "src/report/situation_report.py"])]
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bbox"); ap.add_argument("--event-date")
    ap.add_argument("--name", default="area"); ap.add_argument("--profile", choices=["fast", "full"], default="full")
    ap.add_argument("--s1-source", choices=["snap", "pc"], default="snap")
    ap.add_argument("--clean", action="store_true"); ap.add_argument("--from-stage"); ap.add_argument("--restore")
    a = ap.parse_args()
    if a.restore: return restore(a.restore)
    if not (a.bbox and a.event_date): ap.error("--bbox and --event-date are required")
    if a.from_stage and a.from_stage not in KNOWN_STAGES:
        ap.error(f"unknown --from-stage {a.from_stage!r}; valid stages: {', '.join(sorted(KNOWN_STAGES))}")
    sel_p = Path(f"{S1}/selection.json")
    if a.from_stage and a.from_stage != "select_s1" and not sel_p.exists():
        sys.exit(f"cannot resume from {a.from_stage}: {sel_p} is missing; start with --from-stage select_s1")
    preflight(a.s1_source)
    if a.from_stage and a.from_stage != "select_s1":
        try:
            sel_existing = json.loads(sel_p.read_text(encoding="utf-8"))
            from src.processing.grid import utm_epsg
            w, s, e, n = map(float, a.bbox.split(",")); epsg0 = str(utm_epsg((w + e) / 2, (s + n) / 2))
            tr0 = ("asc" if sel_existing["pass"].upper().startswith("ASC") else "desc") + str(sel_existing["rel_orbit"])
            planned = [n for n, _ in stages(a, sel_existing, epsg0, tr0)]
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            sys.exit(f"cannot validate --from-stage: selection.json is unreadable ({e})")
        if a.from_stage not in planned:
            sys.exit(f"--from-stage {a.from_stage!r} is not part of this route/profile; valid stages: {', '.join(['select_s1'] + planned)}")
    if a.clean: archive()
    else: refuse_dirty(a)
    times, t_all = {}, time.time()
    tp = Path("outputs/timings.json")
    if a.from_stage and tp.exists():
        loaded = _read_json(tp, {})
        if isinstance(loaded, dict):
            times.update({k: v for k, v in loaded.items() if k != "total_s"})

    def save_times():
        Path("outputs").mkdir(exist_ok=True)
        atomic_write_json(tp, {**times, "total_s": sum(v for k, v in times.items() if k != "total_s")})

    def run(name, cmd, optional=False):
        t0 = time.time(); print(f"\n=== {name} ===", flush=True)
        try:
            cmd = cmd() if callable(cmd) else cmd
            if cmd: subprocess.run(cmd, check=True)
            else: print("(skipped)")
        except (subprocess.CalledProcessError, OSError, FileNotFoundError) as e:
            times[name] = round(time.time() - t0); save_times()
            if not optional:
                update_run(status="failed", failed_stage=name,
                           failed_at=datetime.now().isoformat(timespec="seconds"))
                sys.exit(f"STAGE FAILED: {name}: {e}\nresume with --from-stage {name}")
            print(f"optional stage {name} failed: {e}")
        times[name] = round(time.time() - t0); save_times()

    update_run(name=a.name, bbox=a.bbox, event_date=a.event_date, profile=a.profile, s1_source=a.s1_source,
               s1_source_label=PC_LABEL if a.s1_source == "pc" else "SNAP sigma0 (terrain-corrected), headline route",
               started=datetime.now().isoformat(timespec="seconds"), status="running", failed_stage=None)
    if not sel_p.exists() or a.from_stage in (None, "select_s1"):
        run("select_s1", mod("src.fetch.select_s1", "--bbox", a.bbox, "--event-date", a.event_date,
                             "--source", "pc" if a.s1_source == "pc" else "cdse", "--out", sel_p))
    sel = json.loads(sel_p.read_text(encoding="utf-8"))
    refs = REF_SPLITS[:len(sel["pre"])]; splits = refs + ["post"]
    if a.s1_source == "snap": check_clean(sel, splits, sel["pre"] + [sel["post"]])
    from src.processing.grid import utm_epsg
    w, s, e, n = map(float, a.bbox.split(",")); epsg = str(utm_epsg((w + e) / 2, (s + n) / 2))
    track = ("asc" if sel["pass"].upper().startswith("ASC") else "desc") + str(sel["rel_orbit"])
    update_run(epsg=epsg, track=track, pre_dates=sel["pre"], post_date=sel["post"], ref_splits=refs,
               calibrated_possible=len(refs) >= 3)
    planned = [n for n, _ in stages(a, sel, epsg, track)]
    if a.from_stage and a.from_stage not in ["select_s1"] + planned:
        sys.exit(f"--from-stage {a.from_stage!r} is not part of this route/profile; valid stages: {', '.join(['select_s1'] + planned)}")
    started = a.from_stage in (None, "select_s1")
    for name, cmd in stages(a, sel, epsg, track):
        started = started or name == a.from_stage
        if not started: continue
        run(name, cmd, name in OPTIONAL)
        if name == "osm": update_run(osm_snapshot=json.loads(Path("data/raw/osm/manifest.json").read_text(encoding="utf-8"))["snapshot"])
        if name == "detect":
            d = json.loads(Path(f"outputs/diagnostics/detect_{track}.json").read_text(encoding="utf-8"))
            update_run(detect_status=d["status"], calibrated=d["calibrated"])
    update_run(finished=datetime.now().isoformat(timespec="seconds"), wall_s=round(time.time() - t_all),
               status="completed")
    print(json.dumps(times, indent=2))


if __name__ == "__main__":
    main()
