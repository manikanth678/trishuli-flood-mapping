import argparse, os, shutil, subprocess, sys
from pathlib import Path

from src.processing import snap_cache as SC
from src.safety import redact_secrets

GRAPH = SC.DEFAULT_GRAPH
S1, OUT = Path("data/raw/sentinel1"), Path("data/interim/s1_tc")


def gpt_exe():
    for c in (os.environ.get("GPT"), shutil.which("gpt"),
              r"C:\Program Files\esa-snap\bin\gpt.exe"):
        if c and Path(c).exists():
            return c
    sys.exit("gpt not found: install SNAP or set GPT=<path to gpt.exe>")


def _has_companions(dim: Path) -> bool:
    data_dir = SC.companion_dir(dim)
    return dim.is_file() and dim.stat().st_size > 0 and data_dir.is_dir() and all(
        (data_dir / f"Sigma0_{p}.img").is_file() and (data_dir / f"Sigma0_{p}.img").stat().st_size > 0
        for p in SC.EXPECTED_POLARISATIONS)


def process_scene(*, safe: Path, split: str, gpt: str, params: dict, tc_root: Path = OUT,
                  log=print) -> str:
    """Process one SAFE scene, or reuse a complete cache entry for the exact same parameters.

    Returns 'cached', 'processed' or 'no_overlap'.  A failed/interrupted SNAP run leaves no
    manifest, so its partial output can never be reused.
    """
    key = SC.cache_key(params)
    out = SC.keyed_output(tc_root, split, safe, key)
    mf = SC.manifest_path(tc_root, split, safe)
    ok, _ = SC.validate_completed_scene(out, mf, key)
    if ok:
        return "cached"
    out.parent.mkdir(parents=True, exist_ok=True)
    SC.remove_partial_output(out)
    cmd = [gpt, str(params["graph"]), f"-Pinput={Path(safe) / 'manifest.safe'}",
           f"-Pdem={Path(params['dem']).resolve()}", f"-Pregion={params['region']}",
           f"-Pspacing={params['spacing']:g}", f"-Pcrs=EPSG:{params['epsg']}",
           f"-Poutput={out.resolve()}", "-c", "3G", "-q", str(os.cpu_count())]
    r = subprocess.run(cmd, capture_output=True, text=True)
    text = redact_secrets(r.stdout + r.stderr)
    if r.returncode != 0:
        SC.remove_partial_output(out)
        if "intersect" in text.lower():
            return "no_overlap"
        raise RuntimeError(f"gpt failed for {safe.name}:\n{text[-1500:]}")
    if not _has_companions(out):
        SC.remove_partial_output(out)
        raise RuntimeError(f"gpt returned success but output is incomplete for {safe.name}: "
                           f"missing .dim or Sigma0_VV/VH companions")
    SC.write_completion_manifest(mf, key=key, params=params, dim_path=out)
    return "processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", required=True); ap.add_argument("--epsg", required=True)
    ap.add_argument("--dem", default=str(SC.DEFAULT_DEM))
    ap.add_argument("--graph", default=str(GRAPH))
    ap.add_argument("--spacing", default="10"); ap.add_argument("--margin", type=float, default=0.05); ap.add_argument("--splits", default="pre,post")
    a = ap.parse_args()
    bbox = tuple(map(float, a.bbox.split(",")))
    done = {k: 0 for k in a.splits.split(",")}
    gpt = None
    for split in done:
        for safe in sorted((S1 / split).glob("*.SAFE")):
            gpt = gpt or gpt_exe()
            try:
                params = SC.processing_params(safe_dir=safe, graph=Path(a.graph), dem=Path(a.dem),
                                              bbox=bbox, epsg=a.epsg, spacing=a.spacing, margin=a.margin)
            except FileNotFoundError as e:
                sys.exit(str(e))
            print(f"[{split}] {safe.name[:60]} ...", flush=True)
            try:
                state = process_scene(safe=safe, split=split, gpt=gpt, params=params)
            except RuntimeError as e:
                sys.exit(str(e))
            if state == "no_overlap":
                print("   no overlap with bbox, skipped", flush=True)
                continue
            print(f"   {state} ({Path(params['graph']).name} key {SC.cache_key(params)[:12]})", flush=True)
            done[split] += 1
    if not all(done.values()):
        sys.exit(f"no processed scenes for: {[k for k, v in done.items() if not v]}")


if __name__ == "__main__":
    main()
