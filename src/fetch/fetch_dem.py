import argparse, math, os, tempfile, urllib.request, urllib.error
from pathlib import Path
import rasterio
from rasterio.merge import merge

BASE = "https://copernicus-dem-30m.s3.amazonaws.com"
OUT = Path("data/raw/dem"); TILES = OUT / "tiles"
MAX_TILE_BYTES = 200_000_000


def tile_name(lat, lon):
    return (f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
            f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM")


def download_atomic(url: str, dest: Path, *, timeout: int = 120, max_bytes: int = MAX_TILE_BYTES,
                    opener=urllib.request.urlopen) -> None:
    """Stream one tile to a sibling temp file with a size cap and rename only after full success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    tmp = Path(tmp_name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            with opener(url, timeout=timeout) as resp:
                declared = resp.headers.get("Content-Length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    raise ValueError(f"DEM tile exceeds size limit ({declared} > {max_bytes} bytes)")
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    total += len(block)
                    if total > max_bytes:
                        raise ValueError(f"DEM tile exceeds size limit ({max_bytes} bytes)")
                    out.write(block)
            out.flush()
            os.fsync(out.fileno())
        if total == 0:
            raise ValueError("empty DEM tile download")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bbox", required=True)
    w, s, e, n = map(float, ap.parse_args().bbox.split(","))
    TILES.mkdir(parents=True, exist_ok=True)
    got = []
    for lat in range(math.floor(s - 0.1), math.floor(n + 0.1) + 1):
        for lon in range(math.floor(w - 0.1), math.floor(e + 0.1) + 1):
            nm = tile_name(lat, lon); f = TILES / f"{nm}.tif"
            if not f.exists():
                try:
                    download_atomic(f"{BASE}/{nm}/{nm}.tif", f)
                except urllib.error.HTTPError as ex:
                    print(f"skip {nm}: HTTP {ex.code}"); continue
            got.append(f)
    if not got: raise SystemExit("no DEM tiles available")
    srcs = [rasterio.open(f) for f in got]
    try:
        arr, tr = merge(srcs, bounds=(w - .1, s - .1, e + .1, n + .1), nodata=-9999.0)
        meta = srcs[0].meta | {"height": arr.shape[1], "width": arr.shape[2], "transform": tr,
                               "nodata": -9999.0, "dtype": "float32", "compress": "deflate"}
    finally:
        for src in srcs: src.close()
    tmp_out = OUT / ".dem_glo30_wgs84.tmp.tif"
    try:
        with rasterio.open(tmp_out, "w", **meta) as dst:
            dst.write(arr.astype("float32"))
        os.replace(tmp_out, OUT / "dem_glo30_wgs84.tif")
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise
    print("wrote", OUT / "dem_glo30_wgs84.tif")


if __name__ == "__main__":
    main()
