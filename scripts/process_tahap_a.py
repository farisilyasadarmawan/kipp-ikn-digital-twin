import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

QGIS_BIN = r"C:\Program Files\QGIS 3.44.3\bin"
PDAL_EXE = os.path.join(QGIS_BIN, "pdal.exe")

ORIGIN_X = 466100.0
ORIGIN_Y = 9890700.0
TILE_LEN = 500.0
RES = 0.5


def get_env():
    env = os.environ.copy()
    env["PATH"] = f"{QGIS_BIN};C:\\Program Files\\QGIS 3.44.3\\apps\\gdal\\bin;" + env.get("PATH", "")
    env["PROJ_LIB"] = r"C:\Program Files\QGIS 3.44.3\share\proj"
    env["PROJ_DATA"] = r"C:\Program Files\QGIS 3.44.3\share\proj"
    env["GDAL_DATA"] = r"C:\Program Files\QGIS 3.44.3\apps\gdal\share\gdal"
    return env


def parse_tile_indices(filename: str):
    m = re.match(r"tile_(-?\d+)_(-?\d+)\.laz$", filename)
    if not m:
        raise ValueError(f"Unexpected tile filename: {filename}")
    return int(m.group(1)), int(m.group(2))


def process_tile(tile_path: Path, base_dir: Path, env: dict):
    ix, iy = parse_tile_indices(tile_path.name)
    minx = ORIGIN_X + ix * TILE_LEN
    maxx = minx + TILE_LEN
    miny = ORIGIN_Y + iy * TILE_LEN
    maxy = miny + TILE_LEN

    cls_out = base_dir / "data_processed" / "tiles_cls" / f"tile_{ix}_{iy}.laz"
    dsm_out = base_dir / "data_processed" / "tiles_dsm" / f"dsm_{ix}_{iy}.tif"
    dtm_out = base_dir / "data_processed" / "tiles_dtm" / f"dtm_{ix}_{iy}.tif"

    if cls_out.exists() and dsm_out.exists() and dtm_out.exists():
        return f"SKIP {tile_path.name}"

    bounds_str = f"([{minx}, {maxx - 0.001}], [{miny}, {maxy - 0.001}])"
    # Note: writers.gdal bounds: ([xmin, xmax], [ymin, ymax]) inclusive of pixel centers
    gdal_bounds = f"([{minx}, {maxx - RES}], [{miny}, {maxy - RES}])"

    pipeline = {
        "pipeline": [
            {
                "type": "readers.las",
                "filename": str(tile_path),
            },
            {
                "type": "filters.outlier",
                "method": "statistical",
                "mean_k": 8,
                "multiplier": 2.5,
            },
            {
                "type": "filters.range",
                "limits": "Classification![7:7]",
            },
            {
                "type": "filters.smrf",
                "scalar": 1.25,
                "slope": 0.15,
                "threshold": 0.5,
                "window": 24.0,
                "cell": 1.0,
            },
            {
                "type": "filters.crop",
                "bounds": bounds_str,
            },
            {
                "type": "writers.las",
                "filename": str(cls_out),
                "compression": "laszip",
                "a_srs": "EPSG:32750",
            },
            {
                "type": "writers.gdal",
                "filename": str(dsm_out),
                "resolution": RES,
                "output_type": "max",
                "window_size": 2,
                "bounds": gdal_bounds,
                "override_srs": "EPSG:32750",
                "gdalopts": "COMPRESS=LZW,TILED=YES",
                "nodata": -9999,
            },
            {
                "type": "writers.gdal",
                "filename": str(dtm_out),
                "resolution": RES,
                "output_type": "idw",
                "window_size": 8,
                "where": "Classification == 2",
                "bounds": gdal_bounds,
                "override_srs": "EPSG:32750",
                "gdalopts": "COMPRESS=LZW,TILED=YES",
                "nodata": -9999,
            },
        ]
    }

    t0 = time.time()
    proc = subprocess.run(
        [PDAL_EXE, "pipeline", "--stdin"],
        input=json.dumps(pipeline),
        text=True,
        capture_output=True,
        env=env,
    )
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Failed {tile_path.name} ({dt:.1f}s):\n{proc.stderr}")
    return f"OK {tile_path.name} ({dt:.1f}s)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--test-one", action="store_true")
    args = parser.parse_args()

    base_dir = Path(args.base)
    tiles = sorted((base_dir / "data_processed" / "tiles_raw").glob("tile_*.laz"))
    if not tiles:
        print("No tiles found!", file=sys.stderr)
        sys.exit(1)

    env = get_env()
    if args.test_one:
        print(f"Testing single tile: {tiles[0].name}")
        print(process_tile(tiles[0], base_dir, env))
        return

    print(f"Processing {len(tiles)} tiles with {args.workers} workers...")
    t_start = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_tile, t, base_dir, env): t for t in tiles}
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            res = fut.result()
            print(f"[{done}/{len(tiles)}] {res}", flush=True)

    print(f"All tiles finished in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
