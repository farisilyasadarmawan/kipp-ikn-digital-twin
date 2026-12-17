import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import rasterio

QGIS_ROOT = r"C:\Program Files\QGIS 3.44.3"
QGIS_BIN = os.path.join(QGIS_ROOT, "bin")
QGIS_PY = os.path.join(QGIS_ROOT, "apps", "Python312", "python.exe")
GDAL2TILES = os.path.join(QGIS_ROOT, "apps", "Python312", "Lib", "site-packages", "osgeo_utils", "gdal2tiles.py")


def get_qgis_env():
    env = os.environ.copy()
    env["PATH"] = f"{QGIS_BIN};{QGIS_ROOT}\\apps\\gdal\\bin;{QGIS_ROOT}\\apps\\Python312;{QGIS_ROOT}\\apps\\Python312\\Scripts;" + env.get("PATH", "")
    env["PYTHONHOME"] = os.path.join(QGIS_ROOT, "apps", "Python312")
    env["PYTHONPATH"] = os.path.join(QGIS_ROOT, "apps", "Python312", "Lib", "site-packages")
    env["PROJ_LIB"] = os.path.join(QGIS_ROOT, "share", "proj")
    env["PROJ_DATA"] = os.path.join(QGIS_ROOT, "share", "proj")
    env["GDAL_DATA"] = os.path.join(QGIS_ROOT, "apps", "gdal", "share", "gdal")
    return env


def run(cmd, env):
    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed:\n{proc.stderr}\n{proc.stdout}")


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    rdir = base / "data_processed" / "raster"
    vdir = base / "data_processed" / "vector"
    lod2_src = base / "data_processed" / "models_lod2"
    web_data = base / "web" / "data"
    web_data.mkdir(parents=True, exist_ok=True)

    env = get_qgis_env()

    # 1. Export DTM_05m_filled.tif -> EPSG:4326 Float32 binary heightgrid (~2m resolution)
    dtm_4326 = web_data / "dtm_4326_tmp.tif"
    run([
        os.path.join(QGIS_BIN, "gdalwarp.exe"),
        "-t_srs", "EPSG:4326",
        "-ts", "1500", "1750",
        "-r", "bilinear",
        "-dstnodata", "-9999",
        "-overwrite",
        str(rdir / "DTM_05m_filled.tif"),
        str(dtm_4326),
    ], env)

    with rasterio.open(dtm_4326) as src:
        arr = src.read(1).astype(np.float32)
        b = src.bounds
        valid = (arr != -9999.0) & np.isfinite(arr)
        min_z = float(arr[valid].min())
        max_z = float(arr[valid].max())
        # Outside AOI set to 0.0 (or nearest) so terrain transitions cleanly
        arr[~valid] = 0.0
        (web_data / "dtm_grid.bin").write_bytes(arr.tobytes())
        meta = {
            "west": b.left,
            "south": b.bottom,
            "east": b.right,
            "north": b.top,
            "width": src.width,
            "height": src.height,
            "min_z": round(min_z, 2),
            "max_z": round(max_z, 2),
        }
        (web_data / "dtm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    dtm_4326.unlink(missing_ok=True)
    print(f"DTM heightgrid exported: {meta}", flush=True)

    # 2. Generate XYZ tiles for Ortho_05m.tif (z 13..17)
    ortho_3857 = web_data / "ortho_3857_tmp.tif"
    run([
        os.path.join(QGIS_BIN, "gdalwarp.exe"),
        "-t_srs", "EPSG:3857",
        "-dstalpha",
        "-r", "bilinear",
        "-co", "COMPRESS=LZW",
        "-overwrite",
        str(rdir / "Ortho_05m.tif"),
        str(ortho_3857),
    ], env)

    ortho_tiles = web_data / "ortho_tiles"
    if ortho_tiles.exists():
        shutil.rmtree(ortho_tiles)
    run([
        QGIS_PY, GDAL2TILES,
        "--xyz", "-z", "13-17", "--processes=4", "-w", "none",
        str(ortho_3857), str(ortho_tiles),
    ], env)
    ortho_3857.unlink(missing_ok=True)

    # 3. Generate XYZ tiles for Hillshade_05m_filled.tif (z 13..16)
    hs_3857 = web_data / "hs_3857_tmp.tif"
    run([
        os.path.join(QGIS_BIN, "gdalwarp.exe"),
        "-t_srs", "EPSG:3857",
        "-dstalpha",
        "-r", "bilinear",
        "-co", "COMPRESS=LZW",
        "-overwrite",
        str(rdir / "Hillshade_05m_filled.tif"),
        str(hs_3857),
    ], env)

    hs_tiles = web_data / "hillshade_tiles"
    if hs_tiles.exists():
        shutil.rmtree(hs_tiles)
    run([
        QGIS_PY, GDAL2TILES,
        "--xyz", "-z", "13-16", "--processes=4", "-w", "none",
        str(hs_3857), str(hs_tiles),
    ], env)
    hs_3857.unlink(missing_ok=True)

    # 4. Copy LOD2 GLB models, manifest, and LOD1 GeoJSON into web/data/
    lod2_dst = web_data / "models_lod2"
    if lod2_dst.exists():
        shutil.rmtree(lod2_dst)
    shutil.copytree(lod2_src, lod2_dst)
    shutil.copy2(vdir / "buildings_lod1.geojson", web_data / "buildings_lod1.geojson")

    print("All web assets for Tahap C prepared successfully!", flush=True)


if __name__ == "__main__":
    main()
