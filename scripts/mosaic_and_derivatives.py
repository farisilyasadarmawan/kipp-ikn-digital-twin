import os
import subprocess
from pathlib import Path
import numpy as np
import rasterio

QGIS_BIN = r"C:\Program Files\QGIS 3.44.3\bin"


def get_env():
    env = os.environ.copy()
    env["PATH"] = f"{QGIS_BIN};C:\\Program Files\\QGIS 3.44.3\\apps\\gdal\\bin;" + env.get("PATH", "")
    env["PROJ_LIB"] = r"C:\Program Files\QGIS 3.44.3\share\proj"
    env["PROJ_DATA"] = r"C:\Program Files\QGIS 3.44.3\share\proj"
    env["GDAL_DATA"] = r"C:\Program Files\QGIS 3.44.3\apps\gdal\share\gdal"
    return env


def run(cmd, env):
    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed:\n{proc.stderr}\n{proc.stdout}")
    return proc.stdout


def mosaic_tifs(input_glob: list[Path], out_tif: Path, env: dict):
    vrt_path = out_tif.with_suffix(".vrt")
    list_file = out_tif.with_suffix(".txt")
    list_file.write_text("\n".join(str(p) for p in input_glob), encoding="utf-8")

    run([os.path.join(QGIS_BIN, "gdalbuildvrt.exe"), "-input_file_list", str(list_file), str(vrt_path)], env)
    run([
        os.path.join(QGIS_BIN, "gdal_translate.exe"),
        "-of", "GTiff",
        "-co", "COMPRESS=LZW",
        "-co", "TILED=YES",
        "-co", "BIGTIFF=IF_SAFER",
        str(vrt_path),
        str(out_tif),
    ], env)
    run([os.path.join(QGIS_BIN, "gdaladdo.exe"), "-r", "average", str(out_tif), "2", "4", "8", "16"], env)


def compute_ndsm(dtm_path: Path, dsm_path: Path, ndsm_path: Path):
    print("Computing nDSM (DSM - DTM)...", flush=True)
    with rasterio.open(dtm_path) as src_dtm, rasterio.open(dsm_path) as src_dsm:
        profile = src_dtm.profile.copy()
        profile.update(compress="lzw", tiled=True, nodata=-9999.0, dtype="float32")
        with rasterio.open(ndsm_path, "w", **profile) as dst:
            for _, window in src_dtm.block_windows(1):
                dtm = src_dtm.read(1, window=window).astype("float32")
                dsm = src_dsm.read(1, window=window).astype("float32")
                valid = (dtm != src_dtm.nodata) & (dsm != src_dsm.nodata)
                ndsm = np.full_like(dtm, -9999.0, dtype="float32")
                diff = dsm[valid] - dtm[valid]
                ndsm[valid] = np.maximum(diff, 0.0)
                dst.write(ndsm, 1, window=window)


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    raster_dir = base / "data_processed" / "raster"
    vector_dir = base / "data_processed" / "vector"
    env = get_env()

    dtm_tiles = sorted((base / "data_processed" / "tiles_dtm").glob("dtm_*.tif"))
    dsm_tiles = sorted((base / "data_processed" / "tiles_dsm").glob("dsm_*.tif"))
    if not dtm_tiles or not dsm_tiles:
        raise RuntimeError("DTM or DSM tiles missing!")

    dtm_tif = raster_dir / "DTM_05m.tif"
    dsm_tif = raster_dir / "DSM_05m.tif"
    ndsm_tif = raster_dir / "nDSM_05m.tif"
    hillshade_tif = raster_dir / "Hillshade_05m.tif"
    slope_tif = raster_dir / "Slope_deg_05m.tif"
    contour_gpkg = vector_dir / "Contour_1m.gpkg"

    mosaic_tifs(dtm_tiles, dtm_tif, env)
    mosaic_tifs(dsm_tiles, dsm_tif, env)
    compute_ndsm(dtm_tif, dsm_tif, ndsm_tif)

    run([
        os.path.join(QGIS_BIN, "gdaldem.exe"), "hillshade",
        str(dtm_tif), str(hillshade_tif),
        "-z", "1.0", "-az", "315", "-alt", "45",
        "-co", "COMPRESS=LZW", "-co", "TILED=YES"
    ], env)

    run([
        os.path.join(QGIS_BIN, "gdaldem.exe"), "slope",
        str(dtm_tif), str(slope_tif),
        "-co", "COMPRESS=LZW", "-co", "TILED=YES"
    ], env)

    if contour_gpkg.exists():
        contour_gpkg.unlink()
    run([
        os.path.join(QGIS_BIN, "gdal_contour.exe"),
        "-a", "elev", "-i", "1.0",
        str(dtm_tif), str(contour_gpkg)
    ], env)

    print("Tahap A mosaic & derivatives complete!", flush=True)


if __name__ == "__main__":
    main()
