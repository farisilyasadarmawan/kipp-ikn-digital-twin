import os
import subprocess
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.fill import fillnodata

QGIS_BIN = r"C:\Program Files\QGIS 3.44.3\bin"
AOI_SHP = Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_AOI\aoi_crop.shp")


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


def fill_and_clip(in_path: Path, out_path: Path, aoi_mask: np.ndarray, max_dist: int, smooth_iters: int, env: dict):
    print(f"Filling holes in {in_path.name} -> {out_path.name} (max_dist={max_dist} px)...", flush=True)
    with rasterio.open(in_path) as src:
        profile = src.profile.copy()
        arr = src.read(1).astype("float32")
        nd = src.nodata if src.nodata is not None else -9999.0

    valid_mask = (arr != nd) & np.isfinite(arr)
    holes_before = int((aoi_mask & (~valid_mask)).sum())

    filled = fillnodata(arr, mask=valid_mask, max_search_distance=max_dist, smoothing_iterations=smooth_iters)
    # Clip strictly to AOI
    filled[~aoi_mask] = -9999.0
    holes_after = int((aoi_mask & (filled == -9999.0)).sum())

    valid_vals = filled[aoi_mask & (filled != -9999.0)]
    print(
        f"  {out_path.name}: holes inside AOI {holes_before} -> {holes_after} | "
        f"min={valid_vals.min():.3f}, max={valid_vals.max():.3f}, mean={valid_vals.mean():.3f}",
        flush=True,
    )

    profile.update(compress="lzw", tiled=True, nodata=-9999.0, dtype="float32")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(filled, 1)

    run([os.path.join(QGIS_BIN, "gdaladdo.exe"), "-r", "average", str(out_path), "2", "4", "8", "16"], env)


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    raster_dir = base / "data_processed" / "raster"
    vector_dir = base / "data_processed" / "vector"
    env = get_env()

    dtm_in = raster_dir / "DTM_05m.tif"
    dsm_in = raster_dir / "DSM_05m.tif"
    dtm_tif = raster_dir / "DTM_05m_filled.tif"
    dsm_tif = raster_dir / "DSM_05m_filled.tif"
    ndsm_tif = raster_dir / "nDSM_05m_filled.tif"
    hillshade_tif = raster_dir / "Hillshade_05m_filled.tif"
    slope_tif = raster_dir / "Slope_deg_05m_filled.tif"
    contour_gpkg = vector_dir / "Contour_1m_filled.gpkg"

    aoi = gpd.read_file(AOI_SHP)
    with rasterio.open(dtm_in) as src:
        if aoi.crs != src.crs:
            aoi = aoi.to_crs(src.crs)
        aoi_mask = features.rasterize(
            [(geom, 1) for geom in aoi.geometry],
            out_shape=(src.height, src.width),
            transform=src.transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)

    fill_and_clip(dtm_in, dtm_tif, aoi_mask, max_dist=300, smooth_iters=1, env=env)
    fill_and_clip(dsm_in, dsm_tif, aoi_mask, max_dist=30, smooth_iters=0, env=env)

    # Recompute nDSM
    print("Recomputing nDSM...", flush=True)
    with rasterio.open(dtm_tif) as src_dtm, rasterio.open(dsm_tif) as src_dsm:
        profile = src_dtm.profile.copy()
        dtm = src_dtm.read(1)
        dsm = src_dsm.read(1)
        valid = (dtm != -9999.0) & (dsm != -9999.0)
        ndsm = np.full_like(dtm, -9999.0, dtype="float32")
        ndsm[valid] = np.maximum(dsm[valid] - dtm[valid], 0.0)
        with rasterio.open(ndsm_tif, "w", **profile) as dst:
            dst.write(ndsm, 1)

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

    print("Done fixing holes and updating derivatives!", flush=True)


if __name__ == "__main__":
    main()
