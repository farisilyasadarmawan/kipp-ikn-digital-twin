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


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    raster_dir = base / "data_processed" / "raster"
    env = get_env()

    dtm_path = raster_dir / "DTM_05m_filled.tif"
    dsm_in = raster_dir / "DSM_05m.tif"
    dsm_out = raster_dir / "DSM_05m_clean.tif"
    ndsm_out = raster_dir / "nDSM_05m_clean.tif"

    aoi = gpd.read_file(AOI_SHP)
    with rasterio.open(dtm_path) as src_dtm, rasterio.open(dsm_in) as src_dsm:
        profile = src_dtm.profile.copy()
        dtm = src_dtm.read(1).astype("float32")
        dsm = src_dsm.read(1).astype("float32")
        nd = src_dsm.nodata if src_dsm.nodata is not None else -9999.0

        if aoi.crs != src_dtm.crs:
            aoi = aoi.to_crs(src_dtm.crs)
        aoi_mask = features.rasterize(
            [(geom, 1) for geom in aoi.geometry],
            out_shape=(src_dtm.height, src_dtm.width),
            transform=src_dtm.transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)

    valid_dsm = (dsm != nd) & np.isfinite(dsm)
    holes_before = int((aoi_mask & (~valid_dsm)).sum())

    # Fill DSM holes up to 300 px (150 m) and fallback to DTM if any remain
    dsm_filled = fillnodata(dsm, mask=valid_dsm, max_search_distance=300, smoothing_iterations=0)
    still_missing = aoi_mask & ((dsm_filled == nd) | (~np.isfinite(dsm_filled)))
    dsm_filled[still_missing] = dtm[still_missing]

    # Enforce DSM >= DTM inside AOI and clip outside AOI
    dsm_filled[aoi_mask] = np.maximum(dsm_filled[aoi_mask], dtm[aoi_mask])
    dsm_filled[~aoi_mask] = -9999.0

    holes_after = int((aoi_mask & (dsm_filled == -9999.0)).sum())
    print(f"DSM_05m_clean.tif: holes inside AOI {holes_before} -> {holes_after}", flush=True)

    profile.update(compress="lzw", tiled=True, nodata=-9999.0, dtype="float32")
    with rasterio.open(dsm_out, "w", **profile) as dst:
        dst.write(dsm_filled, 1)

    subprocess.run(
        [os.path.join(QGIS_BIN, "gdaladdo.exe"), "-r", "average", str(dsm_out), "2", "4", "8", "16"],
        env=env, check=True, capture_output=True
    )

    # Recompute nDSM_05m_clean.tif
    ndsm = np.full_like(dtm, -9999.0, dtype="float32")
    ndsm[aoi_mask] = np.maximum(dsm_filled[aoi_mask] - dtm[aoi_mask], 0.0)
    with rasterio.open(ndsm_out, "w", **profile) as dst:
        dst.write(ndsm, 1)

    subprocess.run(
        [os.path.join(QGIS_BIN, "gdaladdo.exe"), "-r", "average", str(ndsm_out), "2", "4", "8", "16"],
        env=env, check=True, capture_output=True
    )

    # Quantitative QA/QC summary
    dtm_vals = dtm[aoi_mask]
    dsm_vals = dsm_filled[aoi_mask]
    ndsm_vals = ndsm[aoi_mask]
    print("\n=== QA/QC RINGKASAN RASTER (DALAM AOI) ===", flush=True)
    print(f"Total piksel AOI       : {int(aoi_mask.sum()):,}")
    print(f"DTM NoData dalam AOI   : {int((dtm_vals == -9999.0).sum())}")
    print(f"DSM NoData dalam AOI   : {int((dsm_vals == -9999.0).sum())}")
    print(f"DTM  (min/max/mean)    : {dtm_vals.min():.3f} / {dtm_vals.max():.3f} / {dtm_vals.mean():.3f} m")
    print(f"DSM  (min/max/mean)    : {dsm_vals.min():.3f} / {dsm_vals.max():.3f} / {dsm_vals.mean():.3f} m")
    print(f"nDSM (min/max/mean)    : {ndsm_vals.min():.3f} / {ndsm_vals.max():.3f} / {ndsm_vals.mean():.3f} m")
    print(f"Piksel DSM < DTM       : {int((dsm_vals < dtm_vals).sum())}")


if __name__ == "__main__":
    main()
