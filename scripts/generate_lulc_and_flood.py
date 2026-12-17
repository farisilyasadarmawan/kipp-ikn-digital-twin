import json
import os
import shutil
import subprocess
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from scipy import ndimage

QGIS_ROOT = r"C:\Program Files\QGIS 3.44.3"
QGIS_BIN = os.path.join(QGIS_ROOT, "bin")
QGIS_PY = os.path.join(QGIS_ROOT, "apps", "Python312", "python.exe")
GDAL2TILES = os.path.join(QGIS_ROOT, "apps", "Python312", "Lib", "site-packages", "osgeo_utils", "gdal2tiles.py")
AOI_SHP = Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_AOI\aoi_crop.shp")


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
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stderr}\n{proc.stdout}")


def export_class_tiles(class_mask: np.ndarray, rgba: tuple[int, int, int, int], profile: dict,
                       tmp_dir: Path, out_tiles_dir: Path, name: str, env: dict):
    tif_32750 = tmp_dir / f"{name}_32750.tif"
    tif_3857 = tmp_dir / f"{name}_3857.tif"

    h, w = class_mask.shape
    out_rgba = np.zeros((4, h, w), dtype=np.uint8)
    for b_idx, val in enumerate(rgba):
        out_rgba[b_idx, class_mask] = val

    prof = profile.copy()
    prof.update(count=4, dtype="uint8", nodata=None, compress="lzw", tiled=True)
    with rasterio.open(tif_32750, "w", **prof) as dst:
        dst.write(out_rgba)

    run([
        os.path.join(QGIS_BIN, "gdalwarp.exe"),
        "-t_srs", "EPSG:3857",
        "-r", "near",
        "-co", "COMPRESS=LZW",
        "-overwrite",
        str(tif_32750),
        str(tif_3857),
    ], env)

    if out_tiles_dir.exists():
        shutil.rmtree(out_tiles_dir)
    run([
        QGIS_PY, GDAL2TILES,
        "--xyz", "-z", "13-16", "--processes=4", "-w", "none",
        str(tif_3857), str(out_tiles_dir),
    ], env)

    tif_32750.unlink(missing_ok=True)
    tif_3857.unlink(missing_ok=True)


def compute_depression_and_twi(dtm_coarse: np.ndarray, slope_coarse: np.ndarray, valid_coarse: np.ndarray):
    """Compute local topographic depression depth (m) and normalized topographic wetness/lowland index."""
    # Fill outside valid with high elevation so morphological reconstruction fills interior sinks cleanly
    work = dtm_coarse.copy()
    max_elev = float(work[valid_coarse].max()) + 50.0
    work[~valid_coarse] = max_elev

    # Morphological reconstruction by erosion (priority-flood equivalent for closed depressions)
    # Seed is max_elev everywhere inside except boundary pixels where it equals actual DTM
    seed = np.full_like(work, max_elev)
    eroded_valid = ndimage.binary_erosion(valid_coarse, iterations=1)
    boundary = valid_coarse & (~eroded_valid)
    seed[boundary] = work[boundary]
    seed[~valid_coarse] = max_elev

    # Iterative geodesic erosion (fast on 875x750 grid)
    prev = seed
    struct = np.ones((3, 3), dtype=bool)
    for _ in range(400):
        curr = np.maximum(ndimage.grey_erosion(prev, footprint=struct), work)
        if np.array_equal(curr, prev):
            break
        prev = curr

    sink_depth = np.maximum(prev - work, 0.0)
    sink_depth[~valid_coarse] = 0.0

    # Local relative elevation against 80m neighborhood (captures valley bottoms / drainage corridors)
    local_min = ndimage.minimum_filter(work, size=21)
    local_max = ndimage.maximum_filter(np.where(valid_coarse, dtm_coarse, -9999.0), size=21)
    rel_pos = np.clip((dtm_coarse - local_min) / np.maximum(local_max - local_min, 1.0), 0.0, 1.0)

    # Low slope + low relative topographic position = high ponding susceptibility
    slope_factor = np.clip(1.0 - (slope_coarse / 8.0), 0.0, 1.0)
    valley_index = np.clip((1.0 - rel_pos) * slope_factor, 0.0, 1.0)
    valley_index[~valid_coarse] = 0.0

    return sink_depth.astype(np.float32), valley_index.astype(np.float32)


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    rdir = base / "data_processed" / "raster"
    web_data = base / "web" / "data"
    tmp_dir = web_data / "_tmp_lulc"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = get_qgis_env()

    print("1. Reading Ortho, nDSM, Slope, DTM, and AOI...", flush=True)
    aoi = gpd.read_file(AOI_SHP)
    with rasterio.open(rdir / "Ortho_05m.tif") as so, \
         rasterio.open(rdir / "nDSM_05m_final.tif") as sn, \
         rasterio.open(rdir / "Slope_deg_05m_filled.tif") as ss, \
         rasterio.open(rdir / "DTM_05m_filled.tif") as sd:
        profile = sd.profile.copy()
        r = so.read(1).astype("float32")
        g = so.read(2).astype("float32")
        b = so.read(3).astype("float32")
        ndsm = sn.read(1).astype("float32")
        slope = ss.read(1).astype("float32")
        dtm = sd.read(1).astype("float32")

        if aoi.crs != sd.crs:
            aoi = aoi.to_crs(sd.crs)
        aoi_mask = features.rasterize(
            [(geom, 1) for geom in aoi.geometry],
            out_shape=(sd.height, sd.width),
            transform=sd.transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)

    valid = aoi_mask & (dtm != -9999.0) & (ndsm != -9999.0) & (slope != -9999.0)
    rgb_sum = r + g + b + 1e-5
    brightness = rgb_sum / 3.0
    exg = (2.0 * g - r - b) / rgb_sum
    sat = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) / (np.maximum(np.maximum(r, g), b) + 1e-5)

    # 2. Classify 4 Land Cover classes:
    # 1 = Tubuh Air, 2 = Vegetasi, 3 = Lahan Terbangun, 4 = Lahan Terbuka
    print("2. Classifying 4 Land Cover classes...", flush=True)
    # Class 1: Water bodies (flat, low nDSM, dark/greenish-blue water surface, >= 25 m2)
    water_raw = valid & (ndsm < 0.8) & (slope < 3.5) & (brightness < 92.0) & (r < 90.0) & (exg < 0.05)
    water_clean = ndimage.binary_opening(water_raw, iterations=2)
    water_clean = ndimage.binary_closing(water_clean, iterations=2)
    lbl_w, nw = ndimage.label(water_clean)
    if nw > 0:
        counts_w = np.bincount(lbl_w.ravel())
        keep_w = np.zeros(nw + 1, dtype=bool)
        keep_w[np.where(counts_w >= 100)[0]] = True
        keep_w[0] = False
        is_water = keep_w[lbl_w]
    else:
        is_water = np.zeros_like(valid)

    # Class 2: Vegetation (high ExG or green canopy)
    is_veg = valid & (~is_water) & (((exg > 0.04) & (g > r)) | ((ndsm >= 1.5) & (exg > 0.015) & (g >= r)))

    # Class 3: Built-up (structures >= 3.0m OR paved roads/concrete: low nDSM, neutral gray/low saturation)
    is_structure = valid & (~is_water) & (~is_veg) & (ndsm >= 3.0)
    is_pavement = valid & (~is_water) & (~is_veg) & (ndsm < 3.0) & (sat < 0.16) & (brightness >= 75.0) & (brightness <= 215.0)
    is_built = is_structure | is_pavement

    # Class 4: Open land (bare soil / construction earthworks)
    is_open = valid & (~is_water) & (~is_veg) & (~is_built)

    lc = np.zeros(dtm.shape, dtype=np.uint8)
    lc[is_water] = 1
    lc[is_veg] = 2
    lc[is_built] = 3
    lc[is_open] = 4

    lc_tif = rdir / "LandCover_05m.tif"
    lc_prof = profile.copy()
    lc_prof.update(dtype="uint8", nodata=0, compress="lzw", tiled=True)
    with rasterio.open(lc_tif, "w", **lc_prof) as dst:
        dst.write(lc, 1)

    px_area_ha = (0.5 * 0.5) / 10000.0
    total_valid = int(valid.sum())
    stats = {
        "total_ha": round(total_valid * px_area_ha, 2),
        "classes": [
            {"id": 1, "key": "water", "name": "Tubuh Air", "color": "#6fa8dc", "ha": round(int(is_water.sum()) * px_area_ha, 2), "pct": round(float(is_water.sum()) / total_valid * 100, 1)},
            {"id": 2, "key": "veg", "name": "Vegetasi", "color": "#8fbc8f", "ha": round(int(is_veg.sum()) * px_area_ha, 2), "pct": round(float(is_veg.sum()) / total_valid * 100, 1)},
            {"id": 3, "key": "built", "name": "Lahan Terbangun", "color": "#7b8fa1", "ha": round(int(is_built.sum()) * px_area_ha, 2), "pct": round(float(is_built.sum()) / total_valid * 100, 1)},
            {"id": 4, "key": "open", "name": "Lahan Terbuka", "color": "#d2b48c", "ha": round(int(is_open.sum()) * px_area_ha, 2), "pct": round(float(is_open.sum()) / total_valid * 100, 1)},
        ],
    }
    (web_data / "landcover_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Land Cover stats:", json.dumps(stats, indent=2), flush=True)

    # 3. Export 4 separate XYZ tile layers (so each class can be toggled independently)
    print("3. Exporting 4 Land Cover XYZ tile layers...", flush=True)
    export_class_tiles(is_water, (111, 168, 220, 215), profile, tmp_dir, web_data / "lc_water_tiles", "lc_water", env)
    export_class_tiles(is_veg, (143, 188, 143, 210), profile, tmp_dir, web_data / "lc_veg_tiles", "lc_veg", env)
    export_class_tiles(is_built, (123, 143, 161, 215), profile, tmp_dir, web_data / "lc_built_tiles", "lc_built", env)
    export_class_tiles(is_open, (210, 180, 140, 210), profile, tmp_dir, web_data / "lc_open_tiles", "lc_open", env)

    # 4. Generate Topographic Ponding / Flood Potential Grid (EPSG:4326, 750x875)
    print("4. Computing DTM depression + runoff grid for Flood Simulation...", flush=True)
    runoff = np.zeros(dtm.shape, dtype=np.float32)
    runoff[is_water] = 1.00
    runoff[is_built] = 0.85
    runoff[is_open] = 0.55
    runoff[is_veg] = 0.25

    # Warp DTM, Slope, Runoff, and AOI mask to 750x875 EPSG:4326 (same bounds as dtm_meta.json)
    dtm_meta = json.loads((web_data / "dtm_meta.json").read_text(encoding="utf-8"))
    w_c, h_c = 750, 875
    te_args = ["-t_srs", "EPSG:4326", "-te", str(dtm_meta["west"]), str(dtm_meta["south"]), str(dtm_meta["east"]), str(dtm_meta["north"]), "-ts", str(w_c), str(h_c), "-overwrite"]

    runoff_tif = tmp_dir / "runoff_32750.tif"
    runoff_prof = profile.copy()
    runoff_prof.update(dtype="float32", nodata=0.0, compress="lzw")
    with rasterio.open(runoff_tif, "w", **runoff_prof) as dst:
        dst.write(runoff, 1)

    dtm_c_tif = tmp_dir / "dtm_c.tif"
    slope_c_tif = tmp_dir / "slope_c.tif"
    runoff_c_tif = tmp_dir / "runoff_c.tif"

    run([os.path.join(QGIS_BIN, "gdalwarp.exe"), *te_args, "-r", "bilinear", "-dstnodata", "-9999", str(rdir / "DTM_05m_filled.tif"), str(dtm_c_tif)], env)
    run([os.path.join(QGIS_BIN, "gdalwarp.exe"), *te_args, "-r", "bilinear", "-dstnodata", "-9999", str(rdir / "Slope_deg_05m_filled.tif"), str(slope_c_tif)], env)
    run([os.path.join(QGIS_BIN, "gdalwarp.exe"), *te_args, "-r", "bilinear", "-dstnodata", "0", str(runoff_tif), str(runoff_c_tif)], env)

    with rasterio.open(dtm_c_tif) as sd_c, rasterio.open(slope_c_tif) as ss_c, rasterio.open(runoff_c_tif) as sr_c:
        dtm_c = sd_c.read(1).astype(np.float32)
        slope_c = ss_c.read(1).astype(np.float32)
        runoff_c = sr_c.read(1).astype(np.float32)

    valid_c = (dtm_c != -9999.0) & (slope_c != -9999.0) & (runoff_c > 0.0)
    sink_depth, valley_index = compute_depression_and_twi(dtm_c, slope_c, valid_c)

    # Save interleaved or separate Float32 arrays: [sink_depth, valley_index, runoff_c]
    # Also compute pixel area in ha at KIPP IKN latitude (~-0.97 deg)
    dlon_m = (dtm_meta["east"] - dtm_meta["west"]) / w_c * 111320.0
    dlat_m = (dtm_meta["north"] - dtm_meta["south"]) / h_c * 110574.0
    cell_ha = (dlon_m * dlat_m) / 10000.0

    stacked = np.stack([sink_depth, valley_index, runoff_c], axis=0).astype(np.float32)
    (web_data / "flood_grid.bin").write_bytes(stacked.tobytes())
    flood_meta = {
        "west": dtm_meta["west"],
        "south": dtm_meta["south"],
        "east": dtm_meta["east"],
        "north": dtm_meta["north"],
        "width": w_c,
        "height": h_c,
        "cell_ha": round(cell_ha, 6),
        "valid_cells": int(valid_c.sum()),
        "total_ha": round(int(valid_c.sum()) * cell_ha, 2),
    }
    (web_data / "flood_meta.json").write_text(json.dumps(flood_meta, indent=2), encoding="utf-8")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Done! Land Cover tiles & Flood Simulation grid ready.", flush=True)


if __name__ == "__main__":
    main()
