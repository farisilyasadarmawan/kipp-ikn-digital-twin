from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    rdir = base / "data_processed" / "raster"
    vdir = base / "data_processed" / "vector"

    ndsm_path = rdir / "nDSM_05m_final.tif"
    dtm_path = rdir / "DTM_05m_filled.tif"
    ortho_path = rdir / "Ortho_05m.tif"

    print("Reading nDSM, DTM, and Ortho_05m...", flush=True)
    with rasterio.open(ndsm_path) as sn, rasterio.open(dtm_path) as sd, rasterio.open(ortho_path) as so:
        ndsm = sn.read(1).astype("float32")
        dtm = sd.read(1).astype("float32")
        r = so.read(1).astype("float32")
        g = so.read(2).astype("float32")
        b = so.read(3).astype("float32")
        transform = sn.transform
        crs = sn.crs
        nd_val = sn.nodata if sn.nodata is not None else -9999.0

    # Normalized Excess Green Index (ExG) to mask trees/forest canopy
    rgb_sum = r + g + b + 1e-5
    exg = (2.0 * g - r - b) / rgb_sum
    is_veg = (exg > 0.05) & (g > r) & (g > b)

    valid = (ndsm != nd_val) & np.isfinite(ndsm) & (dtm != -9999.0)
    # Mask non-vegetation objects >= 3.5 m above ground
    mask = valid & (ndsm >= 3.5) & (~is_veg)

    # Clean noise & fill roof holes
    struct = np.ones((3, 3), dtype=bool)
    mask = ndimage.binary_opening(mask, structure=struct, iterations=2)
    mask = ndimage.binary_closing(mask, structure=struct, iterations=2)
    mask = ndimage.binary_fill_holes(mask)

    # Connected components (8-connectivity)
    labeled, num_feat = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    print(f"Initial connected components: {num_feat:,}", flush=True)

    # Filter components with >= 400 pixels (100 m2 at 0.5 m/px)
    counts = np.bincount(labeled.ravel())
    keep_ids = np.where(counts >= 400)[0]
    keep_ids = keep_ids[keep_ids != 0]
    print(f"Components >= 100 m2: {len(keep_ids)}", flush=True)

    # Keep only large components in labeled array
    keep_lut = np.zeros(num_feat + 1, dtype=bool)
    keep_lut[keep_ids] = True
    filtered_mask = keep_lut[labeled]

    # Polygonize
    records = []
    for geom_dict, val in features.shapes(labeled.astype("int32"), mask=filtered_mask, transform=transform):
        poly = shape(geom_dict).simplify(0.6, preserve_topology=True)
        if not poly.is_valid:
            poly = poly.buffer(0)
        area = poly.area
        if area < 100.0:
            continue
        records.append({"comp_id": int(val), "geometry": poly, "area_m2": round(area, 2)})

    gdf = gpd.GeoDataFrame(records, crs=crs)
    print(f"Polygons extracted: {len(gdf)}", flush=True)

    # Compute zonal stats directly from labeled array (super fast!)
    # Group pixels by comp_id
    comp_to_idx = {cid: i for i, cid in enumerate(gdf["comp_id"])}
    valid_px = filtered_mask
    px_cids = labeled[valid_px]
    px_ndsm = ndsm[valid_px]
    px_dtm = dtm[valid_px]

    # Sort by comp_id for fast slicing
    order = np.argsort(px_cids)
    px_cids = px_cids[order]
    px_ndsm = px_ndsm[order]
    px_dtm = px_dtm[order]
    uniq_cids, start_idx, cid_counts = np.unique(px_cids, return_index=True, return_counts=True)

    stats = {}
    for cid, st, cnt in zip(uniq_cids, start_idx, cid_counts):
        z_rel = px_ndsm[st : st + cnt]
        z_gnd = px_dtm[st : st + cnt]
        h_mean = float(np.mean(z_rel))
        h_p90 = float(np.percentile(z_rel, 90))
        h_max = float(np.max(z_rel))
        h_std = float(np.std(z_rel))
        base_z = float(np.percentile(z_gnd, 10))
        stats[int(cid)] = (
            round(h_mean, 2),
            round(h_p90, 2),
            round(h_max, 2),
            round(h_std, 2),
            round(base_z, 2),
        )

    gdf["height_mean_m"] = gdf["comp_id"].map(lambda c: stats[c][0])
    gdf["height_p90_m"] = gdf["comp_id"].map(lambda c: stats[c][1])
    gdf["height_max_m"] = gdf["comp_id"].map(lambda c: stats[c][2])
    gdf["ndsm_std_m"] = gdf["comp_id"].map(lambda c: stats[c][3])
    gdf["base_elev_m"] = gdf["comp_id"].map(lambda c: stats[c][4])

    # Sort by area descending and assign initial IDs & attributes
    gdf = gdf.sort_values("area_m2", ascending=False).reset_index(drop=True)
    gdf["bldg_id"] = [f"B_{i+1:03d}" for i in range(len(gdf))]
    gdf["nama_objek"] = [f"Bangunan_KIPP_{i+1:03d}" for i in range(len(gdf))]
    gdf["jenis_objek"] = np.where(gdf["height_p90_m"] >= 20.0, "Gedung Tinggi / Pemerintahan", "Bangunan / Fasilitas")
    gdf["tinggi_m"] = gdf["height_p90_m"]

    out_gpkg = vdir / "building_candidates.gpkg"
    if out_gpkg.exists():
        out_gpkg.unlink()
    gdf.to_file(out_gpkg, driver="GPKG")

    # Save top 30 largest buildings in WGS84 GeoJSON for quick WebGIS preview
    top30 = gdf.head(30).to_crs("EPSG:4326")
    out_json = vdir / "building_candidates_top30.geojson"
    top30.to_file(out_json, driver="GeoJSON")

    print(f"\nSaved {len(gdf)} candidates -> {out_gpkg}")
    print(f"Saved top 30 -> {out_json}")
    print("\nTop 10 largest candidates:")
    print(gdf[["bldg_id", "area_m2", "tinggi_m", "height_max_m", "base_elev_m", "ndsm_std_m"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
