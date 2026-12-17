import json
import shutil
import struct
from pathlib import Path
import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio import features
from scipy import ndimage
from scipy.spatial import Delaunay
from shapely.geometry import Point, Polygon, shape


def build_glb(positions: np.ndarray, normals: np.ndarray, colors: np.ndarray, indices: np.ndarray, out_path: Path):
    """Write a valid glTF 2.0 binary (.glb) with POSITION, NORMAL, COLOR_0 (uint8 RGBA), and uint32 indices."""
    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_bytes = pad4(positions.astype(np.float32).tobytes())
    nrm_bytes = pad4(normals.astype(np.float32).tobytes())
    col_bytes = pad4(colors.astype(np.uint8).tobytes())
    idx_bytes = pad4(indices.astype(np.uint32).tobytes())

    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_col = off_nrm + len(nrm_bytes)
    off_idx = off_col + len(col_bytes)
    bin_blob = pos_bytes + nrm_bytes + col_bytes + idx_bytes

    p_min = positions.min(axis=0).tolist()
    p_max = positions.max(axis=0).tolist()

    gltf = {
        "asset": {"version": "2.0", "generator": "KIPP_IKN_LOD2_Clean"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": out_path.stem}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                "indices": 3,
                "material": 0,
            }]
        }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.08,
                "roughnessFactor": 0.72,
            },
            "doubleSided": True,
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_col, "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": int(len(positions)), "type": "VEC3", "min": p_min, "max": p_max},
            {"bufferView": 1, "componentType": 5126, "count": int(len(positions)), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5121, "count": int(len(positions)), "type": "VEC4", "normalized": True},
            {"bufferView": 3, "componentType": 5125, "count": int(len(indices)), "type": "SCALAR"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    if len(json_bytes) % 4:
        json_bytes += b" " * (4 - len(json_bytes) % 4)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk_json = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk_bin = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    out_path.write_bytes(header + chunk_json + chunk_bin)


def compute_flat_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    fn = fn / norms
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    vlen = np.linalg.norm(vn, axis=1, keepdims=True)
    vlen = np.where(vlen < 1e-8, 1.0, vlen)
    return (vn / vlen).astype(np.float32)


def extrude_flat_prism(poly: Polygon, cx: float, cy: float, z_bot_rel: float, z_top_rel: float,
                       wall_rgba: list[int], roof_rgba: list[int]):
    """Create crisp flat-roofed prism vertices, colors, and triangles for a polygon."""
    poly_s = poly.simplify(0.4, preserve_topology=True)
    if poly_s.geom_type == "MultiPolygon":
        poly_s = max(poly_s.geoms, key=lambda g: g.area)

    coords = np.array(poly_s.exterior.coords[:-1], dtype=np.float64)
    n = len(coords)
    if n < 3:
        return None

    # Triangulate flat roof using Delaunay constrained to polygon centroid check
    tri = Delaunay(coords)
    roof_tris = []
    for s in tri.simplices:
        tri_c = Point(coords[s, 0].mean(), coords[s, 1].mean())
        if poly_s.contains(tri_c):
            roof_tris.append([s[0], s[2], s[1]])
    if not roof_tris:
        return None

    roof_verts = np.column_stack([
        coords[:, 0] - cx,
        np.full(n, z_top_rel, dtype=np.float64),
        -(coords[:, 1] - cy),
    ]).astype(np.float32)
    roof_cols = np.tile(np.array(roof_rgba, dtype=np.uint8), (n, 1))
    roof_tris = np.array(roof_tris, dtype=np.uint32)

    # Vertical walls
    wall_verts = []
    wall_cols = []
    wall_tris = []
    off = len(roof_verts)
    for i in range(n):
        j = (i + 1) % n
        x0, y0 = coords[i]
        x1, y1 = coords[j]
        vi = off + len(wall_verts)
        wall_verts.extend([
            [x0 - cx, z_bot_rel, -(y0 - cy)],
            [x1 - cx, z_bot_rel, -(y1 - cy)],
            [x1 - cx, z_top_rel, -(y1 - cy)],
            [x0 - cx, z_top_rel, -(y0 - cy)],
        ])
        wall_cols.extend([wall_rgba] * 4)
        wall_tris.extend([[vi, vi + 1, vi + 2], [vi, vi + 2, vi + 3]])

    verts = np.vstack([roof_verts, np.array(wall_verts, dtype=np.float32)])
    cols = np.vstack([roof_cols, np.array(wall_cols, dtype=np.uint8)])
    tris = np.vstack([roof_tris, np.array(wall_tris, dtype=np.uint32)])
    return verts, cols, tris


def create_clean_pitched_lod2(poly: Polygon, cx: float, cy: float, base_z: float, eave_z: float,
                              dsm_gauss: np.ndarray, tf, roof_rgba: list[int], wall_rgba: list[int], out_glb: Path):
    """Smooth pitched/hipped LOD2 roof with uniform crisp eave walls (zero edge drop spikes)."""
    poly_s = poly.simplify(0.4, preserve_topology=True)
    if poly_s.geom_type == "MultiPolygon":
        poly_s = max(poly_s.geoms, key=lambda g: g.area)

    ext = poly_s.exterior
    n_seg = max(int(np.ceil(ext.length / 2.5)), 12)
    perim_pts = np.array([ext.interpolate(d).coords[0][:2] for d in np.linspace(0, ext.length, n_seg, endpoint=False)])

    minx, miny, maxx, maxy = poly_s.bounds
    gx = np.arange(minx + 1.0, maxx, 1.5)
    gy = np.arange(miny + 1.0, maxy, 1.5)
    gxx, gyy = np.meshgrid(gx, gy)
    cand = np.column_stack([gxx.ravel(), gyy.ravel()])
    int_pts = np.array([p for p in cand if poly_s.contains(Point(p[0], p[1])) and ext.distance(Point(p[0], p[1])) > 1.0])

    all_xy = np.vstack([perim_pts, int_pts]) if len(int_pts) > 0 else perim_pts
    n_perim = len(perim_pts)

    # Sample smoothed DSM for interior, clamp perimeter strictly to eave_z
    cols_idx = np.clip(((all_xy[:, 0] - tf.c) / tf.a - 0.5).astype(int), 0, dsm_gauss.shape[1] - 1)
    rows_idx = np.clip(((all_xy[:, 1] - tf.f) / tf.e - 0.5).astype(int), 0, dsm_gauss.shape[0] - 1)
    roof_z = np.maximum(dsm_gauss[rows_idx, cols_idx], eave_z)
    roof_z[:n_perim] = eave_z

    tri = Delaunay(all_xy)
    kept = [[s[0], s[2], s[1]] for s in tri.simplices if poly_s.contains(Point(all_xy[s, 0].mean(), all_xy[s, 1].mean()))]
    roof_tris = np.array(kept, dtype=np.uint32)

    roof_verts = np.column_stack([all_xy[:, 0] - cx, roof_z - base_z, -(all_xy[:, 1] - cy)]).astype(np.float32)
    roof_cols = np.tile(np.array(roof_rgba, dtype=np.uint8), (len(all_xy), 1))

    eave_rel = eave_z - base_z
    wall_verts, wall_cols, wall_tris = [], [], []
    off = len(roof_verts)
    for i in range(n_perim):
        j = (i + 1) % n_perim
        x0, y0 = perim_pts[i]
        x1, y1 = perim_pts[j]
        vi = off + len(wall_verts)
        wall_verts.extend([
            [x0 - cx, -1.5, -(y0 - cy)],
            [x1 - cx, -1.5, -(y1 - cy)],
            [x1 - cx, eave_rel, -(y1 - cy)],
            [x0 - cx, eave_rel, -(y0 - cy)],
        ])
        wall_cols.extend([wall_rgba] * 4)
        wall_tris.extend([[vi, vi + 1, vi + 2], [vi, vi + 2, vi + 3]])

    verts = np.vstack([roof_verts, np.array(wall_verts, dtype=np.float32)])
    cols = np.vstack([roof_cols, np.array(wall_cols, dtype=np.uint8)])
    tris = np.vstack([roof_tris, np.array(wall_tris, dtype=np.uint32)])
    build_glb(verts, compute_flat_normals(verts, tris), cols, tris.ravel(), out_glb)


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    in_shp = Path(r"D:\Documents\Sem 5\Digital Twin\Ekstruksi\digitMERGE.shp")
    rdir = base / "data_processed" / "raster"
    vdir = base / "data_processed" / "vector"
    lod2_dir = base / "data_processed" / "models_lod2"
    web_lod2 = base / "web" / "data" / "models_lod2"
    lod2_dir.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(in_shp)
    gdf["wkb_key"] = gdf.geometry.apply(lambda g: g.buffer(0).wkb)
    gdf = gdf.drop_duplicates(subset=["wkb_key"]).drop(columns=["wkb_key"]).reset_index(drop=True)

    with rasterio.open(rdir / "DTM_05m_filled.tif") as sd, \
         rasterio.open(rdir / "DSM_05m_final.tif") as ss, \
         rasterio.open(rdir / "nDSM_05m_final.tif") as sn, \
         rasterio.open(rdir / "Ortho_05m.tif") as so:
        dtm = sd.read(1).astype("float32")
        dsm = ss.read(1).astype("float32")
        ndsm = sn.read(1).astype("float32")
        r_b = so.read(1).astype("float32")
        g_b = so.read(2).astype("float32")
        b_b = so.read(3).astype("float32")
        tf = sd.transform

    # Smooth DSM for pitched roofs
    dsm_clean = np.where(dsm == -9999.0, dtm, dsm)
    dsm_gauss = ndimage.gaussian_filter(ndimage.median_filter(dsm_clean, size=3), sigma=2.5)

    transformer = pyproj.Transformer.from_crs("EPSG:32750", "EPSG:4326", always_xy=True)
    wall_rgba = [226, 232, 240, 255]  # crisp architectural off-white/slate

    records, manifest = [], []
    for idx, row in gdf.iterrows():
        geom = row.geometry.buffer(0)
        bldg_id = f"B_{idx+1:02d}"
        full_mask = features.rasterize([(geom, 1)], out_shape=dtm.shape, transform=tf, fill=0, dtype="uint8").astype(bool)
        inner_poly = geom.buffer(-1.5)
        if inner_poly.is_empty:
            inner_poly = geom
        inner_mask = features.rasterize([(inner_poly, 1)], out_shape=dtm.shape, transform=tf, fill=0, dtype="uint8").astype(bool)

        z_g = dtm[full_mask]
        z_r = ndsm[full_mask]
        z_dsm_in = dsm_clean[inner_mask]

        base_elev = float(np.percentile(z_g[z_g != -9999.0], 10))
        h_p90 = float(np.percentile(z_r[z_r != -9999.0], 90))
        h_max = float(np.max(z_r[z_r != -9999.0]))
        area_m2 = float(geom.area)

        # Average roof color from Orthophoto inside inner_mask (clamped so it's clean)
        mr = int(np.clip(np.median(r_b[inner_mask]), 60, 215))
        mg = int(np.clip(np.median(g_b[inner_mask]), 60, 215))
        mb = int(np.clip(np.median(b_b[inner_mask]), 60, 215))
        roof_rgba = [mr, mg, mb, 255]

        p25, p60, p75 = np.percentile(z_dsm_in, [25, 60, 75])
        iqr = p75 - p25
        cx, cy = geom.centroid.x, geom.centroid.y
        lon, lat = transformer.transform(cx, cy)
        glb_name = f"{bldg_id}.glb"

        if iqr <= 2.3 or h_p90 >= 20.0:
            # Flat / Stepped Flat Roof (LOD2 stepped penthouse)
            roof_type = "Flat / Stepped (LOD2)"
            z_main_rel = float(p60 - base_elev)
            main_res = extrude_flat_prism(geom, cx, cy, -1.5, z_main_rel, wall_rgba, roof_rgba)
            verts, cols, tris = main_res

            # Detect upper tier / penthouse (>= 1.6 m above p60, area >= 35 m2)
            up_mask = inner_mask & (dsm_clean >= p60 + 1.6)
            up_mask = ndimage.binary_opening(up_mask, iterations=2)
            up_mask = ndimage.binary_closing(up_mask, iterations=1)
            labeled, n_up = ndimage.label(up_mask)
            for uid in range(1, n_up + 1):
                comp = labeled == uid
                if comp.sum() * 0.25 < 35.0:
                    continue
                z_up_rel = float(np.percentile(dsm_clean[comp], 75) - base_elev)
                if z_up_rel - z_main_rel < 1.5:
                    continue
                for g_dict, val in features.shapes(comp.astype("uint8"), mask=comp, transform=tf):
                    up_poly = shape(g_dict).simplify(0.6, preserve_topology=True).buffer(0)
                    if up_poly.area < 35.0:
                        continue
                    up_res = extrude_flat_prism(
                        up_poly, cx, cy, z_main_rel - 0.1, z_up_rel,
                        [203, 213, 225, 255], [90, 102, 118, 255]
                    )
                    if up_res is not None:
                        uv, uc, ut = up_res
                        ut = ut + len(verts)
                        verts = np.vstack([verts, uv])
                        cols = np.vstack([cols, uc])
                        tris = np.vstack([tris, ut])

            build_glb(verts, compute_flat_normals(verts, tris), cols, tris.ravel(), lod2_dir / glb_name)
        else:
            # Smooth Pitched / Hipped Roof (LOD2)
            roof_type = "Pitched / Hipped (LOD2)"
            eave_z = float(np.percentile(z_dsm_in, 15))
            create_clean_pitched_lod2(geom, cx, cy, base_elev, eave_z, dsm_gauss, tf, roof_rgba, wall_rgba, lod2_dir / glb_name)

        jenis = "Gedung Tinggi / Tower (>= 40 m)" if h_p90 >= 40.0 else (
            "Gedung Menengah (20-40 m)" if h_p90 >= 20.0 else "Bangunan / Fasilitas (< 20 m)"
        )
        nama = f"Gedung_KIPP_{idx+1:02d}"
        records.append({
            "bldg_id": bldg_id, "nama_objek": nama, "jenis_objek": jenis,
            "tinggi_m": round(h_p90, 2), "tinggi_max_m": round(h_max, 2),
            "base_elev_m": round(base_elev, 2), "area_m2": round(area_m2, 2),
            "lod": roof_type, "geometry": geom,
        })
        manifest.append({
            "bldg_id": bldg_id, "nama_objek": nama, "jenis_objek": jenis,
            "lon": round(lon, 7), "lat": round(lat, 7),
            "base_elev_m": round(base_elev, 2), "tinggi_m": round(h_p90, 2),
            "tinggi_max_m": round(h_max, 2), "area_m2": round(area_m2, 2),
            "lod": roof_type, "glb_file": glb_name,
        })
        print(f"  {glb_name} | {roof_type:24s} | h={h_p90:5.1f}m | base={base_elev:5.1f}m", flush=True)

    out_gdf = gpd.GeoDataFrame(records, crs="EPSG:32750")
    out_gpkg = vdir / "buildings_final.gpkg"
    if out_gpkg.exists():
        out_gpkg.unlink()
    out_gdf.to_file(out_gpkg, driver="GPKG")
    out_gdf.to_crs("EPSG:4326").to_file(vdir / "buildings_lod1.geojson", driver="GeoJSON")
    (lod2_dir / "lod2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Sync to web/data/
    if web_lod2.exists():
        shutil.rmtree(web_lod2)
    shutil.copytree(lod2_dir, web_lod2)
    shutil.copy2(vdir / "buildings_lod1.geojson", base / "web" / "data" / "buildings_lod1.geojson")
    print("\nClean LOD2 models rebuilt and synced to web/data/!", flush=True)


if __name__ == "__main__":
    main()
