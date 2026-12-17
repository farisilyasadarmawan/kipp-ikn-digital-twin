import json
import shutil
import struct
from pathlib import Path
import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio import features


def read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = acc["componentType"]
    atype = acc["type"]

    dtype_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    comp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dt = np.dtype(dtype_map[ctype])
    ncomp = comp_map[atype]

    byte_stride = bv.get("byteStride", dt.itemsize * ncomp)
    if byte_stride == dt.itemsize * ncomp:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * ncomp, offset=offset)
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    else:
        out = np.empty((count, ncomp), dtype=dt)
        for i in range(count):
            out[i] = np.frombuffer(bin_data, dtype=dt, count=ncomp, offset=offset + i * byte_stride)
        return out


def write_glb(positions: np.ndarray, normals: np.ndarray, indices: np.ndarray, out_path: Path, name: str):
    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_bytes = pad4(positions.astype(np.float32).tobytes())
    nrm_bytes = pad4(normals.astype(np.float32).tobytes())
    idx_bytes = pad4(indices.astype(np.uint32).tobytes())

    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_idx = off_nrm + len(nrm_bytes)
    bin_blob = pos_bytes + nrm_bytes + idx_bytes

    p_min = positions.min(axis=0).tolist()
    p_max = positions.max(axis=0).tolist()

    gltf = {
        "asset": {"version": "2.0", "generator": "KIPP_IKN_SketchUp_LOD2_Splitter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1},
                "indices": 2,
                "material": 0,
            }]
        }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.88, 0.90, 0.94, 1.0],
                "metallicFactor": 0.08,
                "roughnessFactor": 0.68,
            },
            "doubleSided": True,
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": int(len(positions)), "type": "VEC3", "min": p_min, "max": p_max},
            {"bufferView": 1, "componentType": 5126, "count": int(len(positions)), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": int(len(indices)), "type": "SCALAR"},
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


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    glb_in = Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\dae_sketchup\model_faris_lod2.glb")
    shp_in = Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\modelFARIS.shp")
    dtm_tif = base / "data_processed" / "raster" / "DTM_05m_filled.tif"

    web_data = base / "web" / "data"
    web_lod2 = web_data / "models_lod2"
    if web_lod2.exists():
        shutil.rmtree(web_lod2)
    web_lod2.mkdir(parents=True, exist_ok=True)

    # 1. Parse GLB
    raw = glb_in.read_bytes()
    j_len, _ = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, _ = struct.unpack("<II", raw[b_off : b_off + 8])
    bin_data = raw[b_off + 8 : b_off + 8 + b_len]

    prim = gltf["meshes"][0]["primitives"][0]
    indices = read_accessor(gltf, bin_data, prim["indices"]).astype(np.int64).ravel()
    pos_in = read_accessor(gltf, bin_data, prim["attributes"]["POSITION"]).astype(np.float64)
    nrm_in = read_accessor(gltf, bin_data, prim["attributes"]["NORMAL"]).astype(np.float32)

    # Convert SketchUp inches -> local meters (X=East, Y=North, Z=Up)
    pos_m = pos_in * 0.0254
    tris = indices.reshape(-1, 3)

    # 2. Group vertices by rounded spatial coordinate so split-normal faces stay connected
    rounded = np.round(pos_m, 2)
    _, inv_idx = np.unique(rounded, axis=0, return_inverse=True)
    n_uniq = int(inv_idx.max()) + 1

    parent = list(range(n_uniq))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b, c in tris:
        ia, ib, ic = int(inv_idx[a]), int(inv_idx[b]), int(inv_idx[c])
        union(ia, ib)
        union(ib, ic)

    tri_roots = np.array([find(int(inv_idx[t[0]])) for t in tris])
    uniq_roots = np.unique(tri_roots)
    print(f"Found {len(uniq_roots)} connected 3D building components in {glb_in.name}", flush=True)

    # 3. Load modelFARIS.shp & DTM
    gdf = gpd.read_file(shp_in)
    bounds = gdf.total_bounds
    ox = (bounds[0] + bounds[2]) / 2.0
    oy = (bounds[1] + bounds[3]) / 2.0

    with rasterio.open(dtm_tif) as sd:
        dtm = sd.read(1).astype("float32")
        tf = sd.transform

    transformer = pyproj.Transformer.from_crs("EPSG:32750", "EPSG:4326", always_xy=True)

    # Precompute shapefile centroids & base_elev
    shp_info = []
    for idx, row in gdf.iterrows():
        geom = row.geometry.buffer(0)
        mask = features.rasterize([(geom, 1)], out_shape=dtm.shape, transform=tf, fill=0, dtype="uint8").astype(bool)
        z_g = dtm[mask]
        z_g = z_g[z_g != -9999.0]
        base_elev = float(np.percentile(z_g, 10)) if len(z_g) > 0 else 25.0
        shp_info.append({
            "idx": idx,
            "bldg_id": f"B_{int(row['id']):02d}",
            "nama_objek": str(row["nama_objek"]),
            "jenis_objek": str(row["jenis_obj"]),
            "tinggi_m": round(float(row["tinggi_m"]), 2),
            "area_m2": round(float(row["luas_m2"]), 2),
            "base_elev_m": round(base_elev, 2),
            "cx": geom.centroid.x,
            "cy": geom.centroid.y,
            "geom": geom,
        })

    # 4. Match each 3D component to its polygon and export individual .glb
    matched_ids = set()
    manifest = []
    for r_id in uniq_roots:
        sub_tris = tris[tri_roots == r_id]
        used_v, remapped = np.unique(sub_tris, return_inverse=True)
        sub_pos_m = pos_m[used_v]
        sub_nrm = nrm_in[used_v]
        sub_tris_local = remapped.reshape(-1, 3)

        # Component centroid in UTM
        comp_cx = ox + float(sub_pos_m[:, 0].mean())
        comp_cy = oy + float(sub_pos_m[:, 1].mean())

        # Find closest shapefile building
        best = min(shp_info, key=lambda s: (s["cx"] - comp_cx) ** 2 + (s["cy"] - comp_cy) ** 2)
        dist = float(np.hypot(best["cx"] - comp_cx, best["cy"] - comp_cy))
        if best["bldg_id"] in matched_ids:
            print(f"  WARNING: duplicate match for {best['bldg_id']} (dist={dist:.2f}m)")
        matched_ids.add(best["bldg_id"])

        # Re-center around building's own centroid & convert Z-up (SketchUp) -> Y-up (glTF)
        rel_x = sub_pos_m[:, 0] - (best["cx"] - ox)
        rel_y = sub_pos_m[:, 1] - (best["cy"] - oy)
        rel_z = sub_pos_m[:, 2]
        gltf_pos = np.column_stack([rel_x, rel_z, -rel_y]).astype(np.float32)
        gltf_nrm = np.column_stack([sub_nrm[:, 0], sub_nrm[:, 2], -sub_nrm[:, 1]]).astype(np.float32)

        glb_name = f"{best['bldg_id']}.glb"
        write_glb(gltf_pos, gltf_nrm, sub_tris_local.ravel(), web_lod2 / glb_name, best["bldg_id"])

        lon, lat = transformer.transform(best["cx"], best["cy"])
        max_h_glb = round(float(rel_z.max()), 2)
        manifest.append({
            "bldg_id": best["bldg_id"],
            "nama_objek": best["nama_objek"],
            "jenis_objek": best["jenis_objek"],
            "lon": round(lon, 7),
            "lat": round(lat, 7),
            "base_elev_m": best["base_elev_m"],
            "tinggi_m": best["tinggi_m"],
            "tinggi_max_m": max_h_glb,
            "area_m2": best["area_m2"],
            "lod": "LOD2 (SketchUp)",
            "glb_file": glb_name,
        })
        print(f"  {glb_name} -> {best['nama_objek']} (match_dist={dist:.2f}m, h_model={max_h_glb}m)")

    manifest.sort(key=lambda m: m["bldg_id"])
    (web_lod2 / "lod2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Also update buildings_lod1.geojson in web/data/ to match these 23 buildings
    lod1_records = [{
        "bldg_id": s["bldg_id"],
        "nama_objek": s["nama_objek"],
        "jenis_objek": s["jenis_objek"],
        "tinggi_m": s["tinggi_m"],
        "base_elev_m": s["base_elev_m"],
        "area_m2": s["area_m2"],
        "lod": "LOD1",
        "geometry": s["geom"],
    } for s in shp_info]
    gpd.GeoDataFrame(lod1_records, crs="EPSG:32750").to_crs("EPSG:4326").to_file(
        web_data / "buildings_lod1.geojson", driver="GeoJSON"
    )
    print(f"\nSukses! {len(manifest)} gedung LOD2 SketchUp + atribut modelFARIS.shp terpasang ke WebGIS.")


if __name__ == "__main__":
    main()
