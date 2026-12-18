import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio import features
from shapely.geometry import Point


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
    stride = bv.get("byteStride", dt.itemsize * ncomp)
    if stride == dt.itemsize * ncomp:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * ncomp, offset=offset)
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    out = np.empty((count, ncomp), dtype=dt)
    for i in range(count):
        out[i] = np.frombuffer(bin_data, dtype=dt, count=ncomp, offset=offset + i * stride)
    return out


def extract_glb_in_utm_local(glb_path: Path):
    """Extract all geometry from a GLB as (verts_ENU, tris, rgba_per_tri) in local meters (East, North, Up)."""
    raw = glb_path.read_bytes()
    j_len, _ = struct.unpack("<II", raw[12:20])
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, _ = struct.unpack("<II", raw[b_off : b_off + 8])
    bin_data = raw[b_off + 8 : b_off + 8 + b_len]

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    mats = gltf.get("materials", [])

    def node_matrix(n):
        if "matrix" in n:
            return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        M = np.eye(4)
        if "scale" in n:
            s = n["scale"]
            M = M @ np.diag([s[0], s[1], s[2], 1.0])
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
                [0, 0, 0, 1],
            ])
            M = R @ M
        if "translation" in n:
            t = n["translation"]
            T = np.eye(4)
            T[:3, 3] = t
            M = T @ M
        return M

    all_verts, all_tris, all_tri_cols = [], [], []
    v_off = 0

    def walk(ni, parent_M):
        nonlocal v_off
        n = nodes[ni]
        M = parent_M @ node_matrix(n)
        if "mesh" in n and n["mesh"] is not None:
            m = meshes[n["mesh"]]
            for pr in m.get("primitives", []):
                pos = read_accessor(gltf, bin_data, pr["attributes"]["POSITION"]).astype(np.float64)
                hom = np.column_stack([pos, np.ones(len(pos))])
                wpts = (M @ hom.T).T[:, :3]
                enu = np.column_stack([wpts[:, 0], -wpts[:, 2], wpts[:, 1]])
                if "indices" in pr:
                    idx = read_accessor(gltf, bin_data, pr["indices"]).astype(np.int64).ravel()
                else:
                    idx = np.arange(len(pos), dtype=np.int64)
                tris = idx.reshape(-1, 3) + v_off

                col = [224, 230, 238, 255]
                if "material" in pr and pr["material"] is not None:
                    mat = mats[pr["material"]]
                    bcf = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor")
                    if bcf:
                        col = [int(round(c * 255)) for c in bcf]
                all_verts.append(enu)
                all_tris.append(tris)
                all_tri_cols.append(np.tile(np.array(col, dtype=np.uint8), (len(tris), 1)))
                v_off += len(enu)
        for ch in n.get("children", []):
            walk(ch, M)

    for root in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))

    return np.vstack(all_verts), np.vstack(all_tris), np.vstack(all_tri_cols)


def extract_dae_in_utm_local(dae_path: Path):
    """Extract all geometry from a SketchUp COLLADA (.dae) as (verts_ENU, tris, rgba_per_tri) in local meters."""
    tree = ET.parse(dae_path)
    root = tree.getroot()
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    unit = root.find(".//unit")
    scale = float(unit.attrib.get("meter", "1.0")) if unit is not None else 1.0

    effects = {}
    for ef in root.findall(".//effect"):
        eid = ef.attrib.get("id")
        col_el = ef.find(".//diffuse/color")
        if eid and col_el is not None and col_el.text:
            vals = [float(x) for x in col_el.text.split()]
            effects[eid] = [int(round(c * 255)) for c in vals[:4]]
    mat_colors = {}
    for mat in root.findall(".//material"):
        mid = mat.attrib.get("id")
        ie = mat.find("instance_effect")
        if mid and ie is not None:
            eid = ie.attrib["url"].lstrip("#")
            if eid in effects:
                mat_colors[mid] = effects[eid]

    geom_map = {}
    for g in root.findall(".//geometry"):
        gid = g.attrib["id"]
        mesh = g.find("mesh")
        if mesh is None:
            continue
        sources = {}
        for src in mesh.findall("source"):
            fa = src.find("float_array")
            if fa is not None and fa.text:
                sources[src.attrib["id"]] = np.fromstring(fa.text, sep=" ").reshape(-1, 3) * scale
        verts_el = mesh.find("vertices")
        pos_src = None
        for inp in verts_el.findall("input"):
            if inp.attrib.get("semantic") == "POSITION":
                pos_src = inp.attrib["source"].lstrip("#")
        if pos_src not in sources:
            continue
        pts = sources[pos_src]

        prim_list = []
        for tr_el in mesh.findall("triangles"):
            mat_sym = tr_el.attrib.get("material", "")
            inps = tr_el.findall("input")
            stride = max([int(i.attrib.get("offset", 0)) for i in inps] + [0]) + 1
            v_off_inp = 0
            for i in inps:
                if i.attrib.get("semantic") == "VERTEX":
                    v_off_inp = int(i.attrib.get("offset", 0))
            p_el = tr_el.find("p")
            if p_el is not None and p_el.text:
                raw_idx = np.fromstring(p_el.text, sep=" ", dtype=np.int64)
                v_idx = raw_idx[v_off_inp::stride].reshape(-1, 3)
                prim_list.append((v_idx, mat_sym))
        if prim_list:
            geom_map[gid] = (pts, prim_list)

    lib_nodes = {}
    ln_el = root.find(".//library_nodes")
    if ln_el is not None:
        for n in ln_el.findall("node"):
            if "id" in n.attrib:
                lib_nodes[n.attrib["id"]] = n

    all_verts, all_tris, all_tri_cols = [], [], []
    v_off = 0

    def walk_node(node, parent_M):
        nonlocal v_off
        M = parent_M.copy()
        for child in node:
            if child.tag == "matrix":
                mat = np.fromstring(child.text, sep=" ").reshape(4, 4)
                mat_m = mat.copy()
                mat_m[:3, 3] *= scale
                M = M @ mat_m
            elif child.tag == "translate":
                t = np.fromstring(child.text, sep=" ")
                T = np.eye(4)
                T[:3, 3] = t * scale
                M = M @ T
            elif child.tag == "instance_geometry":
                gid = child.attrib["url"].lstrip("#")
                sym_map = {}
                for im in child.findall(".//instance_material"):
                    sym_map[im.attrib["symbol"]] = im.attrib["target"].lstrip("#")
                if gid in geom_map:
                    pts, prim_list = geom_map[gid]
                    hom = np.column_stack([pts, np.ones(len(pts))])
                    wpts = (M @ hom.T).T[:, :3]
                    for v_idx, mat_sym in prim_list:
                        mid = sym_map.get(mat_sym, mat_sym)
                        col = mat_colors.get(mid, [224, 230, 238, 255])
                        all_verts.append(wpts)
                        all_tris.append(v_idx + v_off)
                        all_tri_cols.append(np.tile(np.array(col, dtype=np.uint8), (len(v_idx), 1)))
                    v_off += len(wpts)
            elif child.tag == "instance_node":
                nid = child.attrib["url"].lstrip("#")
                if nid in lib_nodes:
                    walk_node(lib_nodes[nid], M)
            elif child.tag == "node":
                walk_node(child, M)

    vs = root.find(".//visual_scene")
    for n in vs.findall("node"):
        walk_node(n, np.eye(4))

    return np.vstack(all_verts), np.vstack(all_tris), np.vstack(all_tri_cols)


def split_connected_components(verts: np.ndarray, tris: np.ndarray):
    rounded = np.round(verts, 2)
    _, inv = np.unique(rounded, axis=0, return_inverse=True)
    n_u = int(inv.max()) + 1
    parent = list(range(n_u))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris:
        ra, rb, rc = find(int(inv[a])), find(int(inv[b])), find(int(inv[c]))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra

    tri_roots = np.array([find(int(inv[t[0]])) for t in tris])
    comps = []
    for r in np.unique(tri_roots):
        mask = tri_roots == r
        sub_t = tris[mask]
        uv = np.unique(sub_t)
        p = verts[uv]
        if (p[:, 0].max() - p[:, 0].min()) < 1.0 and (p[:, 1].max() - p[:, 1].min()) < 1.0:
            continue
        comps.append((mask, float(p[:, 0].mean()), float(p[:, 1].mean())))
    return comps


def _orient_and_dedup_triangles(gltf_pos: np.ndarray):
    """Deduplicate coplanar two-sided triangles and orient both winding and normals outward."""
    tris_pos = gltf_pos.reshape(-1, 3, 3)

    # 1. Drop degenerate triangles and deduplicate coplanar identical faces (SketchUp two-sided export)
    p0, p1, p2 = tris_pos[:, 0], tris_pos[:, 1], tris_pos[:, 2]
    fn_raw = np.cross(p1 - p0, p2 - p0)
    areas = np.linalg.norm(fn_raw, axis=1)
    valid_mask = areas > 1e-6
    tris_pos = tris_pos[valid_mask]

    rounded = np.round(tris_pos, 2)
    seen = set()
    keep_idx = []
    for i in range(len(rounded)):
        pts = sorted((float(rounded[i, k, 0]), float(rounded[i, k, 1]), float(rounded[i, k, 2])) for k in range(3))
        key = (pts[0], pts[1], pts[2])
        if key not in seen:
            seen.add(key)
            keep_idx.append(i)
    tris_pos = tris_pos[keep_idx].copy()

    # 2. Vectorized ray-triangle parity test (+fn vs -fn) to detect inward faces on concave/non-convex buildings
    p0, p1, p2 = tris_pos[:, 0], tris_pos[:, 1], tris_pos[:, 2]
    fn = np.cross(p1 - p0, p2 - p0)
    fn = (fn / np.linalg.norm(fn, axis=1, keepdims=True)).astype(np.float32)
    centers = (p0 + p1 + p2) / 3.0

    # Tangent basis per triangle for 5-ray cone sampling (avoids edge/seam leaks)
    ref = np.where(np.abs(fn[:, 1:2]) < 0.9, np.array([0.0, 1.0, 0.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    t1 = np.cross(fn, ref)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-8)
    t2 = np.cross(fn, t1)

    v0 = tris_pos[:, 0, :][None, :, :]
    e1 = (tris_pos[:, 1, :] - tris_pos[:, 0, :])[None, :, :]
    e2 = (tris_pos[:, 2, :] - tris_pos[:, 0, :])[None, :, :]
    o = centers[:, None, :]
    s = o - v0
    q = np.cross(s, e1)
    t_num = np.sum(e2 * q, axis=2)

    def cast_hits(dirs: np.ndarray) -> np.ndarray:
        d = dirs[:, None, :]
        h = np.cross(d, e2)
        a = np.sum(e1 * h, axis=2)
        valid = np.abs(a) > 1e-7
        f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        u = f * np.sum(s * h, axis=2)
        v = f * np.sum(d * q, axis=2)
        t = f * t_num
        hit = valid & (u >= -1e-4) & (u <= 1.0001) & (v >= -1e-4) & (u + v <= 1.0001) & (t > 1e-2)
        return hit.sum(axis=1)

    offsets = [(0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.12), (0.0, -0.12)]
    outward_votes = np.zeros(len(tris_pos), dtype=np.int32)
    inward_votes = np.zeros(len(tris_pos), dtype=np.int32)
    for ox, oy in offsets:
        d_pos = fn + ox * t1 + oy * t2
        d_pos /= np.linalg.norm(d_pos, axis=1, keepdims=True)
        hp = cast_hits(d_pos)
        hn = cast_hits(-d_pos)
        outward_votes += ((hp % 2 == 0) & (hn % 2 == 1)).astype(np.int32)
        inward_votes += ((hp % 2 == 1) & (hn % 2 == 0)).astype(np.int32)

    # Fallback for open-bottom meshes where ray parity is tied
    y_max = float(tris_pos[:, :, 1].max())
    y_min = float(tris_pos[:, :, 1].min())
    bldg_center = np.array([
        (tris_pos[:, :, 0].min() + tris_pos[:, :, 0].max()) * 0.5,
        y_max * 0.35,
        (tris_pos[:, :, 2].min() + tris_pos[:, :, 2].max()) * 0.5,
    ], dtype=np.float32)

    flip = inward_votes > outward_votes
    tied = inward_votes == outward_votes
    center_inward = np.sum(fn * (centers - bldg_center), axis=1) < 0
    flip = flip | (tied & center_inward)

    # Enforce horizontal top roof (+Y) and ground base (-Y)
    roof_horiz = (np.abs(fn[:, 1]) > 0.7) & (centers[:, 1] > y_max - max(0.5, 0.15 * (y_max - y_min)))
    base_horiz = (np.abs(fn[:, 1]) > 0.7) & (centers[:, 1] < y_min + 0.3)
    flip = np.where(roof_horiz, fn[:, 1] < 0, flip)
    flip = np.where(base_horiz, fn[:, 1] > 0, flip)

    # Swap p1 <-> p2 on flipped triangles so vertex winding matches outward normal (required by WebGL doubleSided/culling)
    if np.any(flip):
        tmp = tris_pos[flip, 1, :].copy()
        tris_pos[flip, 1, :] = tris_pos[flip, 2, :]
        tris_pos[flip, 2, :] = tmp

    out_pos = tris_pos.reshape(-1, 3).astype(np.float32)
    p0, p1, p2 = tris_pos[:, 0], tris_pos[:, 1], tris_pos[:, 2]
    out_fn = np.cross(p1 - p0, p2 - p0)
    out_fn = (out_fn / np.maximum(np.linalg.norm(out_fn, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    out_nrm = np.repeat(out_fn, 3, axis=0)
    return out_pos, out_nrm


def build_colored_glb(verts_enu: np.ndarray, tris: np.ndarray, tri_cols: np.ndarray, out_path: Path, name: str):
    """Build lightweight glTF 2.0 binary (.glb) with deduplicated outward faces and uniform white material."""
    flat_v_enu = verts_enu[tris.ravel()]
    # ENU (East, North, Up) -> glTF Y-up (East, Up, -North)
    raw_pos = np.column_stack([flat_v_enu[:, 0], flat_v_enu[:, 2], -flat_v_enu[:, 1]]).astype(np.float32)
    gltf_pos, gltf_nrm = _orient_and_dedup_triangles(raw_pos)

    indices = np.arange(len(gltf_pos), dtype=np.uint32)

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_bytes = pad4(gltf_pos.tobytes())
    nrm_bytes = pad4(gltf_nrm.tobytes())
    idx_bytes = pad4(indices.tobytes())

    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_idx = off_nrm + len(nrm_bytes)
    bin_blob = pos_bytes + nrm_bytes + idx_bytes

    p_min = gltf_pos.min(axis=0).tolist()
    p_max = gltf_pos.max(axis=0).tolist()
    v_count = int(len(gltf_pos))

    gltf = {
        "asset": {"version": "2.0", "generator": "KIPP_IKN_Team_LOD2_Merger"},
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
                "baseColorFactor": [0.97, 0.98, 0.99, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85,
            },
            "emissiveFactor": [0.22, 0.23, 0.25],
            "doubleSided": True,
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": v_count, "type": "VEC3", "min": p_min, "max": p_max},
            {"bufferView": 1, "componentType": 5126, "count": v_count, "type": "VEC3"},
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
    dtm_tif = base / "data_processed" / "raster" / "DTM_05m_filled.tif"
    web_data = base / "web" / "data"
    web_lod2 = web_data / "models_lod2"
    if web_lod2.exists():
        shutil.rmtree(web_lod2)
    web_lod2.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("Faris", "glb", Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\modelFARIS.shp"), Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\dae_sketchup\model_faris_lod2.glb")),
        ("Ara", "dae", Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\ara\ara\modelARAfix.shp"), Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\ara\ara\BEGITULAH KAMIS SIANG.dae")),
        ("Khanza", "glb", Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\khanza\khanza\modelKANJA.shp"), Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\khanza\khanza\modelLOD2KhanzaGLB.glb")),
        ("Angger", "glb", Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\LOD 2 (Angger)\modelANGGER.shp"), Path(r"D:\Documents\Sem 5\Digital Twin\Shapefile_Model\LOD 2 (Angger)\LOD 2 (Angger).glb")),
    ]

    with rasterio.open(dtm_tif) as sd:
        dtm = sd.read(1).astype("float32")
        tf = sd.transform

    transformer = pyproj.Transformer.from_crs("EPSG:32750", "EPSG:4326", always_xy=True)

    manifest = []
    lod1_records = []
    global_idx = 0

    for owner, kind, shp_path, mod_path in datasets:
        gdf = gpd.read_file(shp_path)
        verts, tris, tri_cols = (
            extract_dae_in_utm_local(mod_path) if kind == "dae" else extract_glb_in_utm_local(mod_path)
        )
        comps = split_connected_components(verts, tris)

        sb = gdf.total_bounds
        dx = (sb[0] + sb[2]) / 2.0 - (verts[:, 0].min() + verts[:, 0].max()) / 2.0
        dy = (sb[1] + sb[3]) / 2.0 - (verts[:, 1].min() + verts[:, 1].max()) / 2.0

        # Group 3D components by matching shapefile polygon
        poly_tri_masks = {i: [] for i in range(len(gdf))}
        geoms = [g.buffer(0) for g in gdf.geometry]

        for mask, cx, cy in comps:
            pt = Point(cx + dx, cy + dy)
            # Prefer polygon containing component centroid; fallback to closest polygon boundary/centroid
            containing = [i for i, g in enumerate(geoms) if g.contains(pt)]
            if containing:
                best_i = containing[0]
            else:
                best_i = min(range(len(geoms)), key=lambda i: geoms[i].distance(pt))
            poly_tri_masks[best_i].append(mask)

        matched_count = sum(1 for v_list in poly_tri_masks.values() if v_list)
        print(f"[{owner}] polygons={len(gdf)} | 3D_comps={len(comps)} | matched_buildings={matched_count}", flush=True)

        h_col = "tinggi_m2" if "tinggi_m2" in gdf.columns else "tinggi_m"
        a_col = "luas_m2" if "luas_m2" in gdf.columns else "area_m2"

        for i, row in gdf.iterrows():
            global_idx += 1
            bldg_id = f"B_{global_idx:03d}"
            geom = geoms[i]
            cx, cy = geom.centroid.x, geom.centroid.y
            lon, lat = transformer.transform(cx, cy)

            # Base elevation from DTM (10th percentile inside footprint)
            rmask = features.rasterize([(geom, 1)], out_shape=dtm.shape, transform=tf, fill=0, dtype="uint8").astype(bool)
            z_g = dtm[rmask]
            z_g = z_g[z_g != -9999.0]
            base_elev = round(float(np.percentile(z_g, 10)) if len(z_g) > 0 else 25.0, 2)

            nama = str(row["nama_objek"]).strip()
            jenis = str(row["jenis_obj"]).strip()
            if jenis.lower() == "rumah sakit":
                jenis = "Rumah Sakit"
            tinggi_m = round(float(row[h_col]), 2)
            area_m2 = round(float(row[a_col]), 2)

            # Merge all 3D triangles matched to this polygon
            masks = poly_tri_masks[i]
            combined_mask = np.logical_or.reduce(masks)
            sub_tris = tris[combined_mask]
            sub_cols = tri_cols[combined_mask]

            used_v, remapped = np.unique(sub_tris, return_inverse=True)
            sub_v = verts[used_v].copy()
            # Translate from model-local to UTM, then re-center around building's shapefile centroid
            sub_v[:, 0] = sub_v[:, 0] + dx - cx
            sub_v[:, 1] = sub_v[:, 1] + dy - cy
            # Ensure ground base sits at >= -0.5m relative to base_elev
            z_min = float(sub_v[:, 2].min())
            if abs(z_min) > 0.5:
                sub_v[:, 2] -= z_min
            sub_tris_local = remapped.reshape(-1, 3)

            glb_name = f"{bldg_id}.glb"
            build_colored_glb(sub_v, sub_tris_local, sub_cols, web_lod2 / glb_name, bldg_id)

            max_h_glb = round(float(sub_v[:, 2].max()), 2)
            manifest.append({
                "bldg_id": bldg_id,
                "nama_objek": nama,
                "jenis_objek": jenis,
                "klaster": owner,
                "lon": round(lon, 7),
                "lat": round(lat, 7),
                "base_elev_m": base_elev,
                "tinggi_m": tinggi_m,
                "tinggi_max_m": max_h_glb,
                "area_m2": area_m2,
                "lod": "LOD2",
                "glb_file": glb_name,
            })
            lod1_records.append({
                "bldg_id": bldg_id,
                "nama_objek": nama,
                "jenis_objek": jenis,
                "tinggi_m": tinggi_m,
                "base_elev_m": base_elev,
                "area_m2": area_m2,
                "lod": "LOD1",
                "geometry": geom,
            })

    (web_lod2 / "lod2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    gpd.GeoDataFrame(lod1_records, crs="EPSG:32750").to_crs("EPSG:4326").to_file(
        web_data / "buildings_lod1.geojson", driver="GeoJSON"
    )
    print(f"\nSukses! Total {len(manifest)} bangunan LOD2 dari 4 anggota terpasang ke WebGIS.")


if __name__ == "__main__":
    main()
