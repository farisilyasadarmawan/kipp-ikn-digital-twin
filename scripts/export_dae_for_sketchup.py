from pathlib import Path
from xml.sax.saxutils import escape
import geopandas as gpd
import numpy as np
from scipy.spatial import Delaunay
from shapely.affinity import translate
from shapely.geometry import Point


def polygon_to_lod1_mesh(poly, z_bot: float, z_top: float):
    """Return (vertices Nx3, triangles Mx3) for a closed LOD1 prism with solid top, bottom, and walls."""
    poly_s = poly.simplify(0.3, preserve_topology=True)
    if poly_s.geom_type == "MultiPolygon":
        poly_s = max(poly_s.geoms, key=lambda g: g.area)

    coords = np.array(poly_s.exterior.coords[:-1], dtype=np.float64)
    n = len(coords)
    if n < 3:
        return None

    tri = Delaunay(coords)
    top_tris = [
        [int(s[0]), int(s[1]), int(s[2])]
        for s in tri.simplices
        if poly_s.contains(Point(coords[s, 0].mean(), coords[s, 1].mean()))
    ]
    if not top_tris:
        return None

    # Bottom vertices (0..n-1) and top vertices (n..2n-1)
    bot_v = np.column_stack([coords[:, 0], coords[:, 1], np.full(n, z_bot)])
    top_v = np.column_stack([coords[:, 0], coords[:, 1], np.full(n, z_top)])
    verts = np.vstack([bot_v, top_v])

    tris = []
    # Top cap
    for a, b, c in top_tris:
        tris.append([a + n, b + n, c + n])
    # Bottom cap (reversed winding)
    for a, b, c in top_tris:
        tris.append([a, c, b])
    # Side walls
    for i in range(n):
        j = (i + 1) % n
        tris.append([i, j, j + n])
        tris.append([i, j + n, i + n])

    return verts, np.array(tris, dtype=int)


def write_dae(meshes: list[tuple[str, np.ndarray, np.ndarray]], out_dae: Path):
    """Write a clean COLLADA 1.4.1 (.dae) file with solid polygon surfaces for SketchUp."""
    geoms_xml = []
    nodes_xml = []

    for name, verts, tris in meshes:
        gid = escape(name)
        pos_str = " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in verts)
        idx_str = " ".join(f"{a} {b} {c}" for a, b, c in tris)
        geoms_xml.append(f"""    <geometry id="{gid}-mesh" name="{gid}">
      <mesh>
        <source id="{gid}-pos">
          <float_array id="{gid}-pos-arr" count="{len(verts) * 3}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{gid}-pos-arr" count="{len(verts)}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{gid}-verts">
          <input semantic="POSITION" source="#{gid}-pos"/>
        </vertices>
        <triangles count="{len(tris)}">
          <input semantic="VERTEX" source="#{gid}-verts" offset="0"/>
          <p>{idx_str}</p>
        </triangles>
      </mesh>
    </geometry>""")
        nodes_xml.append(f"""      <node id="{gid}" name="{gid}" type="NODE">
        <instance_geometry url="#{gid}-mesh"/>
      </node>""")

    dae = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/COLLADA/1.4.1" version="1.4.1">
  <asset>
    <unit name="meter" meter="1"/>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_geometries>
{chr(10).join(geoms_xml)}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
{chr(10).join(nodes_xml)}
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
"""
    out_dae.write_text(dae, encoding="utf-8")


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    in_gpkg = base / "data_processed" / "vector" / "buildings_final.gpkg"
    dae_dir = base / "data_processed" / "dae_sketchup"
    per_dir = dae_dir / "per_gedung"
    per_dir.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(in_gpkg)
    bounds = gdf.total_bounds
    ox = (bounds[0] + bounds[2]) / 2.0
    oy = (bounds[1] + bounds[3]) / 2.0

    all_meshes = []
    for _, row in gdf.iterrows():
        g_all = translate(row.geometry, xoff=-ox, yoff=-oy)
        res_all = polygon_to_lod1_mesh(g_all, z_bot=0.0, z_top=float(row.tinggi_m))
        if res_all is not None:
            all_meshes.append((row.bldg_id, res_all[0], res_all[1]))

        cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
        g_one = translate(row.geometry, xoff=-cx, yoff=-cy)
        res_one = polygon_to_lod1_mesh(g_one, z_bot=0.0, z_top=float(row.tinggi_m))
        if res_one is not None:
            write_dae([(row.bldg_id, res_one[0], res_one[1])], per_dir / f"{row.bldg_id}.dae")

    write_dae(all_meshes, dae_dir / "buildings_all_lod1.dae")
    print(f"Done! Exported buildings_all_lod1.dae + {len(all_meshes)} per-building .dae files -> {dae_dir}")


if __name__ == "__main__":
    main()
