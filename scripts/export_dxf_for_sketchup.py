from pathlib import Path
import geopandas as gpd
from shapely.affinity import translate


def write_r12_polyline_dxf(geoms, out_dxf: Path):
    """Write clean AutoCAD R12 ASCII DXF using standard POLYLINE/VERTEX entities (100% compatible with SketchUp)."""
    lines = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "9", "$INSUNITS", "70", "6",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "TABLES",
        "0", "TABLE",
        "2", "LAYER",
        "70", "1",
        "0", "LAYER",
        "2", "BUILDINGS",
        "70", "0",
        "62", "7",
        "6", "CONTINUOUS",
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ]

    for geom in geoms:
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for poly in polys:
            coords = list(poly.exterior.coords)
            if len(coords) < 3:
                continue
            lines.extend([
                "0", "POLYLINE",
                "8", "BUILDINGS",
                "66", "1",
                "70", "1",  # 1 = closed polyline
            ])
            for pt in coords[:-1]:
                lines.extend([
                    "0", "VERTEX",
                    "8", "BUILDINGS",
                    "10", f"{pt[0]:.4f}",
                    "20", f"{pt[1]:.4f}",
                    "30", "0.0",
                ])
            lines.extend(["0", "SEQEND", "8", "BUILDINGS"])

    lines.extend(["0", "ENDSEC", "0", "EOF", ""])
    out_dxf.write_text("\n".join(lines), encoding="ascii")


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    in_gpkg = base / "data_processed" / "vector" / "buildings_final.gpkg"
    dxf_dir = base / "data_processed" / "dxf_sketchup"
    per_dir = dxf_dir / "per_gedung"
    per_dir.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(in_gpkg)

    # 1. Combined DXF centered at overall centroid
    bounds = gdf.total_bounds
    ox = (bounds[0] + bounds[2]) / 2.0
    oy = (bounds[1] + bounds[3]) / 2.0
    geoms_all = [translate(g, xoff=-ox, yoff=-oy) for g in gdf.geometry]
    write_r12_polyline_dxf(geoms_all, dxf_dir / "buildings_all_local.dxf")

    # 2. Per-building DXF centered at each building's own centroid (0, 0)
    for _, row in gdf.iterrows():
        cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
        g_local = translate(row.geometry, xoff=-cx, yoff=-cy)
        write_r12_polyline_dxf([g_local], per_dir / f"{row.bldg_id}.dxf")

    print(f"Done! Rebuilt SketchUp-native R12 POLYLINE DXFs -> {dxf_dir}")


if __name__ == "__main__":
    main()
