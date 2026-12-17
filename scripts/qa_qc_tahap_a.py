import concurrent.futures
import json
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import rasterio

QGIS_BIN = r"C:\Program Files\QGIS 3.44.3\bin"
PDAL_EXE = os.path.join(QGIS_BIN, "pdal.exe")


def get_env():
    env = os.environ.copy()
    env["PATH"] = f"{QGIS_BIN};C:\\Program Files\\QGIS 3.44.3\\apps\\gdal\\bin;" + env.get("PATH", "")
    env["PROJ_LIB"] = r"C:\Program Files\QGIS 3.44.3\share\proj"
    env["PROJ_DATA"] = r"C:\Program Files\QGIS 3.44.3\share\proj"
    env["GDAL_DATA"] = r"C:\Program Files\QGIS 3.44.3\apps\gdal\share\gdal"
    return env


def sample_ground_from_tile(tile_path: Path, tmp_dir: Path, env: dict, step: int = 100):
    csv_out = tmp_dir / f"{tile_path.stem}_gnd.csv"
    pipeline = {
        "pipeline": [
            {"type": "readers.las", "filename": str(tile_path)},
            {"type": "filters.range", "limits": "Classification[2:2]"},
            {"type": "filters.decimation", "step": step},
            {
                "type": "writers.text",
                "filename": str(csv_out),
                "format": "csv",
                "order": "X,Y,Z",
                "keep_unspecified": False,
                "write_header": False,
            },
        ]
    }
    proc = subprocess.run(
        [PDAL_EXE, "pipeline", "--stdin", "--stream"],
        input=json.dumps(pipeline),
        text=True,
        capture_output=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed on {tile_path.name}: {proc.stderr}")
    if csv_out.exists() and csv_out.stat().st_size > 0:
        arr = np.loadtxt(csv_out, delimiter=",", dtype="float64")
        if arr.ndim == 1 and arr.size == 3:
            arr = arr.reshape(1, 3)
        return arr
    return np.empty((0, 3), dtype="float64")


def main():
    base = Path(r"D:\Documents\Sem 5\Digital Twin\kipp_ikn_dt")
    cls_tiles = sorted((base / "data_processed" / "tiles_cls").glob("tile_*.laz"))
    dtm_path = base / "data_processed" / "raster" / "DTM_05m_filled.tif"
    report_txt = base / "data_processed" / "qa_qc_tahap_a_report.txt"
    env = get_env()

    print(f"Sampling ground points (step=100) from {len(cls_tiles)} classified tiles...", flush=True)
    arrays = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(sample_ground_from_tile, t, tmp_dir, env, 100) for t in cls_tiles]
            for fut in concurrent.futures.as_completed(futs):
                arr = fut.result()
                if len(arr) > 0:
                    arrays.append(arr)

    pts = np.vstack(arrays)
    print(f"Total ground check points sampled: {len(pts):,}", flush=True)

    with rasterio.open(dtm_path) as src:
        coords = list(zip(pts[:, 0], pts[:, 1]))
        dtm_z = np.array([v[0] for v in src.sample(coords)], dtype="float64")
        nd = src.nodata if src.nodata is not None else -9999.0

    valid = (dtm_z != nd) & np.isfinite(dtm_z)
    dz = dtm_z[valid] - pts[valid, 2]
    abs_dz = np.abs(dz)

    n = len(dz)
    bias = float(np.mean(dz))
    std_e = float(np.std(dz))
    mae = float(np.mean(abs_dz))
    rmse_z = float(np.sqrt(np.mean(dz ** 2)))
    le90_norm = 1.6449 * rmse_z
    le90_emp = float(np.percentile(abs_dz, 90))
    le95_emp = float(np.percentile(abs_dz, 95))

    p_15 = float((abs_dz <= 0.15).mean() * 100)
    p_30 = float((abs_dz <= 0.30).mean() * 100)
    p_50 = float((abs_dz <= 0.50).mean() * 100)
    p_100 = float((abs_dz <= 1.00).mean() * 100)

    lines = [
        "=== HASIL UJI KUALITAS VERTIKAL RELATIF DTM (TAHAP A) ===",
        f"Raster Diuji         : {dtm_path.name} (0.5 m, EPSG:32750)",
        f"Sampel Titik Ground  : {n:,} titik (Class 2, decimation step=100 dari {len(cls_tiles)} tile)",
        f"Mean Error (Bias)    : {bias:+.4f} m",
        f"Std. Deviasi Error   : {std_e:.4f} m",
        f"MAE (Mean Abs Error) : {mae:.4f} m",
        f"RMSEz                : {rmse_z:.4f} m",
        f"LE90 (1.6449*RMSEz)  : {le90_norm:.4f} m",
        f"LE90 Empiris (P90)   : {le90_emp:.4f} m",
        f"LE95 Empiris (P95)   : {le95_emp:.4f} m",
        "",
        "=== DISTRIBUSI ERROR |Z_DTM - Z_ground| ===",
        f"<= 0.15 m : {p_15:.2f}%",
        f"<= 0.30 m : {p_30:.2f}%",
        f"<= 0.50 m : {p_50:.2f}%",
        f"<= 1.00 m : {p_100:.2f}%",
    ]
    out_str = "\n".join(lines)
    report_txt.write_text(out_str, encoding="utf-8")
    print("\n" + out_str, flush=True)


if __name__ == "__main__":
    main()
