# 3D Digital Twin KIPP Ibu Kota Nusantara (IKN)

Prototipe WebGIS 3D Digital Twin kawasan KIPP IKN berbasis data point cloud LiDAR, orthophoto, model bangunan 3D LOD2, serta integrasi data lingkungan *real-time* dan analisis spasial.

> **Mata Kuliah:** Kembaran Digital (Digital Twin) — Departemen Teknik Geodesi, Universitas Gadjah Mada

## Fitur Utama
- **Visualisasi 3D Interaktif (CesiumJS):** Terrain 3D dari DTM resolusi `0,5 m`, Orthophoto resolusi tinggi, Hillshade, dan Basemap OpenStreetMap.
- **Model Bangunan 3D LOD2:** 23 bangunan utama (Kompleks Gedung Kemenko 1–4 & Gedung PUPR 1–7) dengan atribut lengkap dan *Attribute Inspector*.
- **Navigasi Kamera Bebas:** Orbit, pan, zoom, *double-click fly-to*, *Reset Camera*, dan kompas utara interaktif.
- **Integrasi REST API Lingkungan:** Open-Meteo Weather API & Air Quality API (*auto-refresh* setiap 300 detik) lengkap dengan **3D Sensor Beacon**.
- **Analisis Spasial:** Klasifikasi tutupan lahan 4 kelas (*Tubuh Air, Vegetasi, Lahan Terbangun, Lahan Terbuka*) dan simulasi ilustratif potensi genangan hujan berbasis cekungan DTM & koefisien limpasan.

## Struktur Repositori
- `index.html`, `styles.css`, `app.js` — Aplikasi WebGIS Digital Twin (CesiumJS v1.123).
- `data/` — Aset web siap muat (`dtm_grid.bin`, `ortho_tiles/`, `hillshade_tiles/`, `lc_*_tiles/`, `flood_grid.bin`, `models_lod2/`).
- `scripts/` — Skrip reproduksi pengolahan data Tahap A–D (PDAL, GDAL, Python).
- `.nojekyll` — Konfigurasi GitHub Pages.

## Cara Menjalankan Lokal
```bash
python -m http.server 8080
```
Lalu buka `http://localhost:8080` di browser.

## Cara Mengaktifkan di GitHub Pages
1. Unggah seluruh isi folder ini ke repositori GitHub (`main` branch).
2. Buka **Settings → Pages → Build and deployment**.
3. Pilih **Deploy from a branch**, branch **`main`**, folder **`/ (root)`**, lalu **Save**.
