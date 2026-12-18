// KIPP IKN 3D Digital Twin — CesiumJS WebGIS

let viewer;
let basemapLayer, orthoLayer, hillshadeLayer;
let lcLayers = {};
let floodLayer = null;
let floodRequestId = 0;
let dtmTerrainProvider, flatTerrainProvider;
let lod2Entities = [];
let envBeaconEntity = null;
let selectedEntity = null;
let selectedBldgId = null;
let dtmMeta = null;
let floodMeta = null;
let floodData = null; // [sink_depth, valley_index, runoff_c]
let manifestCache = [];

const REFRESH_INTERVAL_SEC = 300;
let countdown = REFRESH_INTERVAL_SEC;

async function init() {
  const statusEl = document.getElementById("statusText");

  const [metaRes, binRes] = await Promise.all([
    fetch("./data/dtm_meta.json"),
    fetch("./data/dtm_grid.bin"),
  ]);
  if (!metaRes.ok || !binRes.ok) throw new Error("Gagal memuat DTM heightgrid.");
  dtmMeta = await metaRes.json();
  const dtmData = new Float32Array(await binRes.arrayBuffer());

  // 1. Custom 3D Terrain Provider from DTM_05m_filled.tif
  const tilingScheme = new Cesium.GeographicTilingScheme();
  const tileW = 32, tileH = 32;
  dtmTerrainProvider = new Cesium.CustomHeightmapTerrainProvider({
    width: tileW,
    height: tileH,
    tilingScheme,
    callback: function (x, y, level) {
      const rect = tilingScheme.tileXYToRectangle(x, y, level);
      const west = Cesium.Math.toDegrees(rect.west);
      const south = Cesium.Math.toDegrees(rect.south);
      const east = Cesium.Math.toDegrees(rect.east);
      const north = Cesium.Math.toDegrees(rect.north);

      const heights = new Float32Array(tileW * tileH);
      const lonSpan = dtmMeta.east - dtmMeta.west;
      const latSpan = dtmMeta.north - dtmMeta.south;

      for (let r = 0; r < tileH; r++) {
        const lat = north - (r / (tileH - 1)) * (north - south);
        if (lat < dtmMeta.south || lat > dtmMeta.north) continue;
        const fy = ((dtmMeta.north - lat) / latSpan) * (dtmMeta.height - 1);
        const y0 = Math.min(Math.max(Math.floor(fy), 0), dtmMeta.height - 2);
        const dy = fy - y0;

        for (let c = 0; c < tileW; c++) {
          const lon = west + (c / (tileW - 1)) * (east - west);
          if (lon < dtmMeta.west || lon > dtmMeta.east) continue;
          const fx = ((lon - dtmMeta.west) / lonSpan) * (dtmMeta.width - 1);
          const x0 = Math.min(Math.max(Math.floor(fx), 0), dtmMeta.width - 2);
          const dx = fx - x0;

          const i00 = y0 * dtmMeta.width + x0;
          heights[r * tileW + c] =
            dtmData[i00] * (1 - dx) * (1 - dy) +
            dtmData[i00 + 1] * dx * (1 - dy) +
            dtmData[i00 + dtmMeta.width] * (1 - dx) * dy +
            dtmData[i00 + dtmMeta.width + 1] * dx * dy;
        }
      }
      return heights;
    },
  });
  flatTerrainProvider = new Cesium.EllipsoidTerrainProvider();

  // 2. Initialize Cesium Viewer with OpenStreetMap Basemap at bottom
  viewer = new Cesium.Viewer("cesiumContainer", {
    terrainProvider: dtmTerrainProvider,
    baseLayer: Cesium.ImageryLayer.fromProviderAsync(
      Promise.resolve(
        new Cesium.UrlTemplateImageryProvider({
          url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
          credit: "© OpenStreetMap contributors",
          maximumLevel: 19,
        })
      )
    ),
    baseLayerPicker: false,
    geocoder: false,
    homeButton: false,
    sceneModePicker: false,
    navigationHelpButton: false,
    timeline: false,
    animation: false,
    infoBox: false,
    selectionIndicator: true,
    shadows: true,
    terrainShadows: Cesium.ShadowMode.RECEIVE_ONLY,
  });

  // Soft muted styling on OSM basemap so 3D orthophoto & buildings stand out
  basemapLayer = viewer.imageryLayers.get(0);
  basemapLayer.saturation = 0.45;
  basemapLayer.brightness = 0.80;

  viewer.scene.globe.baseColor = Cesium.Color.fromCssColorString("#1e293b");
  viewer.scene.globe.depthTestAgainstTerrain = true;
  viewer.scene.globe.enableLighting = true;
  viewer.scene.globe.maximumScreenSpaceError = 3;
  viewer.shadowMap.softShadows = false;
  viewer.shadowMap.size = 1024;

  // 3. Configure Smooth Free 3D Camera Navigation
  // Left-drag = Orbit/Tilt, Right-drag = Pan, Wheel = Zoom
  const ctrl = viewer.scene.screenSpaceCameraController;
  ctrl.tiltEventTypes = [Cesium.CameraEventType.LEFT_DRAG, Cesium.CameraEventType.MIDDLE_DRAG];
  ctrl.rotateEventTypes = [Cesium.CameraEventType.RIGHT_DRAG];
  ctrl.zoomEventTypes = [Cesium.CameraEventType.WHEEL, Cesium.CameraEventType.PINCH];
  ctrl.enableCollisionDetection = true;
  ctrl.minimumZoomDistance = 25;
  ctrl.maximumZoomDistance = 25000;
  ctrl.inertiaSpin = 0.7;
  ctrl.inertiaTranslate = 0.7;
  ctrl.inertiaZoom = 0.6;

  // Disable default Cesium double-click tracking so our custom double-click fly works cleanly
  viewer.cesiumWidget.screenSpaceEventHandler.removeInputAction(Cesium.ScreenSpaceEventType.LEFT_DOUBLE_CLICK);

  setSunHour(9.5);

  const aoiRect = Cesium.Rectangle.fromDegrees(dtmMeta.west, dtmMeta.south, dtmMeta.east, dtmMeta.north);

  // 4. Add Orthophoto & Hillshade XYZ Layers
  hillshadeLayer = viewer.imageryLayers.addImageryProvider(
    new Cesium.UrlTemplateImageryProvider({
      url: "./data/hillshade_tiles/{z}/{x}/{y}.png",
      minimumLevel: 13,
      maximumLevel: 16,
      rectangle: aoiRect,
    })
  );
  hillshadeLayer.show = false;
  hillshadeLayer.alpha = 0.65;

  orthoLayer = viewer.imageryLayers.addImageryProvider(
    new Cesium.UrlTemplateImageryProvider({
      url: "./data/ortho_tiles/{z}/{x}/{y}.png?v=4",
      minimumLevel: 13,
      maximumLevel: 17,
      rectangle: aoiRect,
    })
  );
  orthoLayer.show = true;

  // 5. Add 4 Independent Land Cover Layers
  const lcDefs = [
    ["water", "./data/lc_water_tiles/{z}/{x}/{y}.png"],
    ["veg", "./data/lc_veg_tiles/{z}/{x}/{y}.png"],
    ["built", "./data/lc_built_tiles/{z}/{x}/{y}.png"],
    ["open", "./data/lc_open_tiles/{z}/{x}/{y}.png"],
  ];
  lcDefs.forEach(([key, url]) => {
    const lyr = viewer.imageryLayers.addImageryProvider(
      new Cesium.UrlTemplateImageryProvider({
        url,
        minimumLevel: 13,
        maximumLevel: 16,
        rectangle: aoiRect,
      })
    );
    lyr.show = false;
    lyr.alpha = 0.75;
    lcLayers[key] = lyr;
  });

  // 6. Load Land Cover Stats & Buildings (lazy-load flood_grid.bin only when Flood Sim is toggled)
  await Promise.all([
    loadLandCoverStats(),
    loadLOD2Buildings(),
  ]);
  createEnvBeacon();
  setupControls();
  setupInteractions();
  flyOverview();

  await fetchEnvironmentData();
  setInterval(() => {
    countdown -= 1;
    if (countdown <= 0) fetchEnvironmentData();
    else document.getElementById("envTimer").textContent = `Auto-refresh: ${countdown}s`;
  }, 1000);

  statusEl.textContent = `Siap · ${lod2Entities.length} gedung LOD2 + Terrain DTM + Basemap + Analisis Spasial`;
}

async function loadLandCoverStats() {
  try {
    const res = await fetch("./data/landcover_stats.json");
    if (!res.ok) return;
    const stats = await res.json();
    document.getElementById("lcTotalHa").textContent = stats.total_ha;
    const mapId = { water: "pctWater", veg: "pctVeg", built: "pctBuilt", open: "pctOpen" };
    stats.classes.forEach((c) => {
      const el = document.getElementById(mapId[c.key]);
      if (el) el.textContent = `(${c.ha} ha · ${c.pct}%)`;
    });
  } catch (e) {
    console.warn("Land cover stats unavailable:", e);
  }
}

async function loadFloodGrid() {
  try {
    const [mRes, bRes] = await Promise.all([fetch("./data/flood_meta.json"), fetch("./data/flood_grid.bin")]);
    if (!mRes.ok || !bRes.ok) return;
    floodMeta = await mRes.json();
    floodData = new Float32Array(await bRes.arrayBuffer());
  } catch (e) {
    console.warn("Flood grid unavailable:", e);
  }
}

async function updateFloodOverlay() {
  const reqId = ++floodRequestId;
  const active = document.getElementById("chkFlood").checked;
  if (floodLayer) {
    viewer.imageryLayers.remove(floodLayer, true);
    floodLayer = null;
  }
  if (!active) {
    document.getElementById("floodAreaVal").textContent = "-";
    document.getElementById("floodDepthVal").textContent = "-";
    return;
  }
  if (!floodData || !floodMeta) {
    document.getElementById("floodAreaVal").textContent = "Memuat grid...";
    await loadFloodGrid();
    if (reqId !== floodRequestId || !document.getElementById("chkFlood").checked || !floodData || !floodMeta) return;
  }

  const intensity = parseFloat(document.getElementById("rngRainInt").value); // mm/hr
  const duration = parseFloat(document.getElementById("rngRainDur").value);  // hr
  const rainM = (intensity * duration) / 1000.0; // total rainfall in meters

  const w = floodMeta.width;
  const h = floodMeta.height;
  const n = w * h;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(w, h);
  const px = img.data;

  let floodedCells = 0;
  let sumDepth = 0;
  let maxDepth = 0;

  for (let i = 0; i < n; i++) {
    const sink = floodData[i];
    const valley = floodData[n + i];
    const runoff = floodData[2 * n + i];
    if (runoff <= 0) continue;

    // Effective ponding depth (m): topographic depressions + low-slope valley accumulation weighted by runoff
    const effRain = rainM * runoff;
    const rawDepth = Math.min(sink, effRain * 4.5) + valley * Math.max(effRain - 0.03, 0) * 1.8;
    if (rawDepth < 0.05) continue;

    floodedCells++;
    sumDepth += rawDepth;
    if (rawDepth > maxDepth) maxDepth = rawDepth;

    const p = i * 4;
    if (rawDepth < 0.25) {
      px[p] = 125; px[p + 1] = 211; px[p + 2] = 252; px[p + 3] = 155;
    } else if (rawDepth < 0.5) {
      px[p] = 56; px[p + 1] = 189; px[p + 2] = 248; px[p + 3] = 185;
    } else if (rawDepth < 1.0) {
      px[p] = 2; px[p + 1] = 132; px[p + 2] = 199; px[p + 3] = 210;
    } else {
      px[p] = 30; px[p + 1] = 58; px[p + 2] = 138; px[p + 3] = 230;
    }
  }
  ctx.putImageData(img, 0, 0);

  const floodedHa = floodedCells * floodMeta.cell_ha;
  const pctArea = (floodedHa / floodMeta.total_ha) * 100;
  const meanDepth = floodedCells > 0 ? sumDepth / floodedCells : 0;

  document.getElementById("floodAreaVal").textContent = `${floodedHa.toFixed(2)} ha (${pctArea.toFixed(1)}%)`;
  document.getElementById("floodDepthVal").textContent = `${maxDepth.toFixed(2)} m / ${meanDepth.toFixed(2)} m`;

  const rect = Cesium.Rectangle.fromDegrees(floodMeta.west, floodMeta.south, floodMeta.east, floodMeta.north);
  const prov = await Cesium.SingleTileImageryProvider.fromUrl(canvas.toDataURL(), { rectangle: rect });
  if (reqId !== floodRequestId || !document.getElementById("chkFlood").checked) {
    return;
  }
  if (floodLayer) {
    viewer.imageryLayers.remove(floodLayer, true);
  }
  floodLayer = viewer.imageryLayers.addImageryProvider(prov);
}

function setSunHour(hourWita) {
  const hh = Math.floor(hourWita);
  const mm = Math.round((hourWita - hh) * 60);
  document.getElementById("sunTimeLbl").textContent = `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
  const utcHour = hourWita - 8;
  const dt = new Date(Date.UTC(2026, 11, 3, Math.floor(utcHour), mm, 0));
  if (utcHour < 0) dt.setUTCDate(dt.getUTCDate() - 1);
  viewer.clock.currentTime = Cesium.JulianDate.fromDate(dt);
  viewer.clock.shouldAnimate = false;
}

async function loadLOD2Buildings() {
  const cb = Date.now();
  const res = await fetch(`./data/models_lod2/lod2_manifest.json?v=${cb}`);
  if (!res.ok) throw new Error("Gagal memuat manifest gedung LOD2.");
  manifestCache = await res.json();

  manifestCache.forEach((b) => {
    const pos = Cesium.Cartesian3.fromDegrees(b.lon, b.lat, b.base_elev_m);
    const orientation = Cesium.Transforms.headingPitchRollQuaternion(
      pos,
      new Cesium.HeadingPitchRoll(Cesium.Math.toRadians(90), 0, 0)
    );
    const entity = viewer.entities.add({
      id: `lod2_${b.bldg_id}`,
      name: b.nama_objek,
      position: pos,
      orientation,
      model: {
        uri: `./data/models_lod2/${b.glb_file}?v=${cb}`,
        scale: 1.0,
        shadows: Cesium.ShadowMode.ENABLED,
        color: Cesium.Color.WHITE,
        colorBlendMode: Cesium.ColorBlendMode.MIX,
        colorBlendAmount: 0.0,
      },
      properties: b,
    });
    lod2Entities.push(entity);
  });

  renderBuildingList("");
}

function renderBuildingList(query) {
  const q = query.trim().toLowerCase();
  const filtered = manifestCache.filter(
    (b) => b.bldg_id.toLowerCase().includes(q) || b.nama_objek.toLowerCase().includes(q)
  );
  const listEl = document.getElementById("buildingList");
  listEl.innerHTML = "";
  document.getElementById("bldgCount").textContent = filtered.length;

  filtered.forEach((b) => {
    const item = document.createElement("div");
    item.className = "bldg-item" + (selectedBldgId === b.bldg_id ? " selected" : "");
    item.innerHTML = `<span>${b.bldg_id} · ${b.nama_objek}</span><span class="h-tag">${b.tinggi_m} m</span>`;
    item.onclick = () => {
      const ent = lod2Entities.find((e) => e.id === `lod2_${b.bldg_id}`);
      if (ent) {
        showInspector(b, ent);
        zoomToEntity(ent);
      }
    };
    listEl.appendChild(item);
  });
}

function createEnvBeacon() {
  const cLon = (dtmMeta.west + dtmMeta.east) / 2 - 0.0075;
  const cLat = (dtmMeta.south + dtmMeta.north) / 2 + 0.0025;
  envBeaconEntity = viewer.entities.add({
    id: "env_station_kipp",
    name: "Stasiun Lingkungan KIPP IKN",
    position: Cesium.Cartesian3.fromDegrees(cLon, cLat, 140),
    point: { pixelSize: 12, color: Cesium.Color.LIMEGREEN, outlineColor: Cesium.Color.WHITE, outlineWidth: 2 },
    label: {
      text: "KIPP Env Sensor\nMemuat...",
      font: "11px Segoe UI, sans-serif",
      fillColor: Cesium.Color.WHITE,
      showBackground: true,
      backgroundColor: Cesium.Color.fromCssColorString("rgba(20, 30, 51, 0.85)"),
      pixelOffset: new Cesium.Cartesian2(0, -30),
      disableDepthTestDistance: Number.POSITIVE_INFINITY,
    },
  });
}

async function fetchEnvironmentData() {
  countdown = REFRESH_INTERVAL_SEC;
  const cLon = ((dtmMeta.west + dtmMeta.east) / 2).toFixed(4);
  const cLat = ((dtmMeta.south + dtmMeta.north) / 2).toFixed(4);
  const weatherUrl = `https://api.open-meteo.com/v1/forecast?latitude=${cLat}&longitude=${cLon}&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m&timezone=Asia%2FMakassar`;
  const aqUrl = `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${cLat}&longitude=${cLon}&current=pm10,pm2_5,ozone,european_aqi&timezone=Asia%2FMakassar`;

  try {
    const [wRes, aRes] = await Promise.all([fetch(weatherUrl), fetch(aqUrl)]);
    const wData = await wRes.json();
    const aData = await aRes.json();
    const wc = wData.current;
    const ac = aData.current;

    document.getElementById("envTemp").textContent = `${wc.temperature_2m} °C`;
    document.getElementById("envHum").textContent = `${wc.relative_humidity_2m} %`;
    document.getElementById("envRain").textContent = `${wc.precipitation} mm`;
    document.getElementById("envWind").textContent = `${wc.wind_speed_10m} km/h (${wc.wind_direction_10m}°)`;
    document.getElementById("envPM25").textContent = `${ac.pm2_5} µg/m³`;

    const aqi = ac.european_aqi;
    let aqiStatus = "Baik";
    let beaconColor = Cesium.Color.fromCssColorString("#2dd4bf");
    if (aqi > 60) { aqiStatus = "Buruk"; beaconColor = Cesium.Color.fromCssColorString("#ef4444"); }
    else if (aqi > 40) { aqiStatus = "Sedang"; beaconColor = Cesium.Color.fromCssColorString("#f59e0b"); }

    const aqiEl = document.getElementById("envAQI");
    aqiEl.textContent = `${aqi} (${aqiStatus})`;
    aqiEl.style.color = beaconColor.toCssColorString();

    const nowStr = new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    document.getElementById("envSource").textContent = `Open-Meteo · ${nowStr}`;
    document.getElementById("envTimer").textContent = `Auto-refresh: ${countdown}s`;

    if (envBeaconEntity) {
      envBeaconEntity.point.color = beaconColor;
      envBeaconEntity.label.text = `KIPP Env (${aqiStatus})\n${wc.temperature_2m}°C · RH ${wc.relative_humidity_2m}% · PM2.5 ${ac.pm2_5}`;
    }
  } catch (err) {
    document.getElementById("envSource").textContent = "API gagal dimuat";
  }
}

function setupControls() {
  // Accordion layer groups
  document.querySelectorAll(".group-header").forEach((btn) => {
    btn.onclick = () => {
      const target = document.getElementById(btn.dataset.target);
      target.classList.toggle("collapsed");
      btn.querySelector(".chev").textContent = target.classList.contains("collapsed") ? "▸" : "▾";
    };
  });

  // Panel hide/show toggles
  document.getElementById("btnToggleLeft").onclick = () => {
    document.getElementById("leftPanel").classList.toggle("panel-hidden-left");
  };
  document.getElementById("btnToggleRight").onclick = () => {
    document.getElementById("rightPanel").classList.toggle("panel-hidden-right");
  };
  document.getElementById("btnCollapseEnv").onclick = () => {
    document.getElementById("envBody").classList.toggle("hidden");
  };
  document.getElementById("btnCollapseBldg").onclick = () => {
    const body = document.getElementById("bldgBody");
    const isHidden = body.classList.toggle("hidden");
    document.getElementById("btnCollapseBldg").textContent = isHidden ? "▸" : "▾";
  };

  // Layer toggles
  document.getElementById("chkBasemap").onchange = (e) => (basemapLayer.show = e.target.checked);
  document.getElementById("chkOrtho").onchange = (e) => (orthoLayer.show = e.target.checked);
  document.getElementById("chkHillshade").onchange = (e) => (hillshadeLayer.show = e.target.checked);
  document.getElementById("chkTerrain").onchange = (e) => {
    viewer.terrainProvider = e.target.checked ? dtmTerrainProvider : flatTerrainProvider;
  };
  document.getElementById("chkLOD2").onchange = (e) => lod2Entities.forEach((ent) => (ent.show = e.target.checked));
  document.getElementById("chkShadows").onchange = (e) => {
    viewer.shadows = e.target.checked;
    viewer.scene.globe.enableLighting = e.target.checked;
  };
  document.getElementById("rngOrthoAlpha").oninput = (e) => (orthoLayer.alpha = parseFloat(e.target.value));
  document.getElementById("rngSunHour").oninput = (e) => setSunHour(parseFloat(e.target.value));

  // Land cover toggles
  [["chkLCWater", "water"], ["chkLCVeg", "veg"], ["chkLCBuilt", "built"], ["chkLCOpen", "open"]].forEach(([id, key]) => {
    document.getElementById(id).onchange = (e) => { if (lcLayers[key]) lcLayers[key].show = e.target.checked; };
  });
  document.getElementById("rngLCAlpha").oninput = (e) => {
    const a = parseFloat(e.target.value);
    Object.values(lcLayers).forEach((l) => (l.alpha = a));
  };

  // Flood simulation controls
  document.getElementById("chkFlood").onchange = updateFloodOverlay;
  document.getElementById("rngRainInt").oninput = (e) => {
    document.getElementById("rainIntLbl").textContent = e.target.value;
    if (document.getElementById("chkFlood").checked) updateFloodOverlay();
  };
  document.getElementById("rngRainDur").oninput = (e) => {
    document.getElementById("rainDurLbl").textContent = parseFloat(e.target.value).toFixed(1);
    if (document.getElementById("chkFlood").checked) updateFloodOverlay();
  };

  // Search buildings
  document.getElementById("bldgSearch").oninput = (e) => renderBuildingList(e.target.value);

  // Camera buttons + compass
  document.getElementById("btnOverview").onclick = flyOverview;
  document.getElementById("btnResetCam").onclick = flyOverview;
  document.getElementById("btnTopDown").onclick = () => {
    const cLon = (dtmMeta.west + dtmMeta.east) / 2;
    const cLat = (dtmMeta.south + dtmMeta.north) / 2;
    viewer.camera.flyTo({
      destination: Cesium.Cartesian3.fromDegrees(cLon, cLat, 3400),
      orientation: { heading: 0, pitch: Cesium.Math.toRadians(-89), roll: 0 },
      duration: 1.1,
    });
  };
  document.getElementById("compassBtn").onclick = () => {
    viewer.camera.flyTo({
      destination: viewer.camera.position,
      orientation: { heading: 0, pitch: viewer.camera.pitch, roll: 0 },
      duration: 0.6,
    });
  };

  document.getElementById("btnRefreshEnv").onclick = fetchEnvironmentData;
  document.getElementById("btnCloseInsp").onclick = () => {
    document.getElementById("inspectorPanel").classList.add("hidden");
    highlightBuilding(null);
  };
  document.getElementById("btnZoomSelected").onclick = () => {
    if (selectedEntity) zoomToEntity(selectedEntity);
  };
}

function setupInteractions() {
  const handler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);

  // Single click: inspect building
  handler.setInputAction((click) => {
    const picked = viewer.scene.pick(click.position);
    if (Cesium.defined(picked) && picked.id && picked.id.properties) {
      const props = {};
      picked.id.properties.propertyNames.forEach((k) => {
        props[k] = picked.id.properties[k].getValue();
      });
      showInspector(props, picked.id);
    }
  }, Cesium.ScreenSpaceEventType.LEFT_CLICK);

  // Double click: fly to clicked building or terrain point
  handler.setInputAction((click) => {
    const picked = viewer.scene.pick(click.position);
    if (Cesium.defined(picked) && picked.id && picked.id.properties) {
      const props = {};
      picked.id.properties.propertyNames.forEach((k) => {
        props[k] = picked.id.properties[k].getValue();
      });
      showInspector(props, picked.id);
      zoomToEntity(picked.id);
      return;
    }
    const ray = viewer.camera.getPickRay(click.position);
    const pos = viewer.scene.globe.pick(ray, viewer.scene);
    if (pos) {
      const carto = Cesium.Cartographic.fromCartesian(pos);
      viewer.camera.flyTo({
        destination: Cesium.Cartesian3.fromRadians(carto.longitude, carto.latitude, Math.max(carto.height + 220, 180)),
        orientation: { heading: viewer.camera.heading, pitch: Cesium.Math.toRadians(-35), roll: 0 },
        duration: 1.0,
      });
    }
  }, Cesium.ScreenSpaceEventType.LEFT_DOUBLE_CLICK);

  // Mouse move: live coordinates & elevation
  handler.setInputAction((move) => {
    const ray = viewer.camera.getPickRay(move.endPosition);
    const pos = viewer.scene.globe.pick(ray, viewer.scene);
    if (pos) {
      const carto = Cesium.Cartographic.fromCartesian(pos);
      document.getElementById("coordText").textContent =
        `Lon: ${Cesium.Math.toDegrees(carto.longitude).toFixed(5)}° | Lat: ${Cesium.Math.toDegrees(carto.latitude).toFixed(5)}° | Elev: ${carto.height.toFixed(1)} m`;
    }
  }, Cesium.ScreenSpaceEventType.MOUSE_MOVE);

  // Live compass rotation with camera heading
  viewer.scene.postRender.addEventListener(() => {
    const deg = Cesium.Math.toDegrees(viewer.camera.heading);
    const svg = document.getElementById("compassSvg");
    if (svg) svg.style.transform = `rotate(${-deg}deg)`;
  });
}

function highlightBuilding(bldgId) {
  selectedBldgId = bldgId;
  lod2Entities.forEach((ent) => {
    if (!ent.model) return;
    if (bldgId && ent.id === `lod2_${bldgId}`) {
      ent.model.color = Cesium.Color.fromCssColorString("#2dd4bf");
      ent.model.colorBlendAmount = 0.45;
    } else {
      ent.model.color = Cesium.Color.WHITE;
      ent.model.colorBlendAmount = 0.0;
    }
  });
  renderBuildingList(document.getElementById("bldgSearch").value);
}

function showInspector(props, entity) {
  selectedEntity = entity;
  highlightBuilding(props.bldg_id || null);
  document.getElementById("inspTitle").textContent = `${props.bldg_id || ""} · ${props.nama_objek || "Bangunan"}`;
  const rows = [
    ["ID Objek", props.bldg_id],
    ["Nama", props.nama_objek],
    ["Jenis", props.jenis_objek],
    ["Level of Detail", "LOD2"],
    ["Tinggi (Atribut)", `${props.tinggi_m} m`],
    ["Tinggi Maks (Model)", props.tinggi_max_m ? `${props.tinggi_max_m} m` : "-"],
    ["Elevasi Dasar (DTM)", `${props.base_elev_m} m`],
    ["Luas Footprint", `${Number(props.area_m2).toLocaleString("id-ID")} m²`],
  ];
  document.getElementById("inspBody").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v ?? "-"}</td></tr>`).join("");
  document.getElementById("inspectorPanel").classList.remove("hidden");
}

function zoomToEntity(entity) {
  viewer.flyTo(entity, {
    duration: 1.1,
    offset: new Cesium.HeadingPitchRange(Cesium.Math.toRadians(35), Cesium.Math.toRadians(-30), 220),
  });
}

function flyOverview() {
  const cLon = (dtmMeta.west + dtmMeta.east) / 2;
  const cLat = (dtmMeta.south + dtmMeta.north) / 2;
  viewer.camera.flyTo({
    destination: Cesium.Cartesian3.fromDegrees(cLon, cLat - 0.016, 1150),
    orientation: { heading: Cesium.Math.toRadians(10), pitch: Cesium.Math.toRadians(-32), roll: 0 },
    duration: 1.3,
  });
}

init().catch((err) => {
  console.error(err);
  document.getElementById("statusText").textContent = "Error: " + err.message;
});
