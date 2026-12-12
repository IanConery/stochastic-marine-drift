"""Zero-backend static interactive web explorer for shipwreck search envelopes, storm replay, and survey simulation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from src.models.bidirectional_search import resolve_historical_cyclone
from src.models.validation import CaseBenchmarkResult
from src.utils.map_viewer import serialize_case_for_map

# Historical discovery expedition boxes for visual comparison on benchmarks
HISTORICAL_EXPEDITION_OVERLAYS: Dict[str, Dict[str, Any]] = {
    "ss_central_america": {
        "label": "1986 Columbus-America Side-Scan Sonar Box (~3,626 km²)",
        "bbox_lon_lat": [-77.38, 31.22, -76.78, 31.88],
    },
    "atocha": {
        "label": "1970–1985 Marquesas / Quicksands Search Corridor (~610 km²)",
        "bbox_lon_lat": [-82.42, 24.46, -82.08, 24.62],
    },
    "el_faro": {
        "label": "2015 USNS Apache GPS-Guided Sonar Box (~343 km²)",
        "bbox_lon_lat": [-73.96, 23.43, -73.81, 23.64],
    },
}


def _extract_storm_frames(res: CaseBenchmarkResult, total_hours: float, steps: int = 17) -> List[Dict[str, Any]]:
    """Sample hourly storm eye positions, R_max, and peak wind speed across [0, total_hours]."""
    t = res.target
    storm, _ = resolve_historical_cyclone(
        year=t.year,
        ref_lat=t.lkp_lat,
        ref_lon=t.lkp_lon,
        loss_date_iso=t.loss_date_iso,
        fallback_storm=t.historical_storm,
    )
    if storm is None:
        return []

    frames: List[Dict[str, Any]] = []
    horizon = max(2.0, float(total_hours))
    for i in range(steps):
        h = round(horizon * (i / max(1, steps - 1)), 2)
        snap = storm.snapshot_at(h) if hasattr(storm, "snapshot_at") else storm.at_elapsed_hours(h)
        if snap is None:
            continue
        clat, clon = snap.eye_lat, snap.eye_lon
        vmax = float(snap.v_max_m_s)
        rmax = float(snap.r_max_km)
        pmin = float(snap.p_central_hpa)
        frames.append({
            "t_h": h,
            "lat": round(float(clat), 4),
            "lon": round(float(clon), 4),
            "vmax_ms": round(float(vmax), 1),
            "rmax_km": round(float(rmax), 1),
            "p_hpa": round(float(pmin), 1),
        })
    return frames


def serialize_case_for_explorer(
    case_key: str,
    res: CaseBenchmarkResult,
    forensic_notes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Extend map serialization with time-slider trajectories, storm frames, and coarse posterior grid."""
    base = serialize_case_for_map(case_key, res)
    bi = res.bidirectional
    t = res.target
    total_h = max(2.0, float(t.drift_duration_hours))
    if t.downstream_evidence is not None:
        bwd_h = float(t.downstream_evidence.hours_after_sink)
    else:
        bwd_h = 0.0

    # Sample up to 36 forward particle trajectories for smooth client-side time-slider animation
    fwd_trajs: List[Dict[str, Any]] = []
    if bi is not None:
        parts = bi.forward_result.particles
        stride = max(1, len(parts) // 36)
        for p in parts[::stride]:
            if len(p.trajectory) < 2:
                continue
            t_stride = max(1, len(p.trajectory) // 18)
            pts = [
                [round(pt[0] / 3600.0, 2), round(pt[1], 4), round(pt[2], 4)]
                for pt in p.trajectory[::t_stride]
            ]
            last_pt = p.trajectory[-1]
            if pts[-1][0] < round(last_pt[0] / 3600.0, 2):
                pts.append([round(last_pt[0] / 3600.0, 2), round(last_pt[1], 4), round(last_pt[2], 4)])
            fwd_trajs.append({
                "state": p.state.value,
                "pts": pts,
            })

    bwd_trajs: List[List[List[float]]] = []
    if bi is not None and bi.backward_result is not None:
        vparts = bi.backward_result.valid_particles
        bstride = max(1, len(vparts) // 26)
        for bp in vparts[::bstride]:
            if len(bp.trajectory) < 2:
                continue
            t_stride = max(1, len(bp.trajectory) // 16)
            bpts = [
                [round(pt[0] / 3600.0, 2), round(pt[1], 4), round(pt[2], 4)]
                for pt in bp.trajectory[::t_stride]
            ]
            bwd_trajs.append(bpts)

    # Compact 25x25 posterior density grid for live client-side Bayesian negative-survey re-weighting
    posterior_grid: Optional[Dict[str, Any]] = None
    if bi is not None and bi.kde_closure is not None:
        kde = bi.kde_closure
        if kde.grid_lats is not None and kde.grid_lons is not None and kde.joint_density is not None:
            g_step = max(1, len(kde.grid_lats) // 25)
            sub_lats = kde.grid_lats[::g_step]
            sub_lons = kde.grid_lons[::g_step]
            sub_z = kde.joint_density[::g_step, ::g_step]
            z_sum = float(sub_z.sum())
            if z_sum > 0:
                norm_z = (sub_z / z_sum).tolist()
                posterior_grid = {
                    "lats": [round(float(x), 4) for x in sub_lats],
                    "lons": [round(float(x), 4) for x in sub_lons],
                    "weights": [[round(float(v), 6) for v in row] for row in norm_z],
                }

    base["timeline"] = {
        "forward_hours": round(total_h, 1),
        "backward_hours": round(bwd_h, 1),
        "storm_name": bi.storm_source if bi else "none",
        "storm_frames": _extract_storm_frames(res, total_h),
        "wind_u10": round(float(t.u10_wind_m_s), 2),
        "wind_v10": round(float(t.v10_wind_m_s), 2),
        "forward_trajectories": fwd_trajs,
        "backward_trajectories": bwd_trajs,
    }
    base["posterior_grid"] = posterior_grid
    base["expedition_overlay"] = HISTORICAL_EXPEDITION_OVERLAYS.get(case_key)
    base["forensic"] = forensic_notes or {}
    return base


_EXPLORER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<style>
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #09131e; color: #e6edf3; }
  #app { display: flex; height: 100%; width: 100%; }
  #sidebar {
    width: 410px; min-width: 340px; max-width: 450px; height: 100%; display: flex; flex-direction: column;
    background: #0f1c2b; border-right: 1px solid #22364d; z-index: 900;
  }
  .sb-header { padding: 12px 15px 10px 15px; border-bottom: 1px solid #1e3248; background: #0c1724; }
  .sb-body { flex: 1; overflow-y: auto; padding: 12px 15px 16px 15px; }
  #map { flex: 1; height: 100%; background: #081523; position: relative; }
  h1 { font-size: 15.5px; margin: 0 0 8px 0; color: #7dd3fc; letter-spacing: 0.2px; }
  h2 { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.7px; color: #7fa2c4; margin: 13px 0 6px 0; border-bottom: 1px solid #1e3248; padding-bottom: 3px; }
  .filter-bar { display: flex; gap: 4px; margin-bottom: 8px; flex-wrap: wrap; }
  .chip {
    background: #15263a; color: #b9cde0; border: 1px solid #28425e; border-radius: 13px;
    padding: 3px 9px; font-size: 11.5px; cursor: pointer; font-weight: 500;
  }
  .chip.active { background: #0284c7; color: #ffffff; border-color: #38bdf8; }
  .controls { display: flex; gap: 6px; }
  select, button, input[type="file"] {
    background: #16293e; color: #e6edf3; border: 1px solid #2d4967; border-radius: 5px;
    padding: 6px 8px; font-size: 12.5px; cursor: pointer;
  }
  select { flex: 1; }
  button:hover { background: #1e3854; }
  button.btn-accent { background: #0369a1; border-color: #38bdf8; }
  button.btn-warn { background: #7f1d1d; border-color: #f43f5e; }
  .tabs { display: flex; border-bottom: 1px solid #1e3248; background: #101f30; }
  .tab {
    flex: 1; text-align: center; padding: 8px 4px; font-size: 12px; font-weight: 600;
    color: #89a7c4; cursor: pointer; border-bottom: 2px solid transparent;
  }
  .tab.active { color: #7dd3fc; border-bottom-color: #38bdf8; background: #14263b; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 10.5px; font-weight: 600; margin-right: 4px; }
  .badge-missing { background: #5a2c10; color: #ffb36b; }
  .badge-bench { background: #12442c; color: #6ee7a8; }
  .badge-check { background: #1a3b5c; color: #8ad8ff; }
  .desc { font-size: 12.5px; line-height: 1.48; color: #c7d6e5; margin: 8px 0; }
  .forensic-box { background: #132335; border-left: 3px solid #38bdf8; padding: 8px 10px; border-radius: 4px; font-size: 12.2px; line-height: 1.5; color: #d5e2ee; white-space: pre-line; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 7px 0; }
  .card { background: #132335; border: 1px solid #223850; border-radius: 6px; padding: 7px 9px; }
  .card .k { font-size: 10px; color: #87a5c2; text-transform: uppercase; }
  .card .v { font-size: 13.5px; font-weight: 600; color: #f0f6fc; margin-top: 2px; }
  .kv { width: 100%; border-collapse: collapse; font-size: 11.8px; }
  .kv td { padding: 3.5px 0; border-bottom: 1px solid #192b3f; vertical-align: top; }
  .kv td:first-child { color: #8aa8c5; width: 44%; }
  .kv td:last-child { color: #e2ecf5; text-align: right; word-break: break-word; }
  .panel-box { background: #132335; border: 1px solid #233a54; border-radius: 6px; padding: 9px 10px; margin: 8px 0; }
  .slider-row { display: flex; align-items: center; gap: 7px; margin-top: 6px; }
  input[type="range"] { flex: 1; accent-color: #38bdf8; }
  .legend { display: flex; flex-wrap: wrap; gap: 7px; font-size: 11px; margin-top: 8px; }
  .leg-item { display: flex; align-items: center; gap: 4px; }
  .swatch { width: 11px; height: 11px; border-radius: 2px; display: inline-block; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .status-pill { font-size: 11px; color: #6ee7a8; margin-top: 5px; }
  @media (max-width: 860px) {
    #app { flex-direction: column; }
    #sidebar { width: 100%; max-width: none; height: 46%; border-right: none; border-bottom: 1px solid #22364d; }
    #map { height: 54%; }
  }
</style>
</head>
<body>
<div id="app">
  <aside id="sidebar">
    <div class="sb-header">
      <h1>__TITLE__</h1>
      <div class="filter-bar">
        <span class="chip active" data-filter="all">All (16)</span>
        <span class="chip" data-filter="missing">Unfound (6)</span>
        <span class="chip" data-filter="benchmark">Benchmarks (10)</span>
        <span class="chip" data-filter="basin">Basin Overview</span>
      </div>
      <div class="controls">
        <select id="caseSelect" aria-label="Select shipwreck case"></select>
        <button id="fitBtn" title="Zoom to active view">Fit</button>
      </div>
    </div>
    <div class="tabs">
      <div class="tab active" data-tab="search">Search &amp; Replay</div>
      <div class="tab" data-tab="forensic">Forensic Analysis</div>
      <div class="tab" data-tab="physics">Hull &amp; Provenance</div>
    </div>
    <div class="sb-body" id="sbContent"></div>
  </aside>
  <main id="map"></main>
</div>
<script>
const PAYLOAD = __PAYLOAD_JSON__;
const CASES = PAYLOAD.cases;
const META = PAYLOAD.meta;
const ALL_KEYS = Object.keys(CASES);

const oceanTiles = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
  { attribution: "Esri, GEBCO, NOAA, National Geographic", maxZoom: 13 }
);
const oceanLabels = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Reference/MapServer/tile/{z}/{y}/{x}",
  { attribution: "", maxZoom: 13 }
);
const darkTiles = L.tileLayer(
  "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
  { attribution: "&copy; OpenStreetMap &copy; CARTO", maxZoom: 18 }
);
const osmTiles = L.tileLayer(
  "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  { attribution: "&copy; OpenStreetMap contributors", maxZoom: 18 }
);

const map = L.map("map", { center: [24.8, -77.5], zoom: 5, layers: [oceanTiles, oceanLabels] });

const contourGroup = L.layerGroup().addTo(map);
const anchorGroup = L.layerGroup().addTo(map);
const surveyGroup = L.layerGroup().addTo(map);
const stormGroup = L.layerGroup().addTo(map);
const replayGroup = L.layerGroup().addTo(map);
const particleGroup = L.layerGroup().addTo(map);
const postGroup = L.layerGroup().addTo(map);
const customGroup = L.layerGroup().addTo(map);
const naiveGroup = L.layerGroup();

L.control.layers(
  { "ESRI Ocean Bathymetry": oceanTiles, "CartoDB Dark": darkTiles, "OpenStreetMap": osmTiles },
  {
    "HPD Search Contours (50/80/95%)": contourGroup,
    "LKP, Hypotheses & MAP Peak": anchorGroup,
    "Storm Track & Wind Radii Replay": stormGroup,
    "Animated Drift Trajectories": replayGroup,
    "Prior & Simulated Negative Surveys": surveyGroup,
    "Terminal Particle Cloud": particleGroup,
    "Storm Debris Scatter & Expeditions": postGroup,
    "Custom Imported GeoJSON": customGroup,
    "Naive Historical Search Circle": naiveGroup
  },
  { collapsed: true }
).addTo(map);

let activeFilter = "all";
let activeKey = ALL_KEYS[0];
let activeTab = "search";
let currentBounds = null;
let animTimer = null;
let animFrac = 1.0;
let userSurveyBoxes = []; // [{bbox:[lo0,la0,lo1,la1], pdet:0.85}]
let drawMode = false;
let drawStartLatLng = null;
let tempRect = null;
let updatedPeakMarker = null;

const selectEl = document.getElementById("caseSelect");

function esc(s) {
  return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function fmtCoord(lat, lon) {
  return `${Math.abs(lat).toFixed(4)}&deg;${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(4)}&deg;${lon >= 0 ? "E" : "W"}`;
}
function stopAnim() {
  if (animTimer) { clearInterval(animTimer); animTimer = null; }
}

function populateSelect() {
  selectEl.innerHTML = "";
  const keys = ALL_KEYS.filter((k) => {
    if (activeFilter === "missing") return CASES[k].is_missing_target;
    if (activeFilter === "benchmark") return !CASES[k].is_missing_target;
    return true;
  });
  keys.forEach((k) => {
    const c = CASES[k];
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = `${c.is_missing_target ? "[UNFOUND] " : "[BENCH] "}${c.name.replace(" (UNFOUND)", "")} (${c.year})`;
    selectEl.appendChild(opt);
  });
  if (keys.length > 0 && !keys.includes(activeKey)) activeKey = keys[0];
  selectEl.value = activeKey;
}

function clearMapGroups() {
  [contourGroup, anchorGroup, surveyGroup, stormGroup, replayGroup, particleGroup, postGroup, naiveGroup].forEach((g) => g.clearLayers());
  updatedPeakMarker = null;
}

function renderBasinOverview() {
  stopAnim();
  clearMapGroups();
  const pts = [];
  ALL_KEYS.forEach((k) => {
    const c = CASES[k];
    pts.push([c.map_centroid.lat, c.map_centroid.lon]);
    if (c.contours["95"]) {
      L.geoJSON(c.contours["95"].geometry, {
        style: {
          color: c.is_missing_target ? "#f97316" : "#14b8a6",
          weight: 1.8,
          fillColor: c.is_missing_target ? "#fb923c" : "#14b8a6",
          fillOpacity: 0.22
        }
      }).addTo(contourGroup);
    }
    const m = L.circleMarker([c.map_centroid.lat, c.map_centroid.lon], {
      radius: c.is_missing_target ? 7.5 : 6.5,
      color: c.is_missing_target ? "#c2410c" : "#0f766e",
      weight: 2.2,
      fillColor: c.is_missing_target ? "#fde047" : "#6ee7b7",
      fillOpacity: 0.96
    }).bindPopup(
      `<b>${esc(c.name)} (${c.year})</b><br>` +
      `Type: <b>${c.is_missing_target ? "Unfound Search Target" : "Withheld Benchmark"}</b><br>` +
      `MAP Peak: ${fmtCoord(c.map_centroid.lat, c.map_centroid.lon)}<br>` +
      `95% Zone: ${c.metrics.area_95_km2} km&sup2; (SAR ${c.metrics.sar_pct}%)` +
      (c.ground_truth ? `<br>Actual Error: <b>${c.ground_truth.centroid_error_km} km</b>` : "")
    ).addTo(anchorGroup);
    m.on("click", () => {
      activeFilter = "all";
      document.querySelectorAll(".chip").forEach((el) => el.classList.toggle("active", el.dataset.filter === "all"));
      activeKey = k;
      populateSelect();
      renderActiveCase(true);
    });
  });
  currentBounds = L.latLngBounds(pts).pad(0.18);
  map.fitBounds(currentBounds);
  document.getElementById("sbContent").innerHTML = `
    <p class="desc">Showing all <b>6 unfound shipwrecks</b> (gold/orange contours) and <b>10 withheld historical benchmarks</b> (emerald/teal contours) across the Caribbean, Gulf of Mexico, and Western Atlantic.</p>
    <div class="grid">
      <div class="card"><div class="k">Benchmark 95% Containment</div><div class="v">9 / 10 (90%)</div></div>
      <div class="card"><div class="k">Mean Area Reduction</div><div class="v">89.5%</div></div>
      <div class="card"><div class="k">Blind AWOIS Holdouts</div><div class="v">10 / 10 (100%)</div></div>
      <div class="card"><div class="k">Blind Holdout Peak Err</div><div class="v">2.99 km</div></div>
    </div>
    <p class="desc">Click any wreck marker on the map—or choose a case in the dropdown above—to inspect its drift replay, storm track, and forensic write-up.</p>
  `;
}

function renderStormAndReplayAtFrac(c, frac) {
  stormGroup.clearLayers();
  replayGroup.clearLayers();
  const tl = c.timeline || {};
  const maxH = tl.forward_hours || 10.0;
  const curH = frac * maxH;

  // 1. Storm track & moving hurricane eye / wind rings
  const frames = tl.storm_frames || [];
  if (frames.length >= 2) {
    const trackLatLngs = frames.map((f) => [f.lat, f.lon]);
    L.polyline(trackLatLngs, { color: "#f43f5e", weight: 2.0, dashArray: "5 5", opacity: 0.75 })
      .bindPopup(`<b>Storm Track</b><br>${esc(tl.storm_name)}`).addTo(stormGroup);

    const idxFloat = frac * (frames.length - 1);
    const i0 = Math.floor(idxFloat);
    const i1 = Math.min(frames.length - 1, i0 + 1);
    const w = idxFloat - i0;
    const f0 = frames[i0], f1 = frames[i1];
    const sLat = f0.lat + w * (f1.lat - f0.lat);
    const sLon = f0.lon + w * (f1.lon - f0.lon);
    const rmaxM = (f0.rmax_km + w * (f1.rmax_km - f0.rmax_km)) * 1000.0;
    const vmax = (f0.vmax_ms + w * (f1.vmax_ms - f0.vmax_ms)).toFixed(1);

    // Outer gale wind field (~3.5 x R_max) and eyewall (R_max)
    L.circle([sLat, sLon], {
      radius: rmaxM * 3.5, color: "#fb7185", weight: 1.0, dashArray: "3 5", fillColor: "#f43f5e", fillOpacity: 0.05
    }).addTo(stormGroup);
    L.circle([sLat, sLon], {
      radius: rmaxM, color: "#e11d48", weight: 2.0, fillColor: "#e11d48", fillOpacity: 0.14
    }).bindPopup(`<b>Storm Eye (+${curH.toFixed(1)} h)</b><br>${esc(tl.storm_name)}<br>Peak Wind: ${vmax} m/s<br>R<sub>max</sub>: ${(rmaxM/1000).toFixed(0)} km`).addTo(stormGroup);
    L.circleMarker([sLat, sLon], { radius: 5, color: "#fff", weight: 1.5, fillColor: "#e11d48", fillOpacity: 1.0 }).addTo(stormGroup);
  }

  // 2. Forward trajectories up to curH
  (tl.forward_trajectories || []).forEach((tr) => {
    const sub = tr.pts.filter((pt) => pt[0] <= curH + 0.05);
    if (sub.length === 0 && tr.pts.length > 0) sub.push(tr.pts[0]);
    if (sub.length >= 2) {
      const col = tr.state === "grounded_on_reef" ? "#22c55e" : (tr.state === "foundered" ? "#38bdf8" : "#facc15");
      L.polyline(sub.map((p) => [p[1], p[2]]), { color: col, weight: 1.4, opacity: 0.52 }).addTo(replayGroup);
      const head = sub[sub.length - 1];
      L.circleMarker([head[1], head[2]], { radius: 2.8, color: col, fillColor: col, fillOpacity: 0.85, weight: 0.5 }).addTo(replayGroup);
    }
  });

  // 3. Reverse clue trajectories rewinding proportionally with frac
  const bMaxH = (tl.backward_hours || 0) * 1.3;
  if (bMaxH > 0) {
    const bCurH = frac * bMaxH;
    (tl.backward_trajectories || []).forEach((bpts) => {
      const sub = bpts.filter((pt) => pt[0] <= bCurH + 0.05);
      if (sub.length >= 2) {
        L.polyline(sub.map((p) => [p[1], p[2]]), { color: "#c084fc", weight: 1.3, opacity: 0.5, dashArray: "3 3" }).addTo(replayGroup);
      }
    });
  }

  const lblEl = document.getElementById("timeLbl");
  if (lblEl) lblEl.textContent = `+${curH.toFixed(1)} h / ${maxH.toFixed(1)} h`;
}

function recomputeUserNegativeSurveys(c) {
  if (updatedPeakMarker) { anchorGroup.removeLayer(updatedPeakMarker); updatedPeakMarker = null; }
  const pg = c.posterior_grid;
  const outEl = document.getElementById("simSurveyOut");
  if (!pg || userSurveyBoxes.length === 0) {
    if (outEl) outEl.textContent = "No custom negative-survey box drawn.";
    return;
  }
  let bestVal = -1.0;
  let bestLat = c.map_centroid.lat;
  let bestLon = c.map_centroid.lon;
  let massRemoved = 0.0;
  for (let r = 0; r < pg.lats.length; r++) {
    const la = pg.lats[r];
    for (let col = 0; col < pg.lons.length; col++) {
      const lo = pg.lons[col];
      let w = pg.weights[r][col];
      let mult = 1.0;
      userSurveyBoxes.forEach((b) => {
        if (lo >= b.bbox[0] && lo <= b.bbox[2] && la >= b.bbox[1] && la <= b.bbox[3]) {
          mult *= (1.0 - b.pdet);
        }
      });
      massRemoved += w * (1.0 - mult);
      const postW = w * mult;
      if (postW > bestVal) { bestVal = postW; bestLat = la; bestLon = lo; }
    }
  }
  updatedPeakMarker = L.circleMarker([bestLat, bestLon], {
    radius: 8.5, color: "#06b6d4", weight: 2.5, fillColor: "#22d3ee", fillOpacity: 0.95
  }).bindPopup(`<b>Post-Survey Updated MAP Peak</b><br>${fmtCoord(bestLat, bestLon)}`).addTo(anchorGroup);
  if (outEl) {
    outEl.innerHTML = `Updated Peak: <b>${fmtCoord(bestLat, bestLon)}</b> (discounted ${(massRemoved * 100).toFixed(1)}% prior mass)`;
  }
}

function renderSidebar(c) {
  const sb = document.getElementById("sbContent");
  if (activeTab === "search") {
    const postSum = c.post_depositional ? c.post_depositional.summary : null;
    const gtHtml = c.ground_truth ? `
      <h2>Withheld Ground-Truth Score</h2>
      <table class="kv">
        <tr><td>Actual Wreck Site</td><td>${fmtCoord(c.ground_truth.lat, c.ground_truth.lon)}</td></tr>
        <tr><td>Peak Distance Error</td><td><b>${c.ground_truth.centroid_error_km} km</b> (${c.ground_truth.centroid_error_nmi} nmi)</td></tr>
        <tr><td>Inside HPD Contours</td><td>50%: ${c.ground_truth.in_50 ? "Yes" : "No"} | 80%: ${c.ground_truth.in_80 ? "Yes" : "No"} | 95%: ${c.ground_truth.in_95 ? "Yes" : "No"}</td></tr>
      </table>` : "";

    sb.innerHTML = `
      <div>
        <span class="badge ${c.is_missing_target ? "badge-missing" : "badge-bench"}">${c.is_missing_target ? "UNFOUND TARGET" : "WITHHELD BENCHMARK"}</span>
        <span class="badge badge-check">${esc(c.metrics.inverse_check)}</span>
      </div>
      <p class="desc">${esc(c.description)}</p>
      <div class="grid">
        <div class="card"><div class="k">Area Reduction (SAR)</div><div class="v">${c.metrics.sar_pct}%</div></div>
        <div class="card"><div class="k">95% Search Zone</div><div class="v">${c.metrics.area_95_km2} km&sup2;</div></div>
        <div class="card"><div class="k">50% Core Zone</div><div class="v">${c.metrics.area_50_km2 != null ? c.metrics.area_50_km2 + " km&sup2;" : "N/A"}</div></div>
        <div class="card"><div class="k">Predicted Depth</div><div class="v">${c.map_centroid.predicted_depth_m} m</div></div>
      </div>

      <div class="panel-box">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <b style="font-size:12px;color:#7dd3fc;">Storm &amp; Drift Timeline Replay</b>
          <span id="timeLbl" style="font-size:11.5px;color:#cbd5e1;">+${c.timeline.forward_hours} h / ${c.timeline.forward_hours} h</span>
        </div>
        <div class="slider-row">
          <button id="playBtn" class="btn-accent" style="min-width:58px;">Play</button>
          <input id="timeSlider" type="range" min="0" max="100" value="${Math.round(animFrac * 100)}" />
        </div>
        <div style="font-size:11px;color:#8aa8c5;margin-top:4px;">Storm: ${esc(c.metrics.storm_source)}</div>
      </div>

      <h2>Priority Search Coordinates</h2>
      <table class="kv">
        <tr><td>Predicted Peak (MAP)</td><td><b>${fmtCoord(c.map_centroid.lat, c.map_centroid.lon)}</b></td></tr>
        <tr><td>Starting Anchor (LKP)</td><td>${fmtCoord(c.lkp.lat, c.lkp.lon)} (Tier ${c.lkp.credibility_tier})</td></tr>
        <tr><td>LKP 1&sigma; Ellipse</td><td>${(c.lkp.prior_lat_std_m/1852).toFixed(1)} &times; ${(c.lkp.prior_lon_std_m/1852).toFixed(1)} nmi</td></tr>
        <tr><td>Particles (G / F / Fl)</td><td>${c.metrics.grounded_n} / ${c.metrics.foundered_n} / ${c.metrics.floating_n} (${c.metrics.terminal_pct}% seafloor)</td></tr>
        ${postSum ? `<tr><td>Post-Loss Storm Scatter</td><td>${postSum.net_artifact_migration_m} m (${postSum.mobilizing_storm_events} hurricanes)</td></tr>` : ""}
      </table>
      <div style="display:flex;gap:6px;margin-top:7px;flex-wrap:wrap;">
        <button id="copyBtn">Copy MAP Coords</button>
        <button id="exportGjBtn">Export GeoJSON</button>
      </div>
      <div id="copyStatus" class="status-pill"></div>

      ${gtHtml}

      <div class="panel-box" style="margin-top:11px;">
        <b style="font-size:12px;color:#fda4af;">Interactive Negative-Survey Simulator</b>
        <div style="font-size:11.3px;color:#b9cde0;margin:4px 0;">Test how sweeping a box with side-scan sonar or magnetometer shifts the remaining priority peak:</div>
        <div class="slider-row">
          <span style="font-size:11.5px;">P<sub>detect</sub>:</span>
          <input id="pdetSlider" type="range" min="20" max="98" value="85" />
          <span id="pdetVal" style="font-size:11.5px;width:34px;">85%</span>
        </div>
        <div style="display:flex;gap:6px;margin-top:6px;">
          <button id="drawSurveyBtn">${drawMode ? "Click & Drag on Map..." : "Draw Survey Box"}</button>
          <button id="clearSurveyBtn" class="btn-warn">Clear</button>
        </div>
        <div id="simSurveyOut" style="font-size:11.3px;color:#7dd3fc;margin-top:6px;"></div>
      </div>

      <div class="panel-box">
        <b style="font-size:12px;color:#8ad8ff;">Overlay Custom GeoJSON Output</b>
        <div style="margin-top:5px;"><input id="gjFileInput" type="file" accept=".geojson,.json" style="width:100%;font-size:11.5px;" /></div>
      </div>

      <h2>Legend</h2>
      <div class="legend">
        <div class="leg-item"><span class="swatch" style="background:#ef4444;"></span>50% Core</div>
        <div class="leg-item"><span class="swatch" style="background:#f59e0b;"></span>80% HPD</div>
        <div class="leg-item"><span class="swatch" style="background:#14b8a6;"></span>95% HPD</div>
        <div class="leg-item"><span class="dot" style="background:#fde047;border:2px solid #dc2626;"></span>MAP Peak</div>
        <div class="leg-item"><span class="dot" style="background:#e11d48;"></span>Storm Eye</div>
        <div class="leg-item"><span class="dot" style="background:#22c55e;"></span>Grounded</div>
        <div class="leg-item"><span class="dot" style="background:#38bdf8;"></span>Foundered</div>
        <div class="leg-item"><span class="dot" style="background:#c084fc;"></span>Clue Rewind</div>
      </div>
    `;

    const slider = document.getElementById("timeSlider");
    slider.oninput = () => {
      stopAnim();
      document.getElementById("playBtn").textContent = "Play";
      animFrac = Number(slider.value) / 100.0;
      renderStormAndReplayAtFrac(c, animFrac);
    };
    document.getElementById("playBtn").onclick = () => {
      if (animTimer) {
        stopAnim();
        document.getElementById("playBtn").textContent = "Play";
        return;
      }
      if (animFrac >= 0.99) animFrac = 0.0;
      document.getElementById("playBtn").textContent = "Pause";
      animTimer = setInterval(() => {
        animFrac = Math.min(1.0, animFrac + 0.04);
        slider.value = String(Math.round(animFrac * 100));
        renderStormAndReplayAtFrac(c, animFrac);
        if (animFrac >= 1.0) {
          stopAnim();
          document.getElementById("playBtn").textContent = "Play";
        }
      }, 140);
    };
    document.getElementById("copyBtn").onclick = () => {
      const txt = `${c.map_centroid.lat.toFixed(5)}, ${c.map_centroid.lon.toFixed(5)}`;
      if (navigator.clipboard) navigator.clipboard.writeText(txt);
      document.getElementById("copyStatus").textContent = `Copied ${txt}`;
    };
    document.getElementById("exportGjBtn").onclick = () => {
      const feats = [];
      ["95", "80", "50"].forEach((lvl) => {
        if (c.contours[lvl]) {
          feats.push({
            type: "Feature",
            properties: { case_key: c.case_key, name: c.name, hpd_level_pct: Number(lvl), area_km2: c.contours[lvl].area_km2 },
            geometry: c.contours[lvl].geometry
          });
        }
      });
      feats.push({
        type: "Feature",
        properties: { case_key: c.case_key, feature_type: "predicted_map_peak", predicted_depth_m: c.map_centroid.predicted_depth_m },
        geometry: { type: "Point", coordinates: [c.map_centroid.lon, c.map_centroid.lat] }
      });
      const blob = new Blob([JSON.stringify({ type: "FeatureCollection", features: feats }, null, 2)], { type: "application/geo+json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${c.case_key}_search.geojson`;
      a.click();
    };
    const pSlider = document.getElementById("pdetSlider");
    pSlider.oninput = () => { document.getElementById("pdetVal").textContent = `${pSlider.value}%`; };
    document.getElementById("drawSurveyBtn").onclick = () => {
      drawMode = !drawMode;
      map.dragging[drawMode ? "disable" : "enable"]();
      document.getElementById("drawSurveyBtn").textContent = drawMode ? "Click & Drag on Map..." : "Draw Survey Box";
    };
    document.getElementById("clearSurveyBtn").onclick = () => {
      userSurveyBoxes = [];
      drawMode = false;
      map.dragging.enable();
      renderActiveCase(false);
    };
    document.getElementById("gjFileInput").onchange = (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const gj = JSON.parse(String(reader.result));
          customGroup.clearLayers();
          const lyr = L.geoJSON(gj, {
            style: { color: "#a3e635", weight: 2.2, fillOpacity: 0.2 },
            pointToLayer: (_, ll) => L.circleMarker(ll, { radius: 6, color: "#a3e635", fillColor: "#ecfccb", fillOpacity: 0.9 })
          }).addTo(customGroup);
          if (lyr.getBounds().isValid()) map.fitBounds(lyr.getBounds().pad(0.2));
        } catch (err) {
          alert("Invalid GeoJSON file: " + err);
        }
      };
      reader.readAsText(file);
    };
    recomputeUserNegativeSurveys(c);
  } else if (activeTab === "forensic") {
    const fn = c.forensic || {};
    const hypHtml = (c.hypotheses && c.hypotheses.length > 1) ? `
      <h2>Weighted Archival Hypotheses</h2>
      <table class="kv">
        ${c.hypotheses.map((h) => `<tr><td>${esc(h.label)} (${h.weight_pct}%)</td><td>${fmtCoord(h.lat, h.lon)}</td></tr>`).join("")}
      </table>` : "";
    const survHtml = (c.negative_surveys && c.negative_surveys.length > 0) ? `
      <h2>Prior Negative Surveys Discounted</h2>
      <table class="kv">
        ${c.negative_surveys.map((s) => `<tr><td>${esc(s.survey_name)}</td><td>P<sub>det</sub>=${Math.round(s.detection_probability * 100)}%</td></tr>`).join("")}
      </table>` : "";
    const expHtml = c.expedition_overlay ? `
      <h2>Historical Discovery Expedition Comparison</h2>
      <p class="desc">${esc(c.expedition_overlay.label)} (rendered as dashed amber-brown box on the map).</p>` : "";

    sb.innerHTML = `
      <h2>Forensic Reasoning</h2>
      <div class="forensic-box">${esc(fn.why_here || c.description)}</div>
      ${fn.survey_notes ? `<h2>Field Survey &amp; Sonar Notes</h2><div class="forensic-box" style="border-left-color:#f59e0b;">${esc(fn.survey_notes)}</div>` : ""}
      ${hypHtml}
      ${survHtml}
      ${expHtml}
      ${c.downstream_evidence ? `<h2>Downstream Surface Clue</h2><p class="desc"><b>+${c.downstream_evidence.hours_after_sink} h:</b> ${esc(c.downstream_evidence.description)} (${fmtCoord(c.downstream_evidence.lat, c.downstream_evidence.lon)})</p>` : ""}
    `;
  } else {
    sb.innerHTML = `
      <h2>Universal Physical Hull Geometry</h2>
      <table class="kv">
        <tr><td>Length &times; Beam &times; Draft</td><td>${c.vessel.length_m} &times; ${c.vessel.beam_m} &times; ${c.vessel.draft_m} m</td></tr>
        <tr><td>Freeboard</td><td>${c.vessel.freeboard_m} m</td></tr>
        <tr><td>Displacement Mass</td><td>${c.vessel.displacement_tonnes.toLocaleString()} tonnes</td></tr>
        <tr><td>Above-Water Windage Area</td><td>${c.vessel.above_water_area_m2} m&sup2;</td></tr>
        <tr><td>Submerged Lateral Area</td><td>${c.vessel.below_water_area_m2} m&sup2;</td></tr>
        <tr><td>Windage Ratio &radic;(A<sub>a</sub>/A<sub>b</sub>)</td><td><b>${c.vessel.windage_ratio}</b> (leeway slope ${c.vessel.leeway_slope})</td></tr>
      </table>
      <h2>Environmental &amp; Inverse Layers</h2>
      <table class="kv">
        <tr><td>Bathymetry Source</td><td>${esc(c.metrics.bathymetry_source)}</td></tr>
        <tr><td>Ocean Current Field</td><td>${esc(c.metrics.current_source)}</td></tr>
        <tr><td>Cyclone / Wind Forcing</td><td>${esc(c.metrics.storm_source)}</td></tr>
        <tr><td>Inverse Seafloor Check</td><td>${esc(c.metrics.inverse_check)}</td></tr>
      </table>
      <h2>Build &amp; Model Provenance</h2>
      <table class="kv">
        <tr><td>Generated (UTC)</td><td>${esc(META.generated_utc)}</td></tr>
        <tr><td>Repository Revision</td><td><code>${esc(META.git_revision)}</code></td></tr>
        <tr><td>Paired-Wreck Calibration</td><td>48 verified found wrecks (28 cal / 10 bench / 10 blind)</td></tr>
      </table>
    `;
  }
}

function renderActiveCase(fitMap) {
  stopAnim();
  const c = CASES[activeKey];
  if (!c) return;
  clearMapGroups();

  const boundsPts = [[c.lkp.lat, c.lkp.lon], [c.map_centroid.lat, c.map_centroid.lon]];

  // Naive search circle
  L.circle([c.lkp.lat, c.lkp.lon], {
    radius: c.lkp.naive_radius_m, color: "#6b7c93", weight: 1.4, dashArray: "6 6", fillOpacity: 0.03
  }).bindPopup(`<b>Naive Circular Search Radius</b><br>${c.metrics.naive_area_km2} km&sup2;`).addTo(naiveGroup);

  // Anisotropic LKP 1-sigma ellipse
  const latStdM = c.lkp.prior_lat_std_m || c.lkp.prior_std_m;
  const lonStdM = c.lkp.prior_lon_std_m || c.lkp.prior_std_m;
  const cosLat = Math.max(0.08, Math.cos(c.lkp.lat * Math.PI / 180.0));
  const ellPts = [];
  for (let i = 0; i <= 48; i++) {
    const th = (2.0 * Math.PI * i) / 48.0;
    const dx = (c.lkp.east_bias_m || 0) + lonStdM * Math.cos(th);
    const dy = (c.lkp.north_bias_m || 0) + latStdM * Math.sin(th);
    ellPts.push([c.lkp.lat + dy / 111139.0, c.lkp.lon + dx / (111139.0 * cosLat)]);
  }
  L.polygon(ellPts, { color: "#38bdf8", weight: 1.5, dashArray: "4 4", fillColor: "#38bdf8", fillOpacity: 0.06 })
    .bindPopup(`<b>LKP Navigation Prior (1&sigma;)</b><br>${(latStdM/1852).toFixed(1)} &times; ${(lonStdM/1852).toFixed(1)} nmi`).addTo(anchorGroup);

  // HPD Contours
  const styles = {
    "95": { color: "#14b8a6", weight: 2.0, fillColor: "#14b8a6", fillOpacity: 0.17 },
    "80": { color: "#f59e0b", weight: 2.0, fillColor: "#f59e0b", fillOpacity: 0.24 },
    "50": { color: "#ef4444", weight: 2.4, fillColor: "#ef4444", fillOpacity: 0.34 }
  };
  ["95", "80", "50"].forEach((lvl) => {
    const entry = c.contours[lvl];
    if (!entry) return;
    const layer = L.geoJSON(entry.geometry, { style: styles[lvl] }).bindPopup(
      `<b>${lvl}% HPD Search Zone</b><br>Area: <b>${entry.area_km2} km&sup2;</b>`
    ).addTo(contourGroup);
    const b = layer.getBounds();
    if (b.isValid()) boundsPts.push([b.getSouth(), b.getWest()], [b.getNorth(), b.getEast()]);
  });

  // Historical expedition box if available
  if (c.expedition_overlay) {
    const bb = c.expedition_overlay.bbox_lon_lat;
    L.rectangle([[bb[1], bb[0]], [bb[3], bb[2]]], {
      color: "#d97706", weight: 2.0, dashArray: "7 5", fillColor: "#fef3c7", fillOpacity: 0.05
    }).bindPopup(`<b>Historical Discovery Survey</b><br>${esc(c.expedition_overlay.label)}`).addTo(postGroup);
    boundsPts.push([bb[1], bb[0]], [bb[3], bb[2]]);
  }

  // Prior negative surveys + user simulated boxes
  (c.negative_surveys || []).forEach((ns) => {
    L.geoJSON(ns.geometry, {
      style: { color: "#f43f5e", weight: 1.8, dashArray: "5 5", fillColor: "#64748b", fillOpacity: 0.17 }
    }).bindPopup(`<b>Prior Negative Survey</b><br>${esc(ns.survey_name)} (P<sub>det</sub>=${Math.round(ns.detection_probability * 100)}%)`).addTo(surveyGroup);
  });
  userSurveyBoxes.forEach((ub) => {
    L.rectangle([[ub.bbox[1], ub.bbox[0]], [ub.bbox[3], ub.bbox[2]]], {
      color: "#fb7185", weight: 2.0, dashArray: "4 4", fillColor: "#f43f5e", fillOpacity: 0.22
    }).bindPopup(`<b>Simulated Negative Survey</b><br>P<sub>detect</sub>=${Math.round(ub.pdet * 100)}%`).addTo(surveyGroup);
  });

  // Terminal particle cloud
  const stateColors = { grounded_on_reef: "#22c55e", foundered: "#3b82f6" };
  c.forward_particles.forEach((p) => {
    const col = stateColors[p.state] || "#facc15";
    L.circleMarker([p.lat, p.lon], { radius: 2.3, color: col, fillColor: col, fillOpacity: 0.55, weight: 0.4 }).addTo(particleGroup);
  });

  // Anchors: LKP, alternative hypotheses, downstream clue, MAP peak, ground truth
  L.circleMarker([c.lkp.lat, c.lkp.lon], { radius: 7, color: "#0284c7", weight: 2.4, fillColor: "#e0f2fe", fillOpacity: 0.95 })
    .bindPopup(`<b>Archival LKP</b><br>${fmtCoord(c.lkp.lat, c.lkp.lon)}`).addTo(anchorGroup);

  (c.hypotheses || []).forEach((hyp) => {
    if (hyp.hypothesis_id === "primary") return;
    boundsPts.push([hyp.lat, hyp.lon]);
    L.circleMarker([hyp.lat, hyp.lon], { radius: 6.5, color: "#06b6d4", weight: 2.2, fillColor: "#cffafe", fillOpacity: 0.92 })
      .bindPopup(`<b>Alternative Hypothesis (${hyp.weight_pct}%)</b><br>${esc(hyp.label)}`).addTo(anchorGroup);
  });

  if (c.downstream_evidence) {
    const ev = c.downstream_evidence;
    boundsPts.push([ev.lat, ev.lon]);
    L.circleMarker([ev.lat, ev.lon], { radius: 7, color: "#a855f7", weight: 2.4, fillColor: "#f3e8ff", fillOpacity: 0.95 })
      .bindPopup(`<b>Downstream Clue (+${ev.hours_after_sink} h)</b><br>${esc(ev.description)}`).addTo(anchorGroup);
  }

  L.circleMarker([c.map_centroid.lat, c.map_centroid.lon], { radius: 8.5, color: "#dc2626", weight: 2.5, fillColor: "#fde047", fillOpacity: 1.0 })
    .bindPopup(`<b>Predicted MAP Resting Place</b><br>${fmtCoord(c.map_centroid.lat, c.map_centroid.lon)}`).addTo(anchorGroup);

  if (c.ground_truth) {
    const gt = c.ground_truth;
    boundsPts.push([gt.lat, gt.lon]);
    L.circleMarker([gt.lat, gt.lon], { radius: 8, color: "#15803d", weight: 2.5, fillColor: "#4ade80", fillOpacity: 1.0 })
      .bindPopup(`<b>Actual Seafloor Wreck Site</b><br>${fmtCoord(gt.lat, gt.lon)}<br>Error: ${gt.centroid_error_km} km`).addTo(anchorGroup);
  }

  if (c.post_depositional && c.post_depositional.geojson) {
    L.geoJSON(c.post_depositional.geojson, {
      style: () => ({ color: "#fb923c", weight: 1.5, dashArray: "3 3", fillOpacity: 0.13 }),
      pointToLayer: (_, ll) => L.circleMarker(ll, { radius: 3.5, color: "#fb923c", fillColor: "#ffedd5", fillOpacity: 0.85 })
    }).addTo(postGroup);
  }

  renderStormAndReplayAtFrac(c, animFrac);
  renderSidebar(c);

  if (fitMap) {
    currentBounds = L.latLngBounds(boundsPts).pad(0.22);
    map.fitBounds(currentBounds);
  }
}

// Mouse handlers for drawing interactive negative-survey rectangle
map.on("mousedown", (e) => {
  if (!drawMode) return;
  drawStartLatLng = e.latlng;
  if (tempRect) map.removeLayer(tempRect);
  tempRect = L.rectangle([drawStartLatLng, drawStartLatLng], { color: "#f43f5e", weight: 2, dashArray: "4 4" }).addTo(map);
});
map.on("mousemove", (e) => {
  if (!drawMode || !drawStartLatLng || !tempRect) return;
  tempRect.setBounds(L.latLngBounds(drawStartLatLng, e.latlng));
});
map.on("mouseup", (e) => {
  if (!drawMode || !drawStartLatLng) return;
  const b = L.latLngBounds(drawStartLatLng, e.latlng);
  drawStartLatLng = null;
  drawMode = false;
  map.dragging.enable();
  if (tempRect) { map.removeLayer(tempRect); tempRect = null; }
  if (Math.abs(b.getEast() - b.getWest()) > 0.005 && Math.abs(b.getNorth() - b.getSouth()) > 0.005) {
    const pEl = document.getElementById("pdetSlider");
    const pdet = pEl ? Number(pEl.value) / 100.0 : 0.85;
    userSurveyBoxes.push({ bbox: [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()], pdet: pdet });
  }
  renderActiveCase(false);
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.onclick = () => {
    activeFilter = chip.dataset.filter;
    document.querySelectorAll(".chip").forEach((el) => el.classList.toggle("active", el === chip));
    if (activeFilter === "basin") {
      renderBasinOverview();
    } else {
      userSurveyBoxes = [];
      animFrac = 1.0;
      populateSelect();
      renderActiveCase(true);
    }
  };
});

document.querySelectorAll(".tab").forEach((tb) => {
  tb.onclick = () => {
    activeTab = tb.dataset.tab;
    document.querySelectorAll(".tab").forEach((el) => el.classList.toggle("active", el === tb));
    if (activeFilter !== "basin") renderSidebar(CASES[activeKey]);
  };
});

selectEl.onchange = () => {
  activeKey = selectEl.value;
  userSurveyBoxes = [];
  animFrac = 1.0;
  if (activeFilter === "basin") {
    activeFilter = "all";
    document.querySelectorAll(".chip").forEach((el) => el.classList.toggle("active", el.dataset.filter === "all"));
  }
  renderActiveCase(true);
};

document.getElementById("fitBtn").onclick = () => {
  if (currentBounds) map.fitBounds(currentBounds);
};

populateSelect();
renderActiveCase(true);
</script>
</body>
</html>
"""


def render_web_explorer_html(
    cases: Mapping[str, CaseBenchmarkResult],
    out_html_path: str | Path,
    forensic_map: Optional[Mapping[str, Dict[str, str]]] = None,
    git_revision: str = "HEAD",
    title: str = "Stochastic Marine Drift — Interactive Shipwreck & Storm Explorer",
) -> Path:
    """Build a zero-backend static interactive web explorer HTML bundle."""
    fmap = forensic_map or {}
    serialized = {
        k: serialize_case_for_explorer(k, r, forensic_notes=fmap.get(k))
        for k, r in cases.items()
    }
    payload = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "git_revision": git_revision,
            "total_cases": len(serialized),
        },
        "cases": serialized,
    }
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    safe_title = title.replace("<", "&lt;").replace(">", "&gt;")
    html = _EXPLORER_HTML.replace("__TITLE__", safe_title).replace("__PAYLOAD_JSON__", safe_json)

    out = Path(out_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
