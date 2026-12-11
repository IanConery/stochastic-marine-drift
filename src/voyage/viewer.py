"""Standalone interactive Leaflet HTML atlas for Zero-LKP port-to-port voyage searches."""

import json
from pathlib import Path
from typing import Any, Dict, Mapping

from src.utils.map_viewer import _rings_to_geojson_geometry
from src.voyage.search import HypothesisSurface, VoyageSearchResult


def _serialize_surface(surf: HypothesisSurface) -> Dict[str, Any]:
    contours: Dict[str, Any] = {}
    for lvl, polys, area in (
        ("95", surf.contour_95_polygons, surf.area_95_km2),
        ("80", surf.contour_80_polygons, surf.area_80_km2),
        ("50", surf.contour_50_polygons, surf.area_50_km2),
    ):
        geom = _rings_to_geojson_geometry(polys)
        if geom is not None:
            contours[lvl] = {"geometry": geom, "area_km2": area}
    return {
        "name": surf.name,
        "label": surf.label,
        "weight": surf.weight,
        "map_lat": round(surf.map_lat, 4),
        "map_lon": round(surf.map_lon, 4),
        "area_50_km2": surf.area_50_km2,
        "area_80_km2": surf.area_80_km2,
        "area_95_km2": surf.area_95_km2,
        "sar_pct": surf.sar_pct,
        "in_50": surf.contained_in_50,
        "in_80": surf.contained_in_80,
        "in_95": surf.contained_in_95,
        "err_km": surf.centroid_error_km,
        "diagnostic": surf.peak_diagnostic,
        "contours": contours,
    }


def serialize_voyage_result(case_key: str, res: VoyageSearchResult) -> Dict[str, Any]:
    """Convert a VoyageSearchResult into compact JSON layers for the Leaflet voyage atlas."""
    s = res.spec
    e = res.ensemble
    return {
        "case_key": case_key,
        "name": s.vessel_name,
        "year": s.year,
        "departure_iso": s.departure_iso,
        "is_missing_target": s.is_missing_target,
        "no_debris_found": s.no_debris_found,
        "description": s.description,
        "origin": {"name": s.origin_name, "lat": s.origin_lat, "lon": s.origin_lon},
        "destination": {
            "name": s.destination_name,
            "lat": round(e.effective_dest_lat, 4),
            "lon": round(e.effective_dest_lon, 4),
        },
        "corridor_km": e.corridor_length_km,
        "est_days": e.estimated_duration_days,
        "naive_area_km2": e.naive_corridor_area_km2,
        "weather_source": res.weather_source_label,
        "max_wind_ms": round(res.max_encountered_wind_ms, 1),
        "centerline": [[round(lo, 4), round(la, 4)] for la, lo in e.centerline_coords],
        "alt_centerlines": [
            [[round(lo, 4), round(la, 4)] for la, lo in cl]
            for cl in e.alternative_centerlines
        ],
        "day_isochrones": e.day_isochrones,
        "active_storms": res.active_storms,
        "coeval_witnesses": res.coeval_witnesses,
        "debris_profile": res.debris_detectability_profile,
        "ground_truth": (
            {"lat": s.ground_truth_lat, "lon": s.ground_truth_lon}
            if s.ground_truth_lat is not None and s.ground_truth_lon is not None
            else None
        ),
        "combined": _serialize_surface(res.combined),
        "hypotheses": {k: _serialize_surface(v) for k, v in res.hypotheses.items()},
    }


_VOYAGE_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__PAGE_TITLE__</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<style>
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b1622; color: #e6edf3; }
  #app { display: flex; height: 100%; width: 100%; }
  #sidebar {
    width: 390px; min-width: 330px; max-width: 440px; height: 100%; overflow-y: auto;
    background: #101d2c; border-right: 1px solid #24374d; padding: 14px 16px; z-index: 900;
  }
  #map { flex: 1; height: 100%; background: #0a1929; }
  h1 { font-size: 16px; margin: 0 0 8px 0; color: #8ad8ff; }
  h2 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.7px; color: #7fa2c4; margin: 14px 0 6px 0; border-bottom: 1px solid #22354a; padding-bottom: 4px; }
  .controls { display: flex; gap: 6px; margin-bottom: 8px; }
  select, button {
    background: #172a3f; color: #e6edf3; border: 1px solid #2f4b68; border-radius: 5px;
    padding: 6px 8px; font-size: 13px; cursor: pointer;
  }
  select { flex: 1; }
  button:hover { background: #1f3955; }
  .hyp-tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin: 8px 0; }
  .hyp-btn { font-size: 11.5px; padding: 6px 7px; text-align: left; border-radius: 5px; }
  .hyp-btn.active { background: #1f4b78; border-color: #60a5fa; color: #ffffff; font-weight: 600; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 11px; font-weight: 600; margin-right: 4px; }
  .badge-missing { background: #5a2c10; color: #ffb36b; }
  .badge-bench { background: #12442c; color: #6ee7a8; }
  .badge-neg { background: #3b1d5a; color: #d8b4fe; }
  .desc { font-size: 12.2px; line-height: 1.45; color: #c4d4e3; margin: 8px 0; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 6px 0; }
  .card { background: #142436; border: 1px solid #22374f; border-radius: 6px; padding: 7px 9px; }
  .card .k { font-size: 10px; color: #87a5c2; text-transform: uppercase; }
  .card .v { font-size: 14px; font-weight: 600; color: #f0f6fc; margin-top: 2px; }
  .kv { width: 100%; border-collapse: collapse; font-size: 12px; }
  .kv td { padding: 3px 0; border-bottom: 1px solid #1a2d42; vertical-align: top; }
  .kv td:first-child { color: #8aa8c5; width: 44%; }
  .kv td:last-child { color: #e2ecf5; text-align: right; }
  .legend { display: flex; flex-wrap: wrap; gap: 8px; font-size: 11px; margin-top: 8px; }
  .leg-item { display: flex; align-items: center; gap: 5px; }
  .swatch { width: 12px; height: 12px; border-radius: 2px; display: inline-block; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
</style>
</head>
<body>
<div id="app">
  <aside id="sidebar">
    <h1>__PAGE_TITLE__</h1>
    <div class="controls">
      <select id="caseSelect"></select>
      <button id="fitBtn">Fit</button>
    </div>
    <div class="hyp-tabs" id="hypTabs">
      <button class="hyp-btn active" data-hyp="combined">Combined Posterior</button>
      <button class="hyp-btn" data-hyp="storm">H1: Storm Intercept</button>
      <button class="hyp-btn" data-hyp="reef">H2: Reef / Wreck Traps</button>
      <button class="hyp-btn" data-hyp="structural">H3: Structural + Neg Ev.</button>
    </div>
    <div id="caseMeta"></div>
  </aside>
  <main id="map"></main>
</div>
<script>
const CASES = __CASES_JSON__;
const CASE_KEYS = Object.keys(CASES);

const oceanTiles = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
  { attribution: "Esri, GEBCO, NOAA", maxZoom: 13 }
);
const oceanLabels = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Reference/MapServer/tile/{z}/{y}/{x}",
  { attribution: "", maxZoom: 13 }
);
const darkTiles = L.tileLayer(
  "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
  { attribution: "&copy; OpenStreetMap &copy; CARTO", maxZoom: 18 }
);

const map = L.map("map", { center: [24.0, -76.0], zoom: 5, layers: [oceanTiles, oceanLabels] });
const contourGroup = L.layerGroup().addTo(map);
const routeGroup = L.layerGroup().addTo(map);
const stormGroup = L.layerGroup().addTo(map);
const anchorGroup = L.layerGroup().addTo(map);

L.control.layers(
  { "ESRI Ocean Bathymetry": oceanTiles, "CartoDB Dark": darkTiles },
  {
    "HPD Search Zones (50/80/95%)": contourGroup,
    "Passage Routes & Daily Isochrones": routeGroup,
    "Active IBTrACS Storm Tracks": stormGroup,
    "Ports, MAP & Hidden Ground Truth": anchorGroup
  },
  { collapsed: false }
).addTo(map);

const selectEl = document.getElementById("caseSelect");
CASE_KEYS.forEach((k) => {
  const c = CASES[k];
  const opt = document.createElement("option");
  opt.value = k;
  opt.textContent = `${c.name} (${c.year})`;
  selectEl.appendChild(opt);
});

let activeHyp = "combined";
let currentBounds = null;

function esc(s) {
  return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function fmtCoord(lat, lon) {
  return `${Math.abs(lat).toFixed(3)}&deg;${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(3)}&deg;${lon >= 0 ? "E" : "W"}`;
}

function getSurface(c, hKey) {
  return hKey === "combined" ? c.combined : c.hypotheses[hKey];
}

function renderCase(key) {
  const c = CASES[key];
  if (!c) return;
  const surf = getSurface(c, activeHyp);

  contourGroup.clearLayers();
  routeGroup.clearLayers();
  stormGroup.clearLayers();
  anchorGroup.clearLayers();

  const boundsPts = [
    [c.origin.lat, c.origin.lon],
    [c.destination.lat, c.destination.lon],
    [surf.map_lat, surf.map_lon]
  ];

  // Alternative and primary sailing/steam corridors
  c.alt_centerlines.forEach((cl) => {
    L.polyline(cl.map((p) => [p[1], p[0]]), { color: "#64748b", weight: 1.5, dashArray: "5 5", opacity: 0.7 }).addTo(routeGroup);
  });
  L.polyline(c.centerline.map((p) => [p[1], p[0]]), { color: "#38bdf8", weight: 2.5, opacity: 0.85 })
    .bindPopup(`<b>Primary Physics-Routed Passage</b><br>${esc(c.origin.name)} &rarr; ${esc(c.destination.name)}<br>${c.corridor_km} km (~${c.est_days} days)`)
    .addTo(routeGroup);

  // Daily isochrone markers
  c.day_isochrones.forEach((iso) => {
    L.circleMarker([iso.mean_lat, iso.mean_lon], {
      radius: 4.5, color: "#0284c7", fillColor: "#bae6fd", fillOpacity: 0.9, weight: 1.5
    }).bindPopup(`<b>Day ${iso.day} Passage Isochrone</b><br>Mean: ${fmtCoord(iso.mean_lat, iso.mean_lon)}<br>Spread: &plusmn;${iso.std_lat_km} / &plusmn;${iso.std_lon_km} km`).addTo(routeGroup);
  });

  // Active IBTrACS storm tracks scanned strictly by calendar date
  c.active_storms.forEach((st) => {
    L.polyline(st.track_coords.map((p) => [p[1], p[0]]), { color: "#f43f5e", weight: 2.8, dashArray: "8 4" })
      .bindPopup(`<b>Active IBTrACS Cyclone: ${esc(st.name)} (${st.year})</b><br>Peak wind: ${st.max_wind_ms} m/s`)
      .addTo(stormGroup);
  });

  // HPD Contours for selected hypothesis
  const palettes = {
    combined: { "95": "#14b8a6", "80": "#f59e0b", "50": "#ef4444" },
    storm: { "95": "#fb7185", "80": "#f43f5e", "50": "#be123c" },
    reef: { "95": "#34d399", "80": "#10b981", "50": "#047857" },
    structural: { "95": "#a78bfa", "80": "#8b5cf6", "50": "#6d28d9" }
  };
  const pal = palettes[activeHyp] || palettes.combined;
  ["95", "80", "50"].forEach((lvl) => {
    const entry = surf.contours[lvl];
    if (!entry) return;
    const layer = L.geoJSON(entry.geometry, {
      style: { color: pal[lvl], weight: lvl === "50" ? 2.4 : 1.8, fillColor: pal[lvl], fillOpacity: lvl === "50" ? 0.34 : (lvl === "80" ? 0.24 : 0.16) }
    }).bindPopup(`<b>${esc(surf.label)} — ${lvl}% HPD</b><br>Area: ${entry.area_km2.toLocaleString()} km&sup2;<br>SAR vs Full Corridor: ${surf.sar_pct}%`).addTo(contourGroup);
    const b = layer.getBounds();
    if (b.isValid()) boundsPts.push([b.getSouth(), b.getWest()], [b.getNorth(), b.getEast()]);
  });

  // Ports, MAP centroid, and hidden ground truth (for blinded validation cases)
  L.circleMarker([c.origin.lat, c.origin.lon], { radius: 7, color: "#0ea5e9", weight: 2.5, fillColor: "#e0f2fe", fillOpacity: 1 })
    .bindPopup(`<b>Departure Port</b><br>${esc(c.origin.name)}<br>Departed: ${esc(c.departure_iso)}`).addTo(anchorGroup);
  L.circleMarker([c.destination.lat, c.destination.lon], { radius: 7, color: "#64748b", weight: 2.5, fillColor: "#f1f5f9", fillOpacity: 1 })
    .bindPopup(`<b>Destination / Basin Exit</b><br>${esc(c.destination.name)}`).addTo(anchorGroup);
  L.circleMarker([surf.map_lat, surf.map_lon], { radius: 8.5, color: "#dc2626", weight: 2.5, fillColor: "#fef08a", fillOpacity: 1 })
    .bindPopup(`<b>Predicted Peak Target (${esc(surf.name)})</b><br>${fmtCoord(surf.map_lat, surf.map_lon)}<br>95% Area: ${surf.area_95_km2.toLocaleString()} km&sup2; (SAR ${surf.sar_pct}%)`).addTo(anchorGroup);

  if (c.ground_truth) {
    boundsPts.push([c.ground_truth.lat, c.ground_truth.lon]);
    L.circleMarker([c.ground_truth.lat, c.ground_truth.lon], { radius: 8.5, color: "#15803d", weight: 2.8, fillColor: "#4ade80", fillOpacity: 1 })
      .bindPopup(`<b>Hidden Ground Truth Wreck (Zero-LKP Blind Check)</b><br>${fmtCoord(c.ground_truth.lat, c.ground_truth.lon)}<br>Peak Error: <b>${surf.err_km} km</b><br>In 50%=${surf.in_50} | 80%=${surf.in_80} | 95%=${surf.in_95}`).addTo(anchorGroup);
  }

  currentBounds = L.latLngBounds(boundsPts).pad(0.16);
  map.fitBounds(currentBounds);

  const gtHtml = c.ground_truth ? `
    <h2>Blinded Zero-LKP Validation</h2>
    <table class="kv">
      <tr><td>Hidden Wreck Site</td><td>${fmtCoord(c.ground_truth.lat, c.ground_truth.lon)}</td></tr>
      <tr><td>Peak Centroid Error</td><td><b>${surf.err_km} km</b> (on ${c.corridor_km} km voyage)</td></tr>
      <tr><td>HPD Containment</td><td>50%: ${surf.in_50 ? "Yes" : "No"} | 80%: ${surf.in_80 ? "Yes" : "No"} | 95%: ${surf.in_95 ? "Yes" : "No"}</td></tr>
    </table>` : "";

  document.getElementById("caseMeta").innerHTML = `
    <div>
      <span class="badge ${c.is_missing_target ? "badge-missing" : "badge-bench"}">${c.is_missing_target ? "UNFOUND ZERO-LKP" : "BLINDED BENCHMARK"}</span>
      ${c.no_debris_found ? '<span class="badge badge-neg">NO DEBRIS FILTER</span>' : ""}
    </div>
    <p class="desc">${esc(c.description)}</p>
    <div class="grid">
      <div class="card"><div class="k">Corridor Reduction</div><div class="v">${surf.sar_pct}%</div></div>
      <div class="card"><div class="k">95% HPD Area</div><div class="v">${surf.area_95_km2.toLocaleString()} km&sup2;</div></div>
      <div class="card"><div class="k">50% Core Area</div><div class="v">${surf.area_50_km2.toLocaleString()} km&sup2;</div></div>
      <div class="card"><div class="k">Peak Weather</div><div class="v">${c.max_wind_ms} m/s</div></div>
    </div>
    <h2>Active View: ${esc(surf.label)}</h2>
    <table class="kv">
      <tr><td>Predicted Peak</td><td><b>${fmtCoord(surf.map_lat, surf.map_lon)}</b></td></tr>
      <tr><td>Route</td><td>${esc(c.origin.name)} &rarr; ${esc(c.destination.name)}</td></tr>
      <tr><td>Passage Length</td><td>${c.corridor_km.toLocaleString()} km (~${c.est_days} d)</td></tr>
      <tr><td>Weather Source</td><td>${esc(c.weather_source)}</td></tr>
      <tr><td>Diagnostic</td><td>${esc(surf.diagnostic)}</td></tr>
    </table>
    <h2>Bayesian Hypothesis Weights</h2>
    <table class="kv">
      <tr><td>H1: Storm Intercept</td><td>${(c.hypotheses.storm.weight * 100).toFixed(0)}% (SAR ${c.hypotheses.storm.sar_pct}%)</td></tr>
      <tr><td>H2: Reef / Wreck Traps</td><td>${(c.hypotheses.reef.weight * 100).toFixed(0)}% (SAR ${c.hypotheses.reef.sar_pct}%)</td></tr>
      <tr><td>H3: Structural + Neg Ev.</td><td>${(c.hypotheses.structural.weight * 100).toFixed(0)}% (SAR ${c.hypotheses.structural.sar_pct}%)</td></tr>
    </table>
    ${gtHtml}
    <h2>Legend</h2>
    <div class="legend">
      <div class="leg-item"><span class="swatch" style="background:${pal["50"]};"></span>50% HPD</div>
      <div class="leg-item"><span class="swatch" style="background:${pal["80"]};"></span>80% HPD</div>
      <div class="leg-item"><span class="swatch" style="background:${pal["95"]};"></span>95% HPD</div>
      <div class="leg-item"><span class="dot" style="background:#e0f2fe;border:2px solid #0ea5e9;"></span>Origin</div>
      <div class="leg-item"><span class="dot" style="background:#fef08a;border:2px solid #dc2626;"></span>MAP Peak</div>
      <div class="leg-item"><span class="dot" style="background:#4ade80;border:2px solid #15803d;"></span>Hidden Wreck</div>
    </div>
  `;
}

document.querySelectorAll(".hyp-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".hyp-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeHyp = btn.getAttribute("data-hyp");
    renderCase(selectEl.value);
  });
});

selectEl.addEventListener("change", () => renderCase(selectEl.value));
document.getElementById("fitBtn").addEventListener("click", () => {
  if (currentBounds) map.fitBounds(currentBounds);
});

if (CASE_KEYS.length > 0) renderCase(CASE_KEYS[0]);
</script>
</body>
</html>
"""


def render_voyage_map_html(
    results: Mapping[str, VoyageSearchResult],
    out_html_path: str | Path,
    title: str = "Stochastic Marine Drift — Zero-LKP Voyage Search Atlas",
) -> Path:
    """Render one or more VoyageSearchResult objects to a standalone interactive Leaflet atlas."""
    payload = {k: serialize_voyage_result(k, r) for k, r in results.items()}
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    safe_title = title.replace("<", "&lt;").replace(">", "&gt;")
    html = _VOYAGE_HTML_TEMPLATE.replace("__PAGE_TITLE__", safe_title).replace("__CASES_JSON__", safe_json)

    out_path = Path(out_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
