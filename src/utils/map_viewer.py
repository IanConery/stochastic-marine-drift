"""Standalone interactive Leaflet HTML map viewer for shipwreck search envelopes and multi-wreck atlases."""

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from src.models.validation import CaseBenchmarkResult


def _rings_to_geojson_geometry(polygons: List[Any]) -> Optional[Dict[str, Any]]:
    """Normalize single-ring or holed polygon ring lists `[exterior_ring, hole1, ...]` to RFC 7946 GeoJSON."""
    if not polygons:
        return None
    norm_polys: List[List[List[List[float]]]] = []
    for item in polygons:
        if not item:
            continue
        if isinstance(item[0][0], (int, float)):
            norm_polys.append([item])
        else:
            norm_polys.append(item)
    if not norm_polys:
        return None
    if len(norm_polys) == 1:
        return {"type": "Polygon", "coordinates": norm_polys[0]}
    return {"type": "MultiPolygon", "coordinates": norm_polys}


def serialize_case_for_map(case_key: str, res: CaseBenchmarkResult) -> Dict[str, Any]:
    """Extract compact, visualization-ready layers and diagnostics from a CaseBenchmarkResult."""
    t = res.target
    m = res.metrics
    bi = res.bidirectional
    kde = bi.kde_closure if bi is not None else None
    post = res.post_depositional_site
    prof = t.profile

    # Downsample particle clouds modestly if huge so standalone HTML stays lightweight
    fwd_points: List[Dict[str, Any]] = []
    if bi is not None:
        step = max(1, len(bi.forward_result.particles) // 400)
        for p in bi.forward_result.particles[::step]:
            la = p.seafloor_lat if p.seafloor_lat is not None else p.lat
            lo = p.seafloor_lon if p.seafloor_lon is not None else p.lon
            fwd_points.append({
                "lat": round(float(la), 5),
                "lon": round(float(lo), 5),
                "state": p.state.value,
            })

    bwd_points: List[Dict[str, Any]] = []
    if kde is not None and kde.bwd_seafloor_lats and kde.bwd_seafloor_lons:
        n_bwd = min(len(kde.bwd_seafloor_lats), len(kde.bwd_seafloor_lons))
        bstep = max(1, n_bwd // 300)
        for idx in range(0, n_bwd, bstep):
            bwd_points.append({
                "lat": round(float(kde.bwd_seafloor_lats[idx]), 5),
                "lon": round(float(kde.bwd_seafloor_lons[idx]), 5),
            })
    elif bi is not None and bi.backward_result is not None:
        bstep = max(1, len(bi.backward_result.valid_particles) // 300)
        for p in bi.backward_result.valid_particles[::bstep]:
            bwd_points.append({
                "lat": round(float(p.current_lat), 5),
                "lon": round(float(p.current_lon), 5),
            })

    contours: Dict[str, Any] = {}
    if kde is not None:
        for lvl, rings, area in (
            ("95", kde.contour_95_polygons, kde.area_95_km2),
            ("80", kde.contour_80_polygons, kde.area_80_km2),
            ("50", kde.contour_50_polygons, kde.area_50_km2),
        ):
            geom = _rings_to_geojson_geometry(rings)
            if geom is not None:
                contours[lvl] = {"geometry": geom, "area_km2": round(float(area), 2)}
        if "95" not in contours:
            la0, la1, lo0, lo1 = kde.contour_95_bbox
            contours["95"] = {
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]],
                },
                "area_km2": round(float(kde.area_95_km2), 2),
            }

    prior_std_m = (
        float(t.epistemic_prior.spatial_prior_std_nmi) * 1852.0
        if t.epistemic_prior is not None
        else 5556.0
    )
    prior_lat_std_m = (
        float(t.epistemic_prior.effective_lat_std_nmi) * 1852.0
        if t.epistemic_prior is not None
        else prior_std_m
    )
    prior_lon_std_m = (
        float(t.epistemic_prior.effective_lon_std_nmi) * 1852.0
        if t.epistemic_prior is not None
        else prior_std_m
    )
    east_bias_m = float(t.epistemic_prior.east_bias_nmi) * 1852.0 if t.epistemic_prior is not None else 0.0
    north_bias_m = float(t.epistemic_prior.north_bias_nmi) * 1852.0 if t.epistemic_prior is not None else 0.0

    neg_surveys_payload: List[Dict[str, Any]] = []
    for ns in getattr(t, "negative_surveys", ()):
        neg_surveys_payload.append({
            "survey_name": ns.survey_name,
            "year": ns.year,
            "detection_probability": round(float(ns.detection_probability), 3),
            "notes": ns.notes,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[round(float(lo), 6), round(float(la), 6)] for lo, la in ns.polygon_lon_lat]],
            },
        })

    alt_hyps = getattr(t, "alternative_hypotheses", ())
    prim_w = max(1e-4, float(getattr(t, "primary_hypothesis_weight", 1.0)))
    tot_w = prim_w + sum(max(1e-4, float(h.weight)) for h in alt_hyps)
    hyps_payload: List[Dict[str, Any]] = []
    if alt_hyps:
        hyps_payload.append({
            "hypothesis_id": "primary",
            "label": "Primary Archival LKP",
            "weight_pct": round(100.0 * prim_w / tot_w, 1),
            "lat": round(float(t.lkp_lat), 5),
            "lon": round(float(t.lkp_lon), 5),
            "drift_hours": float(t.drift_duration_hours),
            "source_citation": t.epistemic_prior.provenance_type if t.epistemic_prior else "primary_dossier",
        })
        for ah in alt_hyps:
            hyps_payload.append({
                "hypothesis_id": ah.hypothesis_id,
                "label": ah.label,
                "weight_pct": round(100.0 * max(1e-4, float(ah.weight)) / tot_w, 1),
                "lat": round(float(ah.lkp_lat), 5),
                "lon": round(float(ah.lkp_lon), 5),
                "drift_hours": float(
                    ah.drift_duration_hours if ah.drift_duration_hours is not None else t.drift_duration_hours
                ),
                "source_citation": ah.source_citation,
            })

    citations_payload = list(getattr(t, "source_citations", ()))

    return {
        "case_key": case_key,
        "name": t.name,
        "year": int(t.year),
        "loss_date_iso": t.loss_date_iso or str(t.year),
        "is_missing_target": bool(t.is_missing_target),
        "description": t.description,
        "vessel": {
            "class_name": prof.class_name,
            "length_m": round(float(prof.length_m), 1),
            "beam_m": round(float(prof.beam_m), 1),
            "draft_m": round(float(prof.draft_meters), 2),
            "freeboard_m": round(float(prof.freeboard_meters), 2),
            "displacement_tonnes": round(float(prof.displacement_tonnes), 1),
            "above_water_area_m2": round(float(prof.above_water_windage_area_m2), 1),
            "below_water_area_m2": round(float(prof.below_water_lateral_area_m2), 1),
            "windage_ratio": round(float(prof.windage_ratio), 3),
            "leeway_slope": round(float(prof.downwind_leeway_slope), 4),
        },
        "lkp": {
            "lat": round(float(t.lkp_lat), 5),
            "lon": round(float(t.lkp_lon), 5),
            "prior_std_m": round(prior_std_m, 1),
            "prior_lat_std_m": round(prior_lat_std_m, 1),
            "prior_lon_std_m": round(prior_lon_std_m, 1),
            "east_bias_m": round(east_bias_m, 1),
            "north_bias_m": round(north_bias_m, 1),
            "naive_radius_m": round(float(t.naive_uncertainty_radius_nmi) * 1852.0, 1),
            "credibility_tier": int(t.epistemic_prior.source_credibility_tier) if t.epistemic_prior else 2,
            "provenance": t.epistemic_prior.provenance_type if t.epistemic_prior else "archival",
            "drift_hours": float(t.drift_duration_hours),
        },
        "downstream_evidence": (
            {
                "lat": round(float(t.downstream_evidence.lat), 5),
                "lon": round(float(t.downstream_evidence.lon), 5),
                "hours_after_sink": float(t.downstream_evidence.hours_after_sink),
                "uncertainty_m": float(t.downstream_evidence.uncertainty_m),
                "description": t.downstream_evidence.description,
            }
            if t.downstream_evidence is not None
            else None
        ),
        "ground_truth": (
            {
                "lat": round(float(t.ground_truth_lat), 5),
                "lon": round(float(t.ground_truth_lon), 5),
                "centroid_error_km": round(float(m.centroid_error_km), 2),
                "centroid_error_nmi": round(float(m.centroid_error_nmi), 2),
                "in_50": bool(m.contained_in_50_pct),
                "in_80": bool(m.contained_in_80_pct),
                "in_95": bool(m.contained_in_95_pct),
            }
            if t.ground_truth_lat is not None and t.ground_truth_lon is not None
            else None
        ),
        "map_centroid": {
            "lat": round(float(m.map_centroid_lat), 5),
            "lon": round(float(m.map_centroid_lon), 5),
            "predicted_depth_m": round(float(bi.mean_predicted_depth_m), 1) if bi else float(t.water_depth_m),
        },
        "metrics": {
            "sar_pct": round(float(m.search_area_reduction_pct), 1),
            "naive_area_km2": round(float(m.naive_search_area_km2), 1),
            "area_95_km2": round(float(m.model_search_area_95_km2), 1),
            "area_80_km2": round(float(kde.area_80_km2), 1) if kde else None,
            "area_50_km2": round(float(kde.area_50_km2), 1) if kde else None,
            "terminal_pct": round(float(bi.terminal_fraction_pct), 1) if bi else 0.0,
            "grounded_n": int(bi.grounded_count) if bi else 0,
            "foundered_n": int(bi.foundered_count) if bi else 0,
            "floating_n": int(bi.still_floating_count) if bi else 0,
            "storm_source": bi.storm_source if bi else "none",
            "bathymetry_source": bi.bathymetry_source_label if bi else "constant",
            "current_source": bi.current_source_label if bi else "constant",
            "inverse_check": bi.inverse_check_label if bi else "none",
            "has_bwd_overlap": bool(kde.has_overlap) if kde else False,
            "negative_surveys_applied": int(kde.negative_surveys_applied) if kde else 0,
        },
        "contours": contours,
        "negative_surveys": neg_surveys_payload,
        "hypotheses": hyps_payload,
        "source_citations": citations_payload,
        "forward_particles": fwd_points,
        "backward_particles": bwd_points,
        "post_depositional": (
            {
                "summary": post.summary(),
                "geojson": post.to_geojson(),
            }
            if post is not None
            else None
        ),
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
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
    width: 365px; min-width: 320px; max-width: 420px; height: 100%; overflow-y: auto;
    background: #101d2c; border-right: 1px solid #24374d; padding: 14px 16px; z-index: 900;
  }
  #map { flex: 1; height: 100%; background: #0a1929; }
  h1 { font-size: 16px; margin: 0 0 8px 0; color: #8ad8ff; letter-spacing: 0.2px; }
  h2 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.7px; color: #7fa2c4; margin: 14px 0 6px 0; border-bottom: 1px solid #22354a; padding-bottom: 4px; }
  .controls { display: flex; gap: 6px; margin-bottom: 10px; }
  select, button {
    background: #172a3f; color: #e6edf3; border: 1px solid #2f4b68; border-radius: 5px;
    padding: 6px 8px; font-size: 13px; cursor: pointer;
  }
  select { flex: 1; }
  button:hover { background: #1f3955; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: 11px; font-weight: 600; margin-right: 4px; }
  .badge-missing { background: #5a2c10; color: #ffb36b; }
  .badge-bench { background: #12442c; color: #6ee7a8; }
  .badge-check { background: #1a3b5c; color: #8ad8ff; }
  .desc { font-size: 12.5px; line-height: 1.45; color: #c4d4e3; margin: 8px 0; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 6px 0; }
  .card { background: #142436; border: 1px solid #22374f; border-radius: 6px; padding: 7px 9px; }
  .card .k { font-size: 10.5px; color: #87a5c2; text-transform: uppercase; }
  .card .v { font-size: 14px; font-weight: 600; color: #f0f6fc; margin-top: 2px; }
  .kv { width: 100%; border-collapse: collapse; font-size: 12px; }
  .kv td { padding: 3px 0; border-bottom: 1px solid #1a2d42; vertical-align: top; }
  .kv td:first-child { color: #8aa8c5; width: 44%; }
  .kv td:last-child { color: #e2ecf5; text-align: right; word-break: break-word; }
  .legend { display: flex; flex-wrap: wrap; gap: 8px; font-size: 11.5px; margin-top: 8px; }
  .leg-item { display: flex; align-items: center; gap: 5px; }
  .swatch { width: 12px; height: 12px; border-radius: 2px; display: inline-block; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .copy-msg { font-size: 11px; color: #6ee7a8; margin-left: 6px; }
  @media (max-width: 820px) {
    #app { flex-direction: column; }
    #sidebar { width: 100%; max-width: none; height: 42%; border-right: none; border-bottom: 1px solid #24374d; }
    #map { height: 58%; }
  }
</style>
</head>
<body>
<div id="app">
  <aside id="sidebar">
    <h1>__PAGE_TITLE__</h1>
    <div class="controls">
      <select id="caseSelect" aria-label="Select shipwreck case"></select>
      <button id="fitBtn" title="Zoom map to active case">Fit</button>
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

const map = L.map("map", { center: [24.5, -78.0], zoom: 6, layers: [oceanTiles, oceanLabels] });

const contourGroup = L.layerGroup().addTo(map);
const anchorGroup = L.layerGroup().addTo(map);
const surveyGroup = L.layerGroup().addTo(map);
const particleGroup = L.layerGroup().addTo(map);
const postGroup = L.layerGroup().addTo(map);
const naiveGroup = L.layerGroup();

L.control.layers(
  { "ESRI Ocean Bathymetry": oceanTiles, "CartoDB Dark": darkTiles, "OpenStreetMap": osmTiles },
  {
    "HPD Search Contours (50/80/95%)": contourGroup,
    "LKP, Hypotheses & MAP Centroid": anchorGroup,
    "Prior Negative Surveys": surveyGroup,
    "Forward / Backward Particles": particleGroup,
    "Post-Depositional Scatter": postGroup,
    "Naive Historical Search Circle": naiveGroup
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

let currentBounds = null;

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function fmtCoord(lat, lon) {
  const latHem = lat >= 0 ? "N" : "S";
  const lonHem = lon >= 0 ? "E" : "W";
  return `${Math.abs(lat).toFixed(4)}&deg;${latHem}, ${Math.abs(lon).toFixed(4)}&deg;${lonHem}`;
}

function renderCase(key) {
  const c = CASES[key];
  if (!c) return;
  contourGroup.clearLayers();
  anchorGroup.clearLayers();
  surveyGroup.clearLayers();
  particleGroup.clearLayers();
  postGroup.clearLayers();
  naiveGroup.clearLayers();

  const boundsPts = [[c.lkp.lat, c.lkp.lon], [c.map_centroid.lat, c.map_centroid.lon]];

  // Naive search area circle (off by default in layer toggle)
  L.circle([c.lkp.lat, c.lkp.lon], {
    radius: c.lkp.naive_radius_m,
    color: "#6b7c93", weight: 1.5, dashArray: "6 6", fillOpacity: 0.04
  }).bindPopup(`<b>Naive Archival Uncertainty Radius</b><br>${(c.lkp.naive_radius_m / 1852).toFixed(1)} nmi (${c.metrics.naive_area_km2} km&sup2;)`).addTo(naiveGroup);

  // Era-calibrated anisotropic 1-sigma navigation ellipse around LKP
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
  L.polygon(ellPts, {
    color: "#38bdf8", weight: 1.5, dashArray: "4 4", fillColor: "#38bdf8", fillOpacity: 0.06
  }).bindPopup(
    `<b>LKP Navigation Prior (1&sigma;)</b><br>&sigma;<sub>lat</sub> = ${(latStdM / 1852).toFixed(1)} nmi, &sigma;<sub>lon</sub> = ${(lonStdM / 1852).toFixed(1)} nmi (Tier ${c.lkp.credibility_tier})`
  ).addTo(anchorGroup);

  // Prior negative-survey polygons (Bayesian post-survey attenuation)
  (c.negative_surveys || []).forEach((ns) => {
    const sLayer = L.geoJSON(ns.geometry, {
      style: { color: "#f43f5e", weight: 1.8, dashArray: "5 5", fillColor: "#64748b", fillOpacity: 0.16 }
    }).bindPopup(
      `<b>Prior Negative Survey</b><br>${esc(ns.survey_name)}${ns.year ? " (" + ns.year + ")" : ""}<br>P<sub>detect</sub>: <b>${Math.round(ns.detection_probability * 100)}%</b><br>${esc(ns.notes || "")}`
    ).addTo(surveyGroup);
    const sb = sLayer.getBounds();
    if (sb.isValid()) boundsPts.push([sb.getSouth(), sb.getWest()], [sb.getNorth(), sb.getEast()]);
  });

  // Alternative hypothesis LKP pins
  (c.hypotheses || []).forEach((hyp) => {
    if (hyp.hypothesis_id === "primary") return;
    boundsPts.push([hyp.lat, hyp.lon]);
    L.circleMarker([hyp.lat, hyp.lon], {
      radius: 6.5, color: "#06b6d4", weight: 2.2, fillColor: "#cffafe", fillOpacity: 0.92
    }).bindPopup(
      `<b>Alternative Hypothesis (${hyp.weight_pct}%)</b><br>${esc(hyp.label)}<br>Coords: ${fmtCoord(hyp.lat, hyp.lon)}<br>Source: ${esc(hyp.source_citation || "archival")}`
    ).addTo(anchorGroup);
  });

  // True non-rectangular 95%, 80%, 50% HPD polygons
  const styles = {
    "95": { color: "#14b8a6", weight: 2.0, fillColor: "#14b8a6", fillOpacity: 0.18 },
    "80": { color: "#f59e0b", weight: 2.0, fillColor: "#f59e0b", fillOpacity: 0.25 },
    "50": { color: "#ef4444", weight: 2.4, fillColor: "#ef4444", fillOpacity: 0.34 }
  };
  ["95", "80", "50"].forEach((lvl) => {
    const entry = c.contours[lvl];
    if (!entry) return;
    const layer = L.geoJSON(entry.geometry, { style: styles[lvl] }).bindPopup(
      `<b>${lvl}% HPD Search Contour</b><br>Case: ${esc(c.name)}<br>Area: <b>${entry.area_km2} km&sup2;</b><br>SAR vs Naive: <b>${c.metrics.sar_pct}%</b>`
    ).addTo(contourGroup);
    const b = layer.getBounds();
    if (b.isValid()) {
      boundsPts.push([b.getSouth(), b.getWest()], [b.getNorth(), b.getEast()]);
    }
  });

  // Forward particle cloud (distinct colors for reef grounding, deep foundering, and still-floating states)
  const stateColors = {
    grounded_on_reef: "#22c55e",
    foundered: "#3b82f6",
    sailing_damaged: "#facc15",
    heaved_to: "#facc15",
    jettisoning_cargo: "#facc15",
    derelict_dead_drift: "#facc15",
    floating: "#facc15"
  };
  c.forward_particles.forEach((p) => {
    const col = stateColors[p.state] || "#facc15";
    L.circleMarker([p.lat, p.lon], {
      radius: 2.6, color: col,
      fillColor: col, fillOpacity: 0.68, weight: 0.5
    }).addTo(particleGroup);
  });

  // Backward seafloor-projected clue cloud
  c.backward_particles.forEach((p) => {
    L.circleMarker([p.lat, p.lon], {
      radius: 2.6, color: "#c084fc", fillColor: "#c084fc", fillOpacity: 0.65, weight: 0.5
    }).addTo(particleGroup);
  });

  // LKP marker
  L.circleMarker([c.lkp.lat, c.lkp.lon], {
    radius: 7, color: "#0ea5e9", weight: 2.5, fillColor: "#e0f2fe", fillOpacity: 0.95
  }).bindPopup(
    `<b>Archival LKP</b><br>${esc(c.name)} (${c.year})<br>Coords: ${fmtCoord(c.lkp.lat, c.lkp.lon)}<br>Provenance: ${esc(c.lkp.provenance)} (Tier ${c.lkp.credibility_tier})`
  ).addTo(anchorGroup);

  // Downstream evidence pin
  if (c.downstream_evidence) {
    const ev = c.downstream_evidence;
    boundsPts.push([ev.lat, ev.lon]);
    L.circleMarker([ev.lat, ev.lon], {
      radius: 7, color: "#a855f7", weight: 2.5, fillColor: "#f3e8ff", fillOpacity: 0.95
    }).bindPopup(
      `<b>Downstream Evidence (+${ev.hours_after_sink} h)</b><br>${esc(ev.description)}<br>Coords: ${fmtCoord(ev.lat, ev.lon)}`
    ).addTo(anchorGroup);
  }

  // MAP Centroid marker
  L.circleMarker([c.map_centroid.lat, c.map_centroid.lon], {
    radius: 8, color: "#dc2626", weight: 2.5, fillColor: "#fef08a", fillOpacity: 1.0
  }).bindPopup(
    `<b>Predicted MAP Search Centroid</b><br>Coords: <b>${fmtCoord(c.map_centroid.lat, c.map_centroid.lon)}</b><br>Mean Depth: ${c.map_centroid.predicted_depth_m} m<br>95% HPD Area: ${c.metrics.area_95_km2} km&sup2; (SAR ${c.metrics.sar_pct}%)`
  ).addTo(anchorGroup);

  // Ground truth pin (benchmarks only)
  if (c.ground_truth) {
    const gt = c.ground_truth;
    boundsPts.push([gt.lat, gt.lon]);
    L.circleMarker([gt.lat, gt.lon], {
      radius: 8, color: "#15803d", weight: 2.5, fillColor: "#4ade80", fillOpacity: 1.0
    }).bindPopup(
      `<b>Confirmed Archaeological Ground Truth</b><br>Coords: ${fmtCoord(gt.lat, gt.lon)}<br>Centroid Error: <b>${gt.centroid_error_km} km</b> (${gt.centroid_error_nmi} nmi)<br>Contained: 50%=${gt.in_50}, 80%=${gt.in_80}, 95%=${gt.in_95}`
    ).addTo(anchorGroup);
  }

  // Post-depositional scatter & storm migration
  if (c.post_depositional && c.post_depositional.geojson) {
    L.geoJSON(c.post_depositional.geojson, {
      style: (feat) => {
        const ft = feat.properties && feat.properties.feature_type;
        if (ft === "secondary_scatter_95_percent_contour") return { color: "#fb923c", weight: 1.5, dashArray: "3 3", fillOpacity: 0.14 };
        if (ft === "ballast_mound_95_percent_contour") return { color: "#facc15", weight: 2, fillOpacity: 0.3 };
        return { color: "#fb923c", weight: 2.5 };
      },
      pointToLayer: (feat, latlng) => L.circleMarker(latlng, { radius: 4, color: "#fb923c", fillColor: "#ffedd5", fillOpacity: 0.9 }),
      onEachFeature: (feat, layer) => {
        const p = feat.properties || {};
        layer.bindPopup(`<b>Post-Depositional Site Feature</b><br>${esc(p.feature_type || "")}<br>${esc(p.site_component || "")}`);
      }
    }).addTo(postGroup);
  }

  currentBounds = L.latLngBounds(boundsPts).pad(0.22);
  map.fitBounds(currentBounds);

  // Render sidebar summary
  const postSum = c.post_depositional ? c.post_depositional.summary : null;
  const gtHtml = c.ground_truth ? `
    <h2>Ground Truth Validation</h2>
    <table class="kv">
      <tr><td>Confirmed Site</td><td>${fmtCoord(c.ground_truth.lat, c.ground_truth.lon)}</td></tr>
      <tr><td>MAP Error</td><td>${c.ground_truth.centroid_error_km} km (${c.ground_truth.centroid_error_nmi} nmi)</td></tr>
      <tr><td>HPD Containment</td><td>50%: ${c.ground_truth.in_50 ? "Yes" : "No"} | 80%: ${c.ground_truth.in_80 ? "Yes" : "No"} | 95%: ${c.ground_truth.in_95 ? "Yes" : "No"}</td></tr>
    </table>` : "";

  const postHtml = postSum ? `
    <h2>Post-Depositional Site Formation</h2>
    <table class="kv">
      <tr><td>IBTrACS Storms Replayed</td><td>${postSum.total_storms_analyzed} (${postSum.mobilizing_storm_events} mobilizing)</td></tr>
      <tr><td>Net Artifact Migration</td><td>${postSum.net_artifact_migration_m} m</td></tr>
      <tr><td>Ballast Scour Depth</td><td>${postSum.ballast_mound_scour_depth_m} m</td></tr>
    </table>` : "";

  const hypHtml = (c.hypotheses && c.hypotheses.length > 1) ? `
    <h2>Archival LKP Hypotheses</h2>
    <table class="kv">
      ${c.hypotheses.map((h) => `<tr><td>${esc(h.label)} (${h.weight_pct}%)</td><td>${fmtCoord(h.lat, h.lon)}</td></tr>`).join("")}
    </table>` : "";

  const survHtml = (c.negative_surveys && c.negative_surveys.length > 0) ? `
    <h2>Prior Negative Surveys</h2>
    <table class="kv">
      ${c.negative_surveys.map((s) => `<tr><td>${esc(s.survey_name)}</td><td>P_det=${Math.round(s.detection_probability * 100)}%</td></tr>`).join("")}
    </table>` : "";

  document.getElementById("caseMeta").innerHTML = `
    <div>
      <span class="badge ${c.is_missing_target ? "badge-missing" : "badge-bench"}">${c.is_missing_target ? "UNFOUND TARGET" : "BENCHMARK"}</span>
      <span class="badge badge-check">${esc(c.metrics.inverse_check)}</span>
    </div>
    <p class="desc">${esc(c.description)}</p>
    <div class="grid">
      <div class="card"><div class="k">Search Area Reduction</div><div class="v">${c.metrics.sar_pct}%</div></div>
      <div class="card"><div class="k">95% HPD Area</div><div class="v">${c.metrics.area_95_km2} km&sup2;</div></div>
      <div class="card"><div class="k">50% Core Area</div><div class="v">${c.metrics.area_50_km2 != null ? c.metrics.area_50_km2 + " km&sup2;" : "N/A"}</div></div>
      <div class="card"><div class="k">Seafloor Termination</div><div class="v">${c.metrics.terminal_pct}%</div></div>
    </div>
    <h2>Priority Search Target (MAP)</h2>
    <table class="kv">
      <tr><td>MAP Coordinates</td><td><b>${fmtCoord(c.map_centroid.lat, c.map_centroid.lon)}</b></td></tr>
      <tr><td>Predicted Depth</td><td>${c.map_centroid.predicted_depth_m} m</td></tr>
      <tr><td>Archival LKP</td><td>${fmtCoord(c.lkp.lat, c.lkp.lon)} (Tier ${c.lkp.credibility_tier})</td></tr>
      <tr><td>Particles (G / F / Fl)</td><td>${c.metrics.grounded_n} / ${c.metrics.foundered_n} / ${c.metrics.floating_n}</td></tr>
    </table>
    <div style="margin-top:6px;">
      <button id="copyCoordBtn">Copy MAP Lat/Lon</button><span id="copyMsg" class="copy-msg"></span>
    </div>
    <h2>Vessel Hull &amp; Windage</h2>
    <table class="kv">
      <tr><td>L &times; B &times; T</td><td>${c.vessel.length_m} &times; ${c.vessel.beam_m} &times; ${c.vessel.draft_m} m</td></tr>
      <tr><td>Displacement</td><td>${c.vessel.displacement_tonnes.toLocaleString()} t</td></tr>
      <tr><td>Windage Area (A_above)</td><td>${c.vessel.above_water_area_m2} m&sup2;</td></tr>
      <tr><td>Windage Ratio &radic;(Aa/Ab)</td><td>${c.vessel.windage_ratio} (slope ${c.vessel.leeway_slope})</td></tr>
    </table>
    <h2>Environmental Forcing</h2>
    <table class="kv">
      <tr><td>Bathymetry</td><td>${esc(c.metrics.bathymetry_source)}</td></tr>
      <tr><td>Currents</td><td>${esc(c.metrics.current_source)}</td></tr>
      <tr><td>Storm Forcing</td><td>${esc(c.metrics.storm_source)}</td></tr>
      <tr><td>Inverse Check</td><td>${esc(c.metrics.inverse_check)}</td></tr>
      <tr><td>Downstream Clue</td><td>${c.downstream_evidence ? "+" + c.downstream_evidence.hours_after_sink + " h (" + (c.metrics.has_bwd_overlap ? "fused" : "disjoint") + ")" : "None"}</td></tr>
    </table>
    ${hypHtml}
    ${survHtml}
    ${gtHtml}
    ${postHtml}
    <h2>Legend</h2>
    <div class="legend">
      <div class="leg-item"><span class="swatch" style="background:#ef4444;"></span>50% HPD</div>
      <div class="leg-item"><span class="swatch" style="background:#f59e0b;"></span>80% HPD</div>
      <div class="leg-item"><span class="swatch" style="background:#14b8a6;"></span>95% HPD</div>
      <div class="leg-item"><span class="dot" style="background:#22c55e;"></span>Grounded</div>
      <div class="leg-item"><span class="dot" style="background:#3b82f6;"></span>Foundered</div>
      <div class="leg-item"><span class="dot" style="background:#facc15;"></span>Floating</div>
      <div class="leg-item"><span class="dot" style="background:#c084fc;"></span>Backtracked</div>
      <div class="leg-item"><span class="dot" style="background:#fef08a;border:2px solid #dc2626;"></span>MAP</div>
      <div class="leg-item"><span class="dot" style="background:#e0f2fe;border:2px solid #0ea5e9;"></span>LKP</div>
      <div class="leg-item"><span class="dot" style="background:#f3e8ff;border:2px solid #a855f7;"></span>Debris/Clue</div>
      <div class="leg-item"><span class="dot" style="background:#4ade80;border:2px solid #15803d;"></span>Ground Truth</div>
    </div>
  `;

  document.getElementById("copyCoordBtn").onclick = () => {
    const txt = `${c.map_centroid.lat.toFixed(5)}, ${c.map_centroid.lon.toFixed(5)}`;
    if (navigator.clipboard) navigator.clipboard.writeText(txt);
    document.getElementById("copyMsg").textContent = `Copied ${txt}`;
  };
}

selectEl.addEventListener("change", () => renderCase(selectEl.value));
document.getElementById("fitBtn").addEventListener("click", () => {
  if (currentBounds) map.fitBounds(currentBounds);
});

if (CASE_KEYS.length > 0) renderCase(CASE_KEYS[0]);
</script>
</body>
</html>
"""


def render_search_map_html(
    results: Mapping[str, CaseBenchmarkResult],
    out_html_path: str | Path,
    title: str = "Stochastic Marine Drift — Shipwreck Search Atlas",
) -> Path:
    """Render one or more CaseBenchmarkResult objects to a standalone interactive Leaflet HTML map."""
    payload = {k: serialize_case_for_map(k, r) for k, r in results.items()}
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    safe_title = title.replace("<", "&lt;").replace(">", "&gt;")
    html = _HTML_TEMPLATE.replace("__PAGE_TITLE__", safe_title).replace("__CASES_JSON__", safe_json)

    out_path = Path(out_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
