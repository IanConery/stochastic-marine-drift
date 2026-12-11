"""Graph Attention Network (GAT) for colonial Caribbean convoy breakdown prediction."""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

from src.modules.extreme_event import TropicalCyclone
from src.utils.geo import (
    haversine_bearing_deg,
    haversine_distance_m,
    meters_to_lat_lon_offsets,
)


def load_convoy_network(
    geojson_path: str = "data/networks/caribbean_convoy_routes.geojson",
) -> Tuple[nx.DiGraph, Dict[str, int], List[Dict[str, Any]], Data]:
    """Load historical Caribbean convoy routes GeoJSON into NetworkX and PyTorch Geometric Data.

    Args:
        geojson_path: File path to caribbean_convoy_routes.geojson.

    Returns:
        Tuple of (DiGraph, node_to_idx, edge_records, pyg_data).
    """
    if not os.path.exists(geojson_path):
        raise FileNotFoundError(f"Convoy route network file not found at: {geojson_path}")

    with open(geojson_path, "r", encoding="utf-8") as f:
        geo_dict = json.load(f)

    graph = nx.DiGraph()
    node_to_idx: Dict[str, int] = {}
    node_coords: List[List[float]] = []
    idx = 0

    # 1. Parse Node Points
    for feat in geo_dict["features"]:
        if feat["geometry"]["type"] == "Point":
            props = feat["properties"]
            nid = props["node_id"]
            lon, lat = feat["geometry"]["coordinates"]
            graph.add_node(
                nid,
                name=props.get("name", nid),
                node_type=props.get("type", "waypoint"),
                lat=lat,
                lon=lon,
            )
            node_to_idx[nid] = idx
            node_coords.append([lat, lon])
            idx += 1

    # 2. Parse Edge LineStrings
    edge_records: List[Dict[str, Any]] = []
    edge_indices: List[List[int]] = []
    edge_attributes: List[List[float]] = []

    for feat in geo_dict["features"]:
        if feat["geometry"]["type"] == "LineString":
            props = feat["properties"]
            src_id = props["source"]
            dst_id = props["target"]

            if src_id in node_to_idx and dst_id in node_to_idx:
                src_idx = node_to_idx[src_id]
                dst_idx = node_to_idx[dst_id]

                dist = float(props.get("distance_nmi", 100.0))
                hazard = float(props.get("hazard_level", 0.3))
                curr_spd = float(props.get("prevailing_current_knots", 1.0))
                wind_head = float(props.get("prevailing_wind_heading_deg", 270.0))

                graph.add_edge(
                    src_id,
                    dst_id,
                    edge_id=props.get("edge_id", f"{src_id}_{dst_id}"),
                    name=props.get("name", f"{src_id} to {dst_id}"),
                    distance_nmi=dist,
                    hazard_level=hazard,
                    current_knots=curr_spd,
                    wind_heading_deg=wind_head,
                    coordinates=feat["geometry"]["coordinates"],
                )

                edge_records.append({
                    "edge_id": props.get("edge_id", f"{src_id}_{dst_id}"),
                    "name": props.get("name", f"{src_id} to {dst_id}"),
                    "source": src_id,
                    "target": dst_id,
                    "src_idx": src_idx,
                    "dst_idx": dst_idx,
                    "distance_nmi": dist,
                    "hazard_level": hazard,
                    "current_knots": curr_spd,
                    "wind_heading_deg": wind_head,
                    "coordinates": feat["geometry"]["coordinates"],
                })

                edge_indices.append([src_idx, dst_idx])
                # Edge attribute vector: [normalized distance, hazard, current speed, wind heading / 360]
                edge_attributes.append([dist / 1000.0, hazard, curr_spd / 4.0, wind_head / 360.0])

    edge_index_tensor = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    edge_attr_tensor = torch.tensor(edge_attributes, dtype=torch.float32)
    node_coords_tensor = torch.tensor(node_coords, dtype=torch.float32)

    # Base node feature: [lat / 90, lon / 180, is_port (1/0), is_choke_point (1/0)]
    node_features = []
    for _nid, d in graph.nodes(data=True):
        is_port = 1.0 if d.get("node_type") == "port" else 0.0
        is_choke = 1.0 if d.get("node_type") == "choke_point" else 0.0
        node_features.append([d["lat"] / 90.0, d["lon"] / 180.0, is_port, is_choke])
    x_tensor = torch.tensor(node_features, dtype=torch.float32)

    pyg_data = Data(x=x_tensor, edge_index=edge_index_tensor, edge_attr=edge_attr_tensor)
    pyg_data.node_coords = node_coords_tensor

    return graph, node_to_idx, edge_records, pyg_data


class ConvoyBreakdownGNN(nn.Module):
    """Graph Attention Network predicting fleet detachment risk and straggler scatter vectors."""

    def __init__(
        self,
        node_dim: int = 6,
        edge_dim: int = 5,
        hidden_dim: int = 32,
    ) -> None:
        """Initialize GNN layers.

        Args:
            node_dim: Node feature dimension [lat, lon, wind_spd, wave_hs, dist_cyclone, fleet_density].
            edge_dim: Edge feature dimension [dist, baseline_hazard, current_spd, headwind_component, storm_intensity].
            hidden_dim: Hidden dimension size for graph attention layers.
        """
        super().__init__()
        self.conv1 = GATConv(node_dim, hidden_dim, edge_dim=edge_dim)
        self.conv2 = GATConv(hidden_dim, hidden_dim, edge_dim=edge_dim)

        # Edge head: predicts probability P(detachment in [0, 1]) for each corridor
        self.detachment_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        # Scatter head: predicts straggler scatter drift offset [u_scatter, v_scatter] in m/s
        self.scatter_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
            nn.Tanh(),  # Bounded scatter velocity (-3.0 to +3.0 m/s)
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through graph attention network.

        Args:
            x: Node features tensor of shape (num_nodes, node_dim).
            edge_index: Graph connectivity tensor of shape (2, num_edges).
            edge_attr: Edge features tensor of shape (num_edges, edge_dim).

        Returns:
            Tuple of:
                - detachment_probabilities: Tensor of shape (num_edges, 1).
                - scatter_vectors: Tensor of shape (num_edges, 2) in m/s.
        """
        h = torch.relu(self.conv1(x, edge_index, edge_attr=edge_attr))
        h = self.conv2(h, edge_index, edge_attr=edge_attr)

        src_indices = edge_index[0]
        dst_indices = edge_index[1]

        # Concatenate source node, target node, and edge features
        edge_embeddings = torch.cat([h[src_indices], h[dst_indices], edge_attr], dim=-1)

        p_detachment = self.detachment_head(edge_embeddings)
        scatter_vecs = self.scatter_head(edge_embeddings) * 3.0  # Scale tanh to 3 m/s

        return p_detachment, scatter_vecs


class ConvoyCohesionEvaluator:
    """Evaluates fleet coordination, straggler separation, and scatter drift under storm forcing."""

    def __init__(
        self,
        geojson_path: str = "data/networks/caribbean_convoy_routes.geojson",
        model: Optional[ConvoyBreakdownGNN] = None,
        weights_path: Optional[str] = "data/processed/convoy_gnn.pt",
        wrecks_csv: str = "data/processed/multi_source_shipwrecks.csv",
    ) -> None:
        """Initialize convoy evaluator with network graph, empirical corridor risk, and GNN model."""
        from src.modules.data_loaders import resolve_data_path

        resolved_geojson = str(resolve_data_path(geojson_path)) if not os.path.exists(geojson_path) else geojson_path
        self.graph, self.node_to_idx, self.edge_records, self.base_data = load_convoy_network(resolved_geojson)
        self.idx_to_node = {idx: nid for nid, idx in self.node_to_idx.items()}
        emp_tensor = _compute_empirical_corridor_wreck_risk_from_edges(self.edge_records, wrecks_csv=wrecks_csv)
        self.empirical_corridor_risk = emp_tensor.squeeze(-1).numpy()
        self.has_empirical_risk = bool(float(emp_tensor.max().item()) > 0.0)

        if model is not None:
            self.model = model
        else:
            self.model = ConvoyBreakdownGNN(node_dim=6, edge_dim=5, hidden_dim=32)
            if weights_path:
                resolved_weights = (
                    weights_path if os.path.exists(weights_path) else str(resolve_data_path(weights_path))
                )
                if os.path.exists(resolved_weights):
                    state_dict = torch.load(resolved_weights, map_location="cpu", weights_only=True)
                    self.model.load_state_dict(state_dict)
            self.model.eval()

    def build_dynamic_features(
        self,
        cyclone: Optional[TropicalCyclone] = None,
        fleet_positions: Optional[Dict[str, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct dynamic node and edge feature tensors incorporating storm wind fields and fleet density."""
        num_nodes = len(self.node_to_idx)
        num_edges = len(self.edge_records)

        node_feats = np.zeros((num_nodes, 6), dtype=np.float32)
        edge_feats = np.zeros((num_edges, 5), dtype=np.float32)

        fleet_pos = fleet_positions or {}

        for nid, idx in self.node_to_idx.items():
            n_data = self.graph.nodes[nid]
            lat, lon = n_data["lat"], n_data["lon"]

            if cyclone is not None:
                dist_km = haversine_distance_m(lat, lon, cyclone.eye_lat, cyclone.eye_lon) / 1000.0
                u_w, v_w, _ = cyclone.evaluate_at_point(lat, lon)
                wind_spd = math.hypot(u_w, v_w)
                wave_hs = min(12.0, 0.22 * (wind_spd**1.2))
            else:
                dist_km = 1000.0
                wind_spd = 10.0
                wave_hs = 2.0

            vessel_count = float(fleet_pos.get(nid, 0))

            node_feats[idx] = [
                lat / 90.0,
                lon / 180.0,
                min(2.0, wind_spd / 25.0),
                min(2.0, wave_hs / 6.0),
                min(2.0, dist_km / 500.0),
                min(2.0, vessel_count / 10.0),
            ]

        for e_idx, e_rec in enumerate(self.edge_records):
            src_nid = e_rec["source"]
            dst_nid = e_rec["target"]
            src_data = self.graph.nodes[src_nid]
            dst_data = self.graph.nodes[dst_nid]

            bearing_deg = haversine_bearing_deg(
                src_data["lat"], src_data["lon"], dst_data["lat"], dst_data["lon"]
            )

            dist_nmi = e_rec["distance_nmi"]
            raw_hazard = float(e_rec["hazard_level"])
            if self.has_empirical_risk:
                emp_h = float(self.empirical_corridor_risk[e_idx])
                hazard = 0.65 * raw_hazard + 0.35 * emp_h
            else:
                hazard = raw_hazard
            curr_spd = e_rec["current_knots"]

            if cyclone is not None:
                mid_lon, mid_lat = _polyline_midpoint(e_rec["coordinates"])
                u_w, v_w, _ = cyclone.evaluate_at_point(mid_lat, mid_lon)
                wind_spd_mid = math.hypot(u_w, v_w)
                wind_bearing = (math.degrees(math.atan2(u_w, v_w)) + 360.0) % 360.0
                # Headwind opposition: wind_bearing is direction wind blows TO, bearing_deg is route direction TO.
                # Opposing headwind (angle_diff == 180 deg) -> +1.0; tailwind (0 deg) -> -1.0.
                angle_diff_rad = math.radians(abs((wind_bearing - bearing_deg + 180.0) % 360.0 - 180.0))
                headwind_component = -math.cos(angle_diff_rad)
                dist_mid_cyclone = haversine_distance_m(mid_lat, mid_lon, cyclone.eye_lat, cyclone.eye_lon) / 1000.0
                prox_factor = max(0.0, 1.0 - (dist_mid_cyclone / 450.0))
                wind_factor = min(1.5, (wind_spd_mid / 35.0) ** 1.3)
                storm_intensity = (
                    0.45 * prox_factor + 0.55 * wind_factor
                    if dist_mid_cyclone <= 600.0
                    else 0.25 * wind_factor
                )
            else:
                headwind_component = 0.0
                storm_intensity = 0.0

            edge_feats[e_idx] = [
                dist_nmi / 1000.0,
                hazard,
                curr_spd / 4.0,
                headwind_component,
                storm_intensity,
            ]

        return torch.tensor(node_feats, dtype=torch.float32), torch.tensor(edge_feats, dtype=torch.float32)

    def evaluate_fleet_convoy(
        self,
        route_corridor_ids: List[str],
        fleet_size: int = 15,
        cyclone: Optional[TropicalCyclone] = None,
    ) -> Dict[str, Any]:
        """Evaluate fleet cohesion and predict straggler detachments along a convoy route.

        Args:
            route_corridor_ids: Ordered list of edge_ids traversed by the convoy.
            fleet_size: Total number of vessels sailing in convoy formation.
            cyclone: Optional TropicalCyclone active in the Caribbean basin.

        Returns:
            Dictionary containing edge evaluations, expected straggler counts, and scatter vectors.
        """
        self.model.eval()

        # Place fleet along the route corridors
        edge_by_id = {rec["edge_id"]: (idx, rec) for idx, rec in enumerate(self.edge_records)}
        fleet_positions: Dict[str, int] = {}
        num_route_edges = max(1, len(route_corridor_ids))
        for eid in route_corridor_ids:
            if eid in edge_by_id:
                _, rec = edge_by_id[eid]
                fleet_positions[rec["source"]] = fleet_positions.get(rec["source"], 0) + max(
                    1, round(fleet_size / num_route_edges)
                )

        x, edge_attr = self.build_dynamic_features(cyclone=cyclone, fleet_positions=fleet_positions)

        with torch.no_grad():
            p_detach, scatter_vecs = self.model(x, self.base_data.edge_index, edge_attr)

        edge_evaluations: List[Dict[str, Any]] = []
        remaining_vessels = float(fleet_size)
        total_stragglers = 0.0

        for eid in route_corridor_ids:
            if eid not in edge_by_id:
                continue
            e_idx, rec = edge_by_id[eid]
            prob = float(p_detach[e_idx, 0].item())
            scatter_u = float(scatter_vecs[e_idx, 0].item())
            scatter_v = float(scatter_vecs[e_idx, 1].item())

            scatter_spd_knots = math.hypot(scatter_u, scatter_v) * 1.94384
            scatter_bearing = (math.degrees(math.atan2(scatter_u, scatter_v)) + 360.0) % 360.0

            assigned = round(remaining_vessels, 2)
            expected_stragglers = round(remaining_vessels * prob, 2)
            remaining_vessels = max(0.0, remaining_vessels - expected_stragglers)
            total_stragglers += expected_stragglers

            edge_evaluations.append({
                "edge_id": eid,
                "name": rec.get("name", eid),
                "source": rec["source"],
                "target": rec["target"],
                "detachment_probability": round(prob, 4),
                "assigned_vessels": assigned,
                "expected_stragglers": expected_stragglers,
                "scatter_vector_m_s": [round(scatter_u, 3), round(scatter_v, 3)],
                "scatter_speed_knots": round(scatter_spd_knots, 2),
                "scatter_bearing_deg": round(scatter_bearing, 1),
            })

        return {
            "fleet_size": fleet_size,
            "total_route_edges": len(route_corridor_ids),
            "total_expected_stragglers": round(total_stragglers, 1),
            "cohesion_retention_rate": round(max(0.0, 1.0 - (total_stragglers / max(1, fleet_size))), 3),
            "edge_evaluations": edge_evaluations,
            "high_risk_breakdown_edges": [
                e["edge_id"] for e in edge_evaluations if e["detachment_probability"] >= 0.50
            ],
        }

    def to_geojson(
        self, evaluation_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Export convoy breakdown evaluation as a GeoJSON FeatureCollection."""
        features: List[Dict[str, Any]] = []
        eval_dict = {e["edge_id"]: e for e in evaluation_result["edge_evaluations"]}

        for rec in self.edge_records:
            eid = rec["edge_id"]
            if eid in eval_dict:
                ed = eval_dict[eid]
                coords = rec["coordinates"]

                # 1. Convoy Corridor LineString
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": coords,
                    },
                    "properties": {
                        "edge_id": eid,
                        "name": ed["name"],
                        "detachment_probability": ed["detachment_probability"],
                        "expected_stragglers": ed["expected_stragglers"],
                        "scatter_speed_knots": ed["scatter_speed_knots"],
                    },
                })

                # 2. Predicted Straggler Scatter Point (at true corridor geometric midpoint)
                base_lon, base_lat = _polyline_midpoint(coords)
                su, sv = ed["scatter_vector_m_s"]
                dlat, dlon = meters_to_lat_lon_offsets(su * 3600.0, sv * 3600.0, base_lat)

                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(base_lon + dlon, 6), round(base_lat + dlat, 6)],
                    },
                    "properties": {
                        "feature_type": "straggler_scatter_projection",
                        "parent_edge": eid,
                        "expected_stragglers": ed["expected_stragglers"],
                        "scatter_bearing_deg": ed["scatter_bearing_deg"],
                    },
                })

        return {"type": "FeatureCollection", "features": features}


def _polyline_midpoint(coords: List[List[float]]) -> Tuple[float, float]:
    """Compute true geometric midpoint (lon, lat) along a LineString (handles 2-vertex edges accurately)."""
    if not coords:
        return (0.0, 0.0)
    if len(coords) == 1:
        return (float(coords[0][0]), float(coords[0][1]))
    seg_lens = [
        math.hypot(float(coords[i + 1][0]) - float(coords[i][0]), float(coords[i + 1][1]) - float(coords[i][1]))
        for i in range(len(coords) - 1)
    ]
    total_len = sum(seg_lens)
    if total_len <= 1e-12:
        return (float(coords[0][0]), float(coords[0][1]))
    half = 0.5 * total_len
    acc = 0.0
    for i, slen in enumerate(seg_lens):
        if acc + slen >= half and slen > 0.0:
            frac = (half - acc) / slen
            lon_m = float(coords[i][0]) + frac * (float(coords[i + 1][0]) - float(coords[i][0]))
            lat_m = float(coords[i][1]) + frac * (float(coords[i + 1][1]) - float(coords[i][1]))
            return (lon_m, lat_m)
        acc += slen
    return (float(coords[-1][0]), float(coords[-1][1]))


def sample_ibtracs_storm_scenes(
    ibtracs_path: str = "data/raw/environmental/ibtracs.NA.list.v04r01.csv",
    n_train: int = 18,
    n_val: int = 6,
    seed: int = 42,
) -> Tuple[List[Optional[TropicalCyclone]], List[Optional[TropicalCyclone]]]:
    """Sample diverse real NOAA IBTrACS hurricane snapshots split strictly by season (train <= 2010, val > 2010).

    Falls back gracefully to representative historical hurricane scenes if the local IBTrACS CSV
    is absent (e.g., lightweight CI environments).
    """
    from pathlib import Path
    from src.modules.data_loaders import ibtracs_row_to_cyclone, load_ibtracs_tracks

    path = Path(ibtracs_path)
    if path.exists():
        tracks = load_ibtracs_tracks(path)
        # Filter to hurricane-strength track points (>= 64 kt) inside the core Caribbean / Straits routes
        strong = tracks[
            (tracks["wind_kt"].fillna(0.0) >= 64.0)
            & (tracks["lat"].between(11.0, 31.0))
            & (tracks["lon"].between(-95.0, -60.0))
        ]
        # Take peak point per unique storm SID to maximize geographic & synoptic diversity
        peaks = strong.sort_values("wind_kt", ascending=False).drop_duplicates(subset=["sid"])
        train_pool = peaks[(peaks["season"] >= 1950) & (peaks["season"] <= 2010)]
        val_pool = peaks[peaks["season"] > 2010]

        if len(train_pool) >= 4 and len(val_pool) >= 2:
            tr_sample = train_pool.sample(n=min(n_train, len(train_pool)), random_state=seed)
            va_sample = val_pool.sample(n=min(n_val, len(val_pool)), random_state=seed + 1)
            train_cycs: List[Optional[TropicalCyclone]] = [ibtracs_row_to_cyclone(r) for _, r in tr_sample.iterrows()] + [None]
            val_cycs: List[Optional[TropicalCyclone]] = [ibtracs_row_to_cyclone(r) for _, r in va_sample.iterrows()]
            return train_cycs, val_cycs

    # Fallback scenes if IBTrACS CSV is not downloaded
    fallback_train: List[Optional[TropicalCyclone]] = [
        TropicalCyclone("Atocha_1622", 1622, 24.5, -82.0, 55.0, 940.0, 45.0),
        TropicalCyclone("Plate_Fleet_1715", 1715, 27.5, -80.0, 50.0, 948.0, 50.0),
        TropicalCyclone("San_Narciso_1867", 1867, 18.4, -64.8, 51.4, 952.0, 32.0),
        None,
    ]
    fallback_val: List[Optional[TropicalCyclone]] = [
        TropicalCyclone("Joaquin_2015", 2015, 23.3, -73.5, 58.1, 945.0, 28.0),
        None,
    ]
    return fallback_train, fallback_val


def _compute_empirical_corridor_wreck_risk_from_edges(
    edge_records: List[Dict[str, Any]],
    wrecks_csv: str = "data/processed/multi_source_shipwrecks.csv",
    radius_km: float = 65.0,
) -> torch.Tensor:
    """Compute normalized empirical historical shipwreck density along each route corridor (0..1) from train split."""
    from pathlib import Path
    import pandas as pd
    from src.modules.data_loaders import resolve_data_path

    n_edges = len(edge_records)
    path = Path(wrecks_csv)
    if not path.exists():
        path = resolve_data_path(wrecks_csv)
    if not path.exists():
        return torch.zeros((n_edges, 1), dtype=torch.float32)

    raw_df = pd.read_csv(path)
    if "partition" in raw_df.columns:
        df = raw_df[raw_df["partition"] == "train"][["wreck_lat", "wreck_lon"]]
    else:
        df = raw_df[["wreck_lat", "wreck_lon"]]
    w_lats = df["wreck_lat"].to_numpy(dtype=np.float64)
    w_lons = df["wreck_lon"].to_numpy(dtype=np.float64)

    counts = np.zeros(n_edges, dtype=np.float64)
    for i, rec in enumerate(edge_records):
        mid_lon, mid_lat = _polyline_midpoint(rec["coordinates"])
        mask = (np.abs(w_lats - mid_lat) <= 1.0) & (np.abs(w_lons - mid_lon) <= 1.0)
        cand_la = w_lats[mask]
        cand_lo = w_lons[mask]
        c = 0
        for la, lo in zip(cand_la, cand_lo, strict=True):
            if haversine_distance_m(mid_lat, mid_lon, float(la), float(lo)) <= radius_km * 1000.0:
                c += 1
        counts[i] = math.log1p(c)

    max_c = float(counts.max())
    if max_c > 0.0:
        counts /= max_c
    return torch.tensor(counts, dtype=torch.float32).unsqueeze(-1)


def _compute_empirical_corridor_wreck_risk(
    evaluator: ConvoyCohesionEvaluator,
    wrecks_csv: str = "data/processed/multi_source_shipwrecks.csv",
    radius_km: float = 65.0,
) -> torch.Tensor:
    """Compute normalized empirical historical shipwreck density along each route corridor (0..1)."""
    return _compute_empirical_corridor_wreck_risk_from_edges(
        evaluator.edge_records, wrecks_csv=wrecks_csv, radius_km=radius_km
    )


def _sample_scene_fleet_positions(
    evaluator: ConvoyCohesionEvaluator,
    scene_idx: int,
) -> Dict[str, int]:
    """Generate deterministic non-zero colonial convoy distributions across active ports and chokepoints."""
    rng = np.random.default_rng(100 + scene_idx)
    positions: Dict[str, int] = {}
    for nid in evaluator.node_to_idx:
        ntype = evaluator.graph.nodes[nid].get("node_type", "waypoint")
        if ntype in ("port", "choke_point"):
            positions[nid] = int(rng.integers(2, 12))
        elif rng.random() < 0.4:
            positions[nid] = int(rng.integers(1, 7))
    return positions


def _compute_edge_physical_targets(
    evaluator: ConvoyCohesionEvaluator,
    x: torch.Tensor,
    edge_attr: torch.Tensor,
    cyclone: Optional[TropicalCyclone],
    empirical_wreck_risk: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute physically grounded detachment probabilities and local cyclone-aligned scatter vectors."""
    # Note: edge_attr[:, 1:2] already blends GeoJSON hazard (0.65) and training empirical wreck risk (0.35)
    blended_hazard = edge_attr[:, 1:2]
    headwind = torch.clamp(edge_attr[:, 3:4], min=0.0)
    storm_int = edge_attr[:, 4:5]
    src_indices = evaluator.base_data.edge_index[0]
    fleet_crowding = torch.clamp(x[src_indices, 5:6], 0.0, 2.0)

    target_p = torch.clamp(
        blended_hazard * 0.42 + storm_int * 0.42 + headwind * 0.22 + fleet_crowding * 0.04,
        0.0,
        0.95,
    )

    # Align scatter vector with actual local storm wind vector at corridor midpoint
    scatter_rows = []
    for rec in evaluator.edge_records:
        if cyclone is not None:
            mid_lon, mid_lat = _polyline_midpoint(rec["coordinates"])
            uc, vc, _ = cyclone.evaluate_at_point(mid_lat, mid_lon)
            su = max(-2.8, min(2.8, 0.035 * uc))
            sv = max(-2.8, min(2.8, 0.035 * vc))
            scatter_rows.append([su, sv])
        else:
            scatter_rows.append([0.0, 0.0])
    target_scatter = torch.tensor(scatter_rows, dtype=torch.float32)
    return target_p, target_scatter


def train_convoy_gnn(
    evaluator: ConvoyCohesionEvaluator,
    epochs: int = 40,
    lr: float = 0.01,
    save_path: str = "data/processed/convoy_gnn.pt",
    ibtracs_path: str = "data/raw/environmental/ibtracs.NA.list.v04r01.csv",
    wrecks_csv: str = "data/processed/multi_source_shipwrecks.csv",
) -> List[float]:
    """Train ConvoyBreakdownGNN on real NOAA IBTrACS hurricane crossings + empirical corridor wreck density.

    Trains strictly on historical IBTrACS seasons <= 2010 and evaluates out-of-sample validation loss
    on unseen post-2010 IBTrACS storms (stored on `evaluator.last_val_loss`).
    """
    model = evaluator.model
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_cyclones, val_cyclones = sample_ibtracs_storm_scenes(ibtracs_path=ibtracs_path)
    emp_risk = _compute_empirical_corridor_wreck_risk(evaluator, wrecks_csv=wrecks_csv)
    evaluator.empirical_corridor_risk = emp_risk.squeeze(-1).numpy()
    evaluator.has_empirical_risk = bool(float(emp_risk.max().item()) > 0.0)

    # Precompute dynamic graph tensors per storm scene with varied non-zero fleet densities
    train_scenes = []
    for s_idx, cyc in enumerate(train_cyclones):
        fleet_pos = _sample_scene_fleet_positions(evaluator, scene_idx=s_idx)
        x, edge_attr = evaluator.build_dynamic_features(cyclone=cyc, fleet_positions=fleet_pos)
        tp, ts = _compute_edge_physical_targets(evaluator, x, edge_attr, cyc, emp_risk)
        train_scenes.append((x, edge_attr, tp, ts))

    val_scenes = []
    for s_idx, cyc in enumerate(val_cyclones):
        fleet_pos = _sample_scene_fleet_positions(evaluator, scene_idx=500 + s_idx)
        x, edge_attr = evaluator.build_dynamic_features(cyclone=cyc, fleet_positions=fleet_pos)
        tp, ts = _compute_edge_physical_targets(evaluator, x, edge_attr, cyc, emp_risk)
        val_scenes.append((x, edge_attr, tp, ts))

    loss_history: List[float] = []
    for _epoch in range(epochs):
        epoch_loss = 0.0
        for x, edge_attr, target_p, target_scatter in train_scenes:
            optimizer.zero_grad()
            p_detach, scatter_vecs = model(x, evaluator.base_data.edge_index, edge_attr)
            loss = loss_fn(p_detach, target_p) + 0.5 * loss_fn(scatter_vecs, target_scatter)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        loss_history.append(epoch_loss / max(1, len(train_scenes)))

    # Out-of-sample validation loss on held-out post-2010 IBTrACS storm seasons
    model.eval()
    val_total = 0.0
    with torch.no_grad():
        for x, edge_attr, target_p, target_scatter in val_scenes:
            p_detach, scatter_vecs = model(x, evaluator.base_data.edge_index, edge_attr)
            val_loss = loss_fn(p_detach, target_p) + 0.5 * loss_fn(scatter_vecs, target_scatter)
            val_total += float(val_loss.item())
    evaluator.last_val_loss = val_total / max(1, len(val_scenes))
    evaluator.last_train_scenes = len(train_scenes)
    evaluator.last_val_scenes = len(val_scenes)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    return loss_history
