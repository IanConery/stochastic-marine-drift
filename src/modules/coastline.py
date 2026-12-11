"""Vector coastline & island landmass blocking backed by Natural Earth 10m polygons and Shapely STRtree.

Provides microsecond point-in-land and trajectory segment-land intersection tests so narrow
cays, barrier islands, and peninsulas never blur into coarse gridded bathymetry cells during
forward drift or reverse backtracking.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from shapely import prepare
from shapely.geometry import LineString, Point, box, mapping, shape
from shapely.strtree import STRtree

from src.modules.data_loaders import resolve_data_path

DEFAULT_COASTLINE_PATH = "data/raw/environmental/caribbean_coastline_10m.geojson"
CARIBBEAN_CLIP_BOUNDS = (-99.0, 8.0, -54.0, 36.0)  # (min_lon, min_lat, max_lon, max_lat)


def export_caribbean_coastline_geojson(
    out_path: str | Path = DEFAULT_COASTLINE_PATH,
    bounds: Tuple[float, float, float, float] = CARIBBEAN_CLIP_BOUNDS,
) -> Path:
    """Clip Natural Earth 10m physical land polygons to the Caribbean/W-Atlantic study box."""
    import cartopy.io.shapereader as shpreader

    shp_path = shpreader.natural_earth(resolution="10m", category="physical", name="land")
    reader = shpreader.Reader(shp_path)
    clip_poly = box(*bounds)

    features = []
    for geom in reader.geometries():
        if not geom.intersects(clip_poly):
            continue
        clipped = geom.intersection(clip_poly)
        if clipped.is_empty:
            continue
        # Flatten MultiPolygons into individual island/continent polygons for tight STRtree envelopes
        parts = list(clipped.geoms) if hasattr(clipped, "geoms") else [clipped]
        for idx, poly in enumerate(parts):
            if poly.is_empty or poly.area <= 0.0:
                continue
            features.append({
                "type": "Feature",
                "properties": {"source": "natural_earth_10m_land", "part_idx": idx},
                "geometry": mapping(poly),
            })

    dest = resolve_data_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )
    return dest


class CoastlineMask:
    """Fast spatial-indexed vector coastline mask for marine drift & backtracking."""

    def __init__(self, polygons: List[object], source_label: str = "natural_earth_10m") -> None:
        self.polygons = list(polygons)
        self.source_label = source_label
        if self.polygons:
            prepare(self.polygons)
            min_xs, min_ys, max_xs, max_ys = zip(*(p.bounds for p in self.polygons), strict=True)
            self._bounds: Optional[Tuple[float, float, float, float]] = (
                float(min(min_xs)),
                float(min(min_ys)),
                float(max(max_xs)),
                float(max(max_ys)),
            )
        else:
            self._bounds = None
        self._tree = STRtree(self.polygons) if self.polygons else None

    @classmethod
    def from_geojson(cls, path: str | Path = DEFAULT_COASTLINE_PATH) -> "CoastlineMask":
        resolved = resolve_data_path(path)
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        polys = []
        for feat in raw.get("features", []):
            g = shape(feat["geometry"])
            if hasattr(g, "geoms"):
                polys.extend(list(g.geoms))
            else:
                polys.append(g)
        return cls(polys, source_label=resolved.name)

    def _in_envelope(self, min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> bool:
        if self._bounds is None:
            return False
        b_min_lon, b_min_lat, b_max_lon, b_max_lat = self._bounds
        return not (max_lon < b_min_lon or min_lon > b_max_lon or max_lat < b_min_lat or min_lat > b_max_lat)

    def is_land(self, lat: float, lon: float) -> bool:
        """Return True if (lat, lon) lies inside or on the boundary of a vector land polygon."""
        if self._tree is None:
            return False
        la, lo = float(lat), float(lon)
        if not self._in_envelope(lo, la, lo, la):
            return False
        pt = Point(lo, la)
        cand_idx = self._tree.query(pt, predicate="intersects")
        return len(cand_idx) > 0

    def segment_crosses_land(
        self, lat0: float, lon0: float, lat1: float, lon1: float
    ) -> bool:
        """Return True if the segment (lat0, lon0) -> (lat1, lon1) intersects any landmass."""
        if self._tree is None:
            return False
        la0, lo0, la1, lo1 = float(lat0), float(lon0), float(lat1), float(lon1)
        if not self._in_envelope(min(lo0, lo1), min(la0, la1), max(lo0, lo1), max(la0, la1)):
            return False
        seg = LineString([(lo0, la0), (lo1, la1)])
        cand_idx = self._tree.query(seg, predicate="intersects")
        return len(cand_idx) > 0

    def segment_land_intersection_point(
        self, lat0: float, lon0: float, lat1: float, lon1: float
    ) -> Optional[Tuple[float, float]]:
        """Return the earliest shoreline (lat, lon) where segment (lat0, lon0) -> (lat1, lon1) hits land."""
        if self._tree is None:
            return None
        la0, lo0, la1, lo1 = float(lat0), float(lon0), float(lat1), float(lon1)
        if not self._in_envelope(min(lo0, lo1), min(la0, la1), max(lo0, lo1), max(la0, la1)):
            return None
        seg = LineString([(lo0, la0), (lo1, la1)])
        cand_idx = self._tree.query(seg, predicate="intersects")
        if len(cand_idx) == 0:
            return None
        origin = Point(lo0, la0)
        best_dist = float("inf")
        best_pt: Optional[Tuple[float, float]] = None
        for idx in cand_idx:
            inter = seg.intersection(self.polygons[int(idx)])
            if inter.is_empty:
                continue
            geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
            for g in geoms:
                coords = list(g.coords) if hasattr(g, "coords") else (
                    list(g.exterior.coords) if hasattr(g, "exterior") else []
                )
                for cx, cy in coords:
                    d = origin.distance(Point(cx, cy))
                    if d < best_dist:
                        best_dist = d
                        best_pt = (float(cy), float(cx))
        return best_pt if best_pt is not None else (la1, lo1)


_COASTLINE_CACHE: Dict[str, CoastlineMask] = {}


def get_cached_coastline_mask(
    path: str | Path = DEFAULT_COASTLINE_PATH,
) -> Optional[CoastlineMask]:
    """Load and cache the Caribbean 10m vector coastline mask if present on disk."""
    resolved = resolve_data_path(path)
    key = str(resolved.resolve())
    if key in _COASTLINE_CACHE:
        return _COASTLINE_CACHE[key]
    if not resolved.exists():
        return None
    mask = CoastlineMask.from_geojson(resolved)
    _COASTLINE_CACHE[key] = mask
    return mask
