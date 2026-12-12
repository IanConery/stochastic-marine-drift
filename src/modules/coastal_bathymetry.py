"""High-resolution 3-arc-second (~90 m) NOAA Coastal Relief Model (CRM) composite bathymetry."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.modules.collision import BathymetricGrid
from src.modules.data_loaders import resolve_data_path
from src.modules.reef_crests import ReefCrestMask, load_reef_crest_mask

DEFAULT_CRM_TILES_PATH = "data/raw/environmental/coastal_crm_3s_tiles.npz"


@dataclass(frozen=True)
class CoastalReliefTile:
    """Regional 3-arc-second (~90 m) coastal/reef bathymetric tile sliced from NOAA NCEI CRM."""

    tile_id: str
    volume: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    grid: BathymetricGrid

    @property
    def cell_size_deg(self) -> float:
        """Approximate grid spacing in degrees (e.g. ~0.000278 for 1/3s CUDEM, ~0.000833 for 3s CRM)."""
        return float(self.grid.lats[1] - self.grid.lats[0])

    @property
    def resolution_tag(self) -> str:
        """Return `'noaa_cudem_10m'` for <= 0.00045 deg (~10 m) tiles, else `'noaa_crm_3s'` (~90 m)."""
        return "noaa_cudem_10m" if self.cell_size_deg <= 0.00045 else "noaa_crm_3s"

    def contains(self, lat: float, lon: float, margin_deg: float = 0.0) -> bool:
        """Return True if (lat, lon) lies inside this tile's bounding box (shrunk by margin_deg)."""
        return (
            (self.lat_min + margin_deg) <= lat <= (self.lat_max - margin_deg)
            and (self.lon_min + margin_deg) <= lon <= (self.lon_max - margin_deg)
        )

    def edge_blend_weight(self, lat: float, lon: float, collar_deg: float = 0.015) -> float:
        """Return smooth [0, 1] interior weight (1.0 inside core, tapering across collar_deg at tile boundary)."""
        if not self.contains(lat, lon, margin_deg=0.0):
            return 0.0
        if collar_deg <= 0.0:
            return 1.0
        d_edge = min(
            lat - self.lat_min,
            self.lat_max - lat,
            lon - self.lon_min,
            self.lon_max - lon,
        )
        if d_edge >= collar_deg:
            return 1.0
        return max(0.0, min(1.0, d_edge / collar_deg))


class CompositeBathymetricGrid(BathymetricGrid):
    """Multi-resolution bathymetric grid fusing ~10 m CUDEM, ~90 m CRM, coral reef crests, and 30s ETOPO 2022."""

    def __init__(
        self,
        base_grid: BathymetricGrid,
        coastal_tiles: Tuple[CoastalReliefTile, ...] = (),
        collar_deg: float = 0.015,
        reef_mask: Optional[ReefCrestMask] = None,
    ) -> None:
        super().__init__(
            lats=base_grid.lats,
            lons=base_grid.lons,
            depth_matrix_m=base_grid.depth_matrix_m,
        )
        # Order finest-resolution tiles (~10 m CUDEM) ahead of ~90 m CRM tiles
        self.coastal_tiles: Tuple[CoastalReliefTile, ...] = tuple(
            sorted(coastal_tiles, key=lambda t: t.cell_size_deg)
        )
        self.collar_deg: float = collar_deg
        self.reef_mask: Optional[ReefCrestMask] = reef_mask

    @property
    def tile_ids(self) -> Tuple[str, ...]:
        """Return IDs of attached coastal DEM tiles (ordered finest resolution first)."""
        return tuple(t.tile_id for t in self.coastal_tiles)

    def matching_tile(self, lat: float, lon: float) -> Optional[CoastalReliefTile]:
        """Return the finest-resolution coastal tile covering (lat, lon), or None."""
        for tile in self.coastal_tiles:
            col = min(self.collar_deg, 0.15 * min(tile.lat_max - tile.lat_min, tile.lon_max - tile.lon_min))
            if tile.edge_blend_weight(lat, lon, collar_deg=col) > 0.0:
                return tile
        return None

    def matching_tile_id(self, lat: float, lon: float) -> Optional[str]:
        """Return the ID of the finest-resolution coastal tile covering (lat, lon), or None."""
        t = self.matching_tile(lat, lon)
        return t.tile_id if t is not None else None

    def sample_depth_bilinear(self, lat: float, lon: float) -> float:
        """Query ~10 m CUDEM -> ~90 m CRM -> 30s ETOPO 2022, clamped against mapped coral reef crests."""
        depth_val: Optional[float] = None
        for tile in self.coastal_tiles:
            if tile.contains(lat, lon):
                col = min(self.collar_deg, 0.15 * min(tile.lat_max - tile.lat_min, tile.lon_max - tile.lon_min))
                w = tile.edge_blend_weight(lat, lon, collar_deg=col)
                if w > 0.0:
                    fine_d = tile.grid.sample_depth_bilinear(lat, lon)
                    if w >= 0.999:
                        depth_val = fine_d
                    else:
                        coarse_d = super().sample_depth_bilinear(lat, lon)
                        depth_val = float(w * fine_d + (1.0 - w) * coarse_d)
                    break

        if depth_val is None:
            depth_val = super().sample_depth_bilinear(lat, lon)

        if self.reef_mask is not None and 0.4 < depth_val <= 35.0:
            reef_d = self.reef_mask.least_depth_at_point(lat, lon)
            if reef_d is not None and reef_d < depth_val:
                depth_val = float(reef_d)
        return depth_val


def load_coastal_crm_tiles(tiles_path: str | Path = DEFAULT_CRM_TILES_PATH) -> Tuple[CoastalReliefTile, ...]:
    """Load cached 3-arc-second (~90 m) NOAA CRM coastal tiles from a compressed `.npz` archive."""
    resolved = resolve_data_path(tiles_path)
    if not resolved.exists():
        return ()
    data = np.load(resolved, allow_pickle=False)
    raw_ids = [str(x) for x in data["tile_ids"].tolist()]
    tiles: List[CoastalReliefTile] = []
    for tid in raw_ids:
        vol = str(data[f"{tid}__volume"].item())
        lats = np.asarray(data[f"{tid}__lats"], dtype=np.float64)
        lons = np.asarray(data[f"{tid}__lons"], dtype=np.float64)
        depths = np.asarray(data[f"{tid}__depth_m"], dtype=np.float32)
        grid = BathymetricGrid(lats=lats, lons=lons, depth_matrix_m=depths)
        tiles.append(
            CoastalReliefTile(
                tile_id=tid,
                volume=vol,
                lat_min=float(lats[0]),
                lat_max=float(lats[-1]),
                lon_min=float(lons[0]),
                lon_max=float(lons[-1]),
                grid=grid,
            )
        )
    return tuple(tiles)


def attach_coastal_crm_tiles(
    base_grid: BathymetricGrid,
    tiles_path: str | Path = DEFAULT_CRM_TILES_PATH,
) -> BathymetricGrid:
    """Wrap a base ETOPO BathymetricGrid with ~10 m CUDEM / ~90 m CRM tiles and coral reef crests."""
    if isinstance(base_grid, CompositeBathymetricGrid):
        return base_grid
    tiles = load_coastal_crm_tiles(tiles_path)
    reef_mask = load_reef_crest_mask()
    if not tiles and reef_mask is None:
        return base_grid
    return CompositeBathymetricGrid(base_grid=base_grid, coastal_tiles=tiles, reef_mask=reef_mask)


def save_coastal_crm_tiles(
    tiles: List[Dict[str, object]],
    out_path: str | Path = DEFAULT_CRM_TILES_PATH,
) -> Path:
    """Serialize sliced 3-arc-second NOAA CRM tiles to a compact compressed `.npz` archive."""
    dest = resolve_data_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {
        "tile_ids": np.array([str(t["tile_id"]) for t in tiles]),
    }
    for t in tiles:
        tid = str(t["tile_id"])
        arrays[f"{tid}__volume"] = np.array(str(t["volume"]))
        arrays[f"{tid}__lats"] = np.asarray(t["lats"], dtype=np.float32)
        arrays[f"{tid}__lons"] = np.asarray(t["lons"], dtype=np.float32)
        arrays[f"{tid}__depth_m"] = np.asarray(t["depth_m"], dtype=np.float16)
    np.savez_compressed(dest, **arrays)
    return dest
