#!/usr/bin/env python3
"""Fetch and cache 3-arc-second (~90 m) NOAA NCEI Coastal Relief Model (CRM / CUDEM) tiles."""

import io
from pathlib import Path
import sys
from typing import Any, Dict, List
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modules.coastal_bathymetry import DEFAULT_CRM_TILES_PATH, save_coastal_crm_tiles

CRM_MOSAIC_URL = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/CRM_mosaic/ImageServer/exportImage"
CUDEM_TILES_URL = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_tiles_mosaic/ImageServer/exportImage"
DEM_ALL_URL = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_all/ImageServer/exportImage"

# Regional 3-arc-second (~90 m, 1200 px/deg) coastal reef and inlet tiles covering shallow Florida,
# Keys, Treasure Coast, Georgia/Carolinas, Mississippi Delta, and Puerto Rico / Virgin Islands shelves.
COASTAL_TILE_SPECS: List[Dict[str, Any]] = [
    {
        "tile_id": "marquesas_quicksands",
        "volume": "crm_vol3",
        "lat_min": 24.28,
        "lat_max": 24.72,
        "lon_min": -82.48,
        "lon_max": -81.85,
    },
    {
        "tile_id": "dry_tortugas_bank",
        "volume": "crm_vol3",
        "lat_min": 24.42,
        "lat_max": 24.80,
        "lon_min": -83.15,
        "lon_max": -82.70,
    },
    {
        "tile_id": "looe_lower_keys",
        "volume": "crm_vol3",
        "lat_min": 24.42,
        "lat_max": 24.76,
        "lon_min": -81.75,
        "lon_max": -81.15,
    },
    {
        "tile_id": "biscayne_fowey_reefs",
        "volume": "crm_vol3",
        "lat_min": 25.35,
        "lat_max": 25.72,
        "lon_min": -80.25,
        "lon_max": -80.00,
    },
    {
        "tile_id": "treasure_coast_stuart",
        "volume": "crm_vol3",
        "lat_min": 27.10,
        "lat_max": 27.96,
        "lon_min": -80.52,
        "lon_max": -80.02,
    },
    {
        "tile_id": "ponce_mosquito_inlet",
        "volume": "crm_vol3",
        "lat_min": 29.00,
        "lat_max": 29.28,
        "lon_min": -81.00,
        "lon_max": -80.65,
    },
    {
        "tile_id": "st_simons_georgia_shelf",
        "volume": "crm_vol2",
        "lat_min": 31.02,
        "lat_max": 31.26,
        "lon_min": -81.42,
        "lon_max": -81.15,
    },
    {
        "tile_id": "charleston_outer_bar",
        "volume": "crm_vol2",
        "lat_min": 32.62,
        "lat_max": 32.82,
        "lon_min": -79.92,
        "lon_max": -79.68,
    },
    {
        "tile_id": "mississippi_fourchon_shelf",
        "volume": "crm_vol4",
        "lat_min": 28.50,
        "lat_max": 29.12,
        "lon_min": -90.42,
        "lon_max": -89.50,
    },
    {
        "tile_id": "puerto_rico_bvi_sound",
        "volume": "crm_vol9",
        "lat_min": 18.26,
        "lat_max": 18.58,
        "lon_min": -66.20,
        "lon_max": -64.35,
    },
    # Ultra-fine 1/3-arc-second (~10 m, 3600 px/deg) NOAA CUDEM surf-bar & coral-crest tiles
    {
        "tile_id": "cudem_urca_fort_pierce_10m",
        "volume": "cudem_1_3s",
        "service": "cudem",
        "cells_per_deg": 3600,
        "lat_min": 27.44,
        "lat_max": 27.58,
        "lon_min": -80.34,
        "lon_max": -80.24,
    },
    {
        "tile_id": "cudem_sebastian_vero_10m",
        "volume": "cudem_1_3s",
        "service": "cudem",
        "cells_per_deg": 3600,
        "lat_min": 27.72,
        "lat_max": 27.92,
        "lon_min": -80.47,
        "lon_max": -80.35,
    },
    {
        "tile_id": "cudem_fowey_rocks_10m",
        "volume": "cudem_1_3s",
        "service": "cudem",
        "cells_per_deg": 3600,
        "lat_min": 25.52,
        "lat_max": 25.64,
        "lon_min": -80.16,
        "lon_max": -80.06,
    },
    {
        "tile_id": "cudem_looe_key_10m",
        "volume": "cudem_1_3s",
        "service": "cudem",
        "cells_per_deg": 3600,
        "lat_min": 24.51,
        "lat_max": 24.60,
        "lon_min": -81.46,
        "lon_max": -81.36,
    },
    {
        "tile_id": "cudem_ponce_inlet_10m",
        "volume": "cudem_1_3s",
        "service": "cudem",
        "cells_per_deg": 3600,
        "lat_min": 29.06,
        "lat_max": 29.18,
        "lon_min": -80.92,
        "lon_max": -80.78,
    },
    {
        "tile_id": "cudem_salt_island_rhone_10m",
        "volume": "cudem_1_3s",
        "service": "cudem",
        "cells_per_deg": 3600,
        "lat_min": 18.33,
        "lat_max": 18.41,
        "lon_min": -64.56,
        "lon_max": -64.48,
    },
]


def _export_f32_grid(
    service_url: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    width: int,
    height: int,
) -> np.ndarray:
    params = urllib.parse.urlencode({
        "bbox": f"{lon_min},{lat_min},{lon_max},{lat_max}",
        "bboxSR": "4326",
        "size": f"{width},{height}",
        "imageSR": "4326",
        "format": "tiff",
        "pixelType": "F32",
        "noDataInterpretation": "esriNoDataMatchAny",
        "interpolation": "+RSP_BilinearInterpolation",
        "f": "image",
    })
    req = urllib.request.Request(f"{service_url}?{params}", headers={"User-Agent": "smd-drift/1.0"})
    with urllib.request.urlopen(req, timeout=35) as resp:
        raw = resp.read()
    im = Image.open(io.BytesIO(raw))
    # Raster row 0 is northern boundary (lat_max); flip vertically so index 0 is lat_min (ascending)
    return np.flipud(np.asarray(im, dtype=np.float32))


def main() -> int:
    fetched: List[Dict[str, object]] = []
    for sp in COASTAL_TILE_SPECS:
        lat_min = float(sp["lat_min"])
        lat_max = float(sp["lat_max"])
        lon_min = float(sp["lon_min"])
        lon_max = float(sp["lon_max"])
        cells_per_deg = int(sp.get("cells_per_deg", 1200))
        height = min(2400, max(64, int(round((lat_max - lat_min) * cells_per_deg)) + 1))
        width = min(2400, max(64, int(round((lon_max - lon_min) * cells_per_deg)) + 1))

        primary_url = CUDEM_TILES_URL if sp.get("service") == "cudem" else CRM_MOSAIC_URL
        z_crm = _export_f32_grid(primary_url, lat_min, lat_max, lon_min, lon_max, width, height)
        bad_mask = ~np.isfinite(z_crm) | (np.abs(z_crm) > 1.2e4)
        src_tag = sp["volume"]
        if np.any(bad_mask):
            z_all = _export_f32_grid(DEM_ALL_URL, lat_min, lat_max, lon_min, lon_max, width, height)
            z_crm = np.where(bad_mask, z_all, z_crm)
            bad_mask2 = ~np.isfinite(z_crm) | (np.abs(z_crm) > 1.2e4)
            z_crm = np.where(bad_mask2, 0.0, z_crm)
            src_tag = f"{sp['volume']}+dem_all"

        # CRM/CUDEM elevation z is positive upward (land > 0, submerged water < 0) -> water_depth_m = -z
        depth_m = (-z_crm).astype(np.float32)
        # Pixel-center ascending coordinates across [lat_min, lat_max] x [lon_min, lon_max]
        dlat = (lat_max - lat_min) / float(height)
        dlon = (lon_max - lon_min) / float(width)
        lats = np.linspace(lat_min + 0.5 * dlat, lat_max - 0.5 * dlat, height, dtype=np.float64)
        lons = np.linspace(lon_min + 0.5 * dlon, lon_max - 0.5 * dlon, width, dtype=np.float64)

        fetched.append({
            "tile_id": sp["tile_id"],
            "volume": src_tag,
            "lats": lats,
            "lons": lons,
            "depth_m": depth_m,
        })
        print(
            f"  Fetched {sp['tile_id']:28s} ({src_tag:16s}) | shape={depth_m.shape} | "
            f"depth=[{float(depth_m.min()):.1f}, {float(depth_m.max()):.1f}] m"
        )

    out = save_coastal_crm_tiles(fetched, DEFAULT_CRM_TILES_PATH)
    size_mb = out.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved {len(fetched)} 3-arc-second (~90 m) CRM tiles -> {out} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
