"""Forward Monte Carlo Lagrangian drift engine and crew behavioral state machine."""

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from src.ingest.schemas import EpistemicPrior
from src.models.debris_field import DebrisField, estimate_debris_field
from src.modules.collision import BathymetricGrid, check_particle_grounding
from src.modules.current import (
    OceanCurrentGrid,
    compute_total_surface_drift_current,
    interpolate_current_with_depth,
)
from src.modules.deep_water import simulate_3d_descent
from src.modules.eddy_currents import sample_meander_realization
from src.modules.extreme_event import (
    StormTrack,
    TropicalCyclone,
    blend_cyclone_and_ambient_wind,
    cyclone_eye_distance_and_rmw_km,
)
from src.modules.paleoclimate import adjust_paleo_bathymetry_depth
from src.modules.roadstead_network import compute_tactical_seamanship_velocity
from src.modules.stokes import compute_depth_averaged_stokes_drift
from src.modules.tides import evaluate_tidal_state
from src.modules.wind import perturb_wind_vector, step_ou_process, wind_speed_and_direction
from src.profiles.presets import SPANISH_GALLEON_1620
from src.profiles.vessel_class import VesselProfile
from src.utils.geo import METERS_PER_DEGREE_LAT, meters_to_lat_lon_offsets


class ParticleState(str, Enum):
    """Dynamic operational and casualty states for a maritime vessel in storm drift."""

    SAILING_DAMAGED = "sailing_damaged"
    HEAVED_TO = "heaved_to"
    JETTISONING_CARGO = "jettisoning_cargo"
    DERELICT_DEAD_DRIFT = "derelict_dead_drift"
    GROUNDED_ON_REEF = "grounded_on_reef"
    FOUNDERED = "foundered"


@dataclass
class DriftParticle:
    """Individual particle within the Monte Carlo ensemble."""

    particle_id: int
    lat: float
    lon: float
    state: ParticleState = ParticleState.DERELICT_DEAD_DRIFT
    jibe_sign: int = 1  # +1 for starboard crosswind leeway, -1 for port
    cargo_mass_kg: float = 60000.0
    buoyancy_factor: float = 0.35
    cumulative_stress: float = 0.0
    stress_threshold: float = 100.0
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)  # (t_sec, lat, lon)
    terminal_info: Dict[str, Any] = field(default_factory=dict)
    seafloor_lat: Optional[float] = None
    seafloor_lon: Optional[float] = None
    debris_field: Optional[DebrisField] = None
    u_current_anom: float = 0.0
    v_current_anom: float = 0.0
    u_wind_anom: float = 0.0
    v_wind_anom: float = 0.0
    t_offset_hours: float = 0.0
    flooding_fraction: float = 0.0
    mast_remaining_fraction: float = 1.0
    is_dismasted: bool = False
    is_dragging_anchor: bool = False
    anchor_cable_parted: bool = False
    meander_shift_km: float = 0.0
    hull_section: str = "intact"

    @property
    def is_terminal(self) -> bool:
        """Return True if particle has ceased surface motion."""
        return self.state in (ParticleState.GROUNDED_ON_REEF, ParticleState.FOUNDERED)


@dataclass
class EnvironmentalConditions:
    """Snapshot or dynamic callback provider for environmental forcing fields."""

    u10_wind_m_s: float = 12.0
    v10_wind_m_s: float = -6.0
    u_ocean_current_m_s: float = 0.25
    v_ocean_current_m_s: float = -0.10
    wave_height_hs_m: float = 3.5
    wave_period_tp_s: float = 8.0
    wave_direction_deg: Optional[float] = None
    water_depth_m: float = 800.0
    tide_height_m: float = 0.0
    enable_tides: bool = False
    tidal_epoch_offset_hours: float = 0.0
    bathymetry_source: Optional[Union[BathymetricGrid, Callable[[float, float], float]]] = None
    coastline_mask: Optional[Any] = None
    current_source: Optional[Union[OceanCurrentGrid, Callable[[float, float], Tuple[float, float]]]] = None
    current_3d_grid: Optional[Any] = None
    month: Optional[int] = None
    drift_residual_corrector: Optional[Any] = None
    active_cyclone: Optional[Union[TropicalCyclone, StormTrack]] = None
    deep_current_u_m_s: float = 0.05
    deep_current_v_m_s: float = -0.02
    loss_year: Optional[int] = None
    enable_paleoclimate: bool = True
    enable_meander_ensemble: bool = False
    subdaily_wind_series: Optional[Any] = None

    @property
    def current_includes_clim_ekman(self) -> bool:
        """True when current_source embeds climatological Ekman transport (e.g. AOML drifters)."""
        return bool(getattr(self.current_source, "includes_climatological_ekman", False))

    def sample_water_depth(self, lat: float, lon: float) -> float:
        """Sample local water depth in meters (<= 0 indicates dry land), adjusted for historical sea level."""
        if isinstance(self.bathymetry_source, BathymetricGrid):
            raw_d = float(self.bathymetry_source.sample_depth_bilinear(lat, lon))
        elif callable(self.bathymetry_source):
            raw_d = float(self.bathymetry_source(lat, lon))
        else:
            raw_d = float(self.water_depth_m)
        return adjust_paleo_bathymetry_depth(
            modern_depth_m=raw_d,
            year=self.loss_year,
            lat=lat,
            lon=lon,
            enable_paleoclimate=self.enable_paleoclimate,
        )

    def sample_synoptic_wind_and_waves(
        self, elapsed_hours: float = 0.0
    ) -> Tuple[float, float, float, float, Optional[float], float]:
        """Return synoptic (u10, v10, hs_m, tp_s, wave_dir_deg, cross_sea_deg) at elapsed_hours."""
        if self.subdaily_wind_series is not None:
            u_s, v_s, hs_s, tp_s, wdir_s, cross_s = self.subdaily_wind_series.evaluate_at_hour(elapsed_hours)
            return u_s, v_s, hs_s, tp_s, wdir_s, cross_s
        return (
            self.u10_wind_m_s,
            self.v10_wind_m_s,
            self.wave_height_hs_m,
            self.wave_period_tp_s,
            self.wave_direction_deg,
            0.0,
        )

    def sample_cyclone_wind(self, lat: float, lon: float, elapsed_hours: float = 0.0) -> Tuple[float, float, float]:
        """Evaluate active static or time-evolving tropical cyclone at (lat, lon, elapsed_hours)."""
        if self.active_cyclone is None:
            return 0.0, 0.0, 1013.25
        return self.active_cyclone.evaluate_at_time(lat, lon, elapsed_hours=elapsed_hours)

    def sample_eddy_std(self, lat: float, lon: float) -> Tuple[float, float]:
        """Sample mesoscale eddy velocity std (sigma_u, sigma_v) in m/s."""
        if isinstance(self.current_source, OceanCurrentGrid):
            return self.current_source.sample_eddy_std(lat=lat, lon=lon, month=self.month)
        return 0.0, 0.0

    def sample_tides(self, lat: float, lon: float, elapsed_hours: float = 0.0) -> Tuple[float, float, float]:
        """Return (tide_height_m, u_tide_m_s, v_tide_m_s) at (lat, lon, elapsed_hours)."""
        if not self.enable_tides:
            return self.tide_height_m, 0.0, 0.0
        local_depth = max(0.0, self.sample_water_depth(lat, lon))
        eta, ut, vt = evaluate_tidal_state(
            lat=lat,
            lon=lon,
            water_depth_m=local_depth,
            epoch_hours=self.tidal_epoch_offset_hours + elapsed_hours,
        )
        return self.tide_height_m + eta, ut, vt

    def sample_deep_current_at_depth(
        self,
        lat: float,
        lon: float,
        depth_m: float,
        u_surface_override: Optional[float] = None,
        v_surface_override: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Sample multi-depth (u, v) using HYCOM 3D current grid when available, else cosine taper.

        When ``u_surface_override`` / ``v_surface_override`` are provided alongside a 3D grid,
        smoothly blends the resolved surface mixed-layer current (0 m) into the 3D baroclinic
        profile over the upper 30 m so no step discontinuity occurs at z = 0.
        """
        z = max(0.0, float(depth_m))
        if self.current_3d_grid is not None:
            u_3d, v_3d = self.current_3d_grid.sample_velocity_at_depth(
                lat=lat,
                lon=lon,
                depth_m=z,
                fallback=(self.deep_current_u_m_s, self.deep_current_v_m_s),
            )
            if u_surface_override is not None and v_surface_override is not None and z < 30.0:
                w_surf = 0.5 * (1.0 + math.cos(math.pi * (z / 30.0)))
                return (
                    w_surf * u_surface_override + (1.0 - w_surf) * u_3d,
                    w_surf * v_surface_override + (1.0 - w_surf) * v_3d,
                )
            return u_3d, v_3d
        if u_surface_override is not None and v_surface_override is not None:
            return interpolate_current_with_depth(
                depth_m=z,
                u_surface=u_surface_override,
                v_surface=v_surface_override,
                u_deep=self.deep_current_u_m_s,
                v_deep=self.deep_current_v_m_s,
            )
        return self.deep_current_u_m_s, self.deep_current_v_m_s

    def sample_ocean_current(
        self,
        lat: float,
        lon: float,
        meander_shift_km: float = 0.0,
    ) -> Tuple[float, float]:
        """Sample background ocean current (u, v) in m/s at (lat, lon)."""
        if self.current_source is None:
            return self.u_ocean_current_m_s, self.v_ocean_current_m_s
        if isinstance(self.current_source, OceanCurrentGrid):
            if not self.current_source.eddy_resolved and (
                (self.enable_meander_ensemble and abs(meander_shift_km) > 0.25)
                or (self.enable_paleoclimate and self.loss_year is not None and self.loss_year < 1890)
            ):
                return sample_meander_realization(
                    base_grid=self.current_source,
                    lat=lat,
                    lon=lon,
                    month=self.month,
                    meander_shift_km=meander_shift_km if self.enable_meander_ensemble else 0.0,
                    year=self.loss_year,
                    enable_paleoclimate=self.enable_paleoclimate,
                    fallback=(self.u_ocean_current_m_s, self.v_ocean_current_m_s),
                )
            return self.current_source.sample_velocity_bilinear(
                lat=lat,
                lon=lon,
                month=self.month,
                fallback=(self.u_ocean_current_m_s, self.v_ocean_current_m_s),
            )
        return self.current_source(lat, lon)

    def sample_ocean_current_with_error(self, lat: float, lon: float) -> Tuple[float, float, float, float]:
        """Sample background ocean current (u, v) and observational uncertainty (eU, eV) in m/s."""
        if isinstance(self.current_source, OceanCurrentGrid):
            return self.current_source.sample_velocity_and_error(
                lat=lat,
                lon=lon,
                month=self.month,
                fallback=(self.u_ocean_current_m_s, self.v_ocean_current_m_s),
            )
        u, v = self.sample_ocean_current(lat, lon)
        return u, v, 0.0, 0.0

    def sample_residual_velocity(
        self,
        lat: float,
        lon: float,
        u_clim: float,
        v_clim: float,
        is_surface_exposed: int = 1,
        active_cyclone_wind_ms: float = 0.0,
    ) -> Tuple[float, float]:
        """Sample learned residual velocity correction (du, dv) in m/s when a corrector is attached."""
        if self.drift_residual_corrector is None:
            return 0.0, 0.0
        local_depth = max(0.0, self.sample_water_depth(lat, lon))
        # Estimate local seafloor slope directly from BathymetricGrid when available
        slope_deg = 0.5
        dist_coast_km = 25.0
        if isinstance(self.bathymetry_source, BathymetricGrid):
            grid = self.bathymetry_source
            d_n = grid.sample_depth_bilinear(lat + 0.02, lon)
            d_s = grid.sample_depth_bilinear(lat - 0.02, lon)
            d_e = grid.sample_depth_bilinear(lat, lon + 0.02)
            d_w = grid.sample_depth_bilinear(lat, lon - 0.02)
            dz_dy = (d_n - d_s) / (0.04 * METERS_PER_DEGREE_LAT)
            dz_dx = (d_e - d_w) / max(100.0, 0.04 * METERS_PER_DEGREE_LAT * math.cos(math.radians(lat)))
            slope_deg = math.degrees(math.atan(math.hypot(dz_dx, dz_dy)))
            # Compute actual distance to nearest land cell (depth <= 0) within +/- 2.5 deg window
            win = 2.5
            i0 = int(np.searchsorted(grid.lats, lat - win, side="left"))
            i1 = int(np.searchsorted(grid.lats, lat + win, side="right"))
            j0 = int(np.searchsorted(grid.lons, lon - win, side="left"))
            j1 = int(np.searchsorted(grid.lons, lon + win, side="right"))
            sub = grid.depth_matrix_m[i0:i1, j0:j1]
            land_idx = np.argwhere(sub <= 0.0)
            if len(land_idx) > 0:
                l_lats = grid.lats[i0 + land_idx[:, 0]]
                l_lons = grid.lons[j0 + land_idx[:, 1]]
                cos_la = max(0.05, math.cos(math.radians(lat)))
                dy_km = (l_lats - lat) * (METERS_PER_DEGREE_LAT / 1000.0)
                dx_km = (l_lons - lon) * (METERS_PER_DEGREE_LAT * cos_la / 1000.0)
                dist_coast_km = float(np.sqrt(np.min(dx_km * dx_km + dy_km * dy_km)))
            else:
                dist_coast_km = win * (METERS_PER_DEGREE_LAT / 1000.0)
        return self.drift_residual_corrector.predict_velocity_correction(
            lat=lat,
            lon=lon,
            month=self.month,
            u_clim=u_clim,
            v_clim=v_clim,
            is_surface_exposed=is_surface_exposed,
            water_depth_m=local_depth,
            slope_deg=slope_deg,
            dist_to_coast_km=dist_coast_km,
            active_cyclone_wind_ms=active_cyclone_wind_ms,
        )


@dataclass
class ForwardSimulationResult:
    """Encapsulates execution histories, terminal distributions, and GeoJSON outputs."""

    particles: List[DriftParticle]
    profile: VesselProfile
    simulation_duration_hours: float
    dt_seconds: float
    psychology_summary: Optional[Dict[str, Any]] = None

    @property
    def total_count(self) -> int:
        return len(self.particles)

    @property
    def grounded_particles(self) -> List[DriftParticle]:
        return [p for p in self.particles if p.state == ParticleState.GROUNDED_ON_REEF]

    @property
    def foundered_particles(self) -> List[DriftParticle]:
        return [p for p in self.particles if p.state == ParticleState.FOUNDERED]

    @property
    def active_particles(self) -> List[DriftParticle]:
        return [p for p in self.particles if not p.is_terminal]

    def summary(self) -> Dict[str, Any]:
        """Generate high-level statistical summary of simulation outcomes."""
        denom = self.total_count if self.total_count > 0 else 1
        grounded_pct = (len(self.grounded_particles) / denom) * 100.0
        foundered_pct = (len(self.foundered_particles) / denom) * 100.0
        active_pct = (len(self.active_particles) / denom) * 100.0

        seafloor_lats = [
            p.seafloor_lat if p.seafloor_lat is not None else p.lat
            for p in self.particles
            if p.is_terminal
        ]
        seafloor_lons = [
            p.seafloor_lon if p.seafloor_lon is not None else p.lon
            for p in self.particles
            if p.is_terminal
        ]

        mean_resting_lat = float(np.mean(seafloor_lats)) if seafloor_lats else None
        mean_resting_lon = float(np.mean(seafloor_lons)) if seafloor_lons else None

        return {
            "total_particles": self.total_count,
            "duration_hours": self.simulation_duration_hours,
            "vessel_class": self.profile.class_name,
            "grounded_count": len(self.grounded_particles),
            "grounded_percentage": round(grounded_pct, 1),
            "foundered_count": len(self.foundered_particles),
            "foundered_percentage": round(foundered_pct, 1),
            "active_surviving_count": len(self.active_particles),
            "active_percentage": round(active_pct, 1),
            "mean_resting_lat": round(mean_resting_lat, 5) if mean_resting_lat is not None else None,
            "mean_resting_lon": round(mean_resting_lon, 5) if mean_resting_lon is not None else None,
            "psychology": self.psychology_summary,
        }

    def to_geojson(self) -> Dict[str, Any]:
        """Export all terminal deposition sites and 95% debris ellipses as a GeoJSON FeatureCollection."""
        features: List[Dict[str, Any]] = []

        for p in self.particles:
            if p.state == ParticleState.GROUNDED_ON_REEF:
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(p.lon, 6), round(p.lat, 6)],
                    },
                    "properties": {
                        "particle_id": p.particle_id,
                        "state": p.state.value,
                        "terminal_type": "bathymetric_reef_grounding",
                        **p.terminal_info,
                    },
                })
            elif p.state == ParticleState.FOUNDERED:
                # Add seafloor touchdown point
                dest_lon = p.seafloor_lon if p.seafloor_lon is not None else p.lon
                dest_lat = p.seafloor_lat if p.seafloor_lat is not None else p.lat
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(dest_lon, 6), round(dest_lat, 6)],
                    },
                    "properties": {
                        "particle_id": p.particle_id,
                        "state": p.state.value,
                        "terminal_type": "deep_water_foundering",
                        **p.terminal_info,
                    },
                })
                # Add debris field contour polygon if available
                if p.debris_field is not None:
                    features.append({
                        "type": "Feature",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [p.debris_field.get_contour_coordinates("ballast", 0.95)],
                        },
                        "properties": {
                            "particle_id": p.particle_id,
                            "feature_type": "ballast_mound_95_percent_contour",
                        },
                    })

        return {"type": "FeatureCollection", "features": features}

    def to_geojson_str(self, indent: int = 2) -> str:
        """Export GeoJSON as string."""
        return json.dumps(self.to_geojson(), indent=indent)

    def compute_probability_density_grid(
        self, grid_resolution_deg: float = 0.02
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate a 2D probability density histogram of terminal wreck positions.

        Args:
            grid_resolution_deg: Spatial bin size in degrees (default ~2 km).

        Returns:
            Tuple of (lat_bins, lon_bins, normalized_density_matrix).
        """
        lats = [p.seafloor_lat if p.seafloor_lat is not None else p.lat for p in self.particles if p.is_terminal]
        lons = [p.seafloor_lon if p.seafloor_lon is not None else p.lon for p in self.particles if p.is_terminal]

        if not lats:
            return np.array([]), np.array([]), np.array([[]])

        lat_min = math.floor(min(lats) * 10) / 10.0 - 0.05
        lat_max = math.ceil(max(lats) * 10) / 10.0 + 0.05
        lon_min = math.floor(min(lons) * 10) / 10.0 - 0.05
        lon_max = math.ceil(max(lons) * 10) / 10.0 + 0.05

        lat_bins = np.arange(lat_min, lat_max + grid_resolution_deg, grid_resolution_deg)
        lon_bins = np.arange(lon_min, lon_max + grid_resolution_deg, grid_resolution_deg)

        hist, _, _ = np.histogram2d(lats, lons, bins=[lat_bins, lon_bins])
        total = np.sum(hist)
        density = hist / total if total > 0 else hist
        return lat_bins, lon_bins, density


class ForwardDriftSimulator:
    """Ensemble Monte Carlo forward drift simulator."""

    def __init__(
        self,
        profile: VesselProfile = SPANISH_GALLEON_1620,
        prior: Optional[EpistemicPrior] = None,
        survival_model: Optional[Any] = None,
        dt_seconds: float = 600.0,
        num_particles: int = 100,
        enable_crew_behavior: bool = True,
        initial_damage_fraction: float = 0.0,
        rng_seed: Optional[int] = 42,
        psychology_config: Optional[Any] = None,
    ) -> None:
        self.profile = profile
        self.prior = prior
        self.survival_model = survival_model
        self.dt_seconds = dt_seconds
        self.num_particles = num_particles
        self.enable_crew_behavior = enable_crew_behavior
        self.initial_damage_fraction = max(0.0, min(0.90, float(initial_damage_fraction)))
        self.rng = np.random.default_rng(rng_seed)
        self.psychology_config = psychology_config
        self.psych_engine: Optional[Any] = None
        if psychology_config is not None and getattr(psychology_config, "mode", "off") == "on":
            from src.psychology.policy import CaptainPsychologyEngine

            self.psych_engine = CaptainPsychologyEngine(
                config=psychology_config,
                profile=profile,
                rng_seed=rng_seed,
            )

    def _initialize_particles(
        self,
        lkp_lat: float,
        lkp_lon: float,
        env: Optional[EnvironmentalConditions] = None,
    ) -> List[DriftParticle]:
        """Seed initial particle swarm around LKP using epistemic prior covariance, rejecting dry-land spawns."""
        particles: List[DriftParticle] = []
        coast_mask = env.coastline_mask if env is not None else None
        lkp_is_marine = True
        if coast_mask is not None and coast_mask.is_land(lkp_lat, lkp_lon):
            lkp_is_marine = False

        for pid in range(self.num_particles):
            p_lat, p_lon = lkp_lat, lkp_lon
            for attempt in range(12):
                if self.prior is not None:
                    cand_lat, cand_lon = self.prior.sample_initial_position(lkp_lat, lkp_lon, rng=self.rng)
                else:
                    # Default 2-nautical-mile perturbation
                    d_lat, d_lon = meters_to_lat_lon_offsets(
                        float(self.rng.normal(0.0, 3704.0)),
                        float(self.rng.normal(0.0, 3704.0)),
                        lkp_lat,
                    )
                    cand_lat, cand_lon = lkp_lat + d_lat, lkp_lon + d_lon
                if not lkp_is_marine or coast_mask is None or not coast_mask.is_land(cand_lat, cand_lon):
                    p_lat, p_lon = cand_lat, cand_lon
                    break
                if attempt == 11:
                    p_lat, p_lon = lkp_lat, lkp_lon

            # Random initial jibe sign (starboard +1 vs port -1)
            jibe = 1 if self.rng.random() > 0.5 else -1

            # Base structural endurance threshold with stochastic hull-condition variability (+-20%).
            # NOTE: structural_fatigue_rate scales stress_rate in the time loop, so do not divide
            # base_threshold by structural_fatigue_rate (avoids double-squaring fatigue differences).
            threshold = 100.0 * float(self.rng.uniform(0.8, 1.2))

            initial_state = (
                ParticleState.DERELICT_DEAD_DRIFT
                if (not self.enable_crew_behavior or self.initial_damage_fraction >= 0.70)
                else ParticleState.SAILING_DAMAGED
            )

            p = DriftParticle(
                particle_id=pid,
                lat=p_lat,
                lon=p_lon,
                state=initial_state,
                jibe_sign=jibe,
                cargo_mass_kg=60000.0,
                buoyancy_factor=0.35,
                cumulative_stress=threshold * self.initial_damage_fraction,
                stress_threshold=threshold,
                trajectory=[(0.0, p_lat, p_lon)],
            )
            particles.append(p)

        return particles

    def _compute_leeway_vector(
        self,
        u_wind: float,
        v_wind: float,
        particle: DriftParticle,
    ) -> Tuple[float, float]:
        """Compute downwind and crosswind leeway velocity vector based on rig and crew state."""
        wind_speed, wind_dir_to = wind_speed_and_direction(u_wind, v_wind)
        if wind_speed == 0.0:
            return 0.0, 0.0

        # Downwind leeway component (DWL) scaled dynamically for progressive flooding & dismasting
        windage_scale = self.profile.dynamic_windage_scale(
            flooding_fraction=particle.flooding_fraction,
            mast_remaining_fraction=particle.mast_remaining_fraction,
        )
        dwl_slope = self.profile.downwind_leeway_slope * windage_scale
        dwl_offset = self.profile.downwind_leeway_offset * windage_scale

        # State machine adjustments to leeway:
        # If HEAVED_TO, crew heads vessel into wind; downwind & crosswind leeway drop by ~50%
        if particle.state == ParticleState.HEAVED_TO:
            dwl_slope *= 0.50
        elif particle.state == ParticleState.JETTISONING_CARGO:
            # Partial steerage loss while crew lightens ship
            dwl_slope *= 0.65
        elif particle.state == ParticleState.SAILING_DAMAGED:
            # Under jury rig, ship is partially steered
            dwl_slope *= 0.75

        dwl_speed = dwl_slope * wind_speed + dwl_offset

        # Crosswind leeway component (CWL) — scale once by 0.50 in HEAVED_TO (no double-halving)
        cwl_slope = self.profile.crosswind_leeway_slope
        cwl_offset = self.profile.crosswind_leeway_offset
        divergence_deg = self.profile.crosswind_divergence_deg

        if cwl_slope > 0.0:
            cwl_speed = (cwl_slope * wind_speed + cwl_offset) * windage_scale
            if particle.state == ParticleState.HEAVED_TO:
                cwl_speed *= 0.50
            elif particle.state == ParticleState.JETTISONING_CARGO:
                cwl_speed *= 0.65
        else:
            # dwl_speed already reflects the 0.50x / 0.65x / 0.75x state scaling
            cwl_speed = dwl_speed * math.tan(math.radians(divergence_deg))

        # Orthogonal projection: downwind along wind_dir_to, crosswind +/-90 deg starboard/port
        wind_rad = math.radians(wind_dir_to)
        u_leeway = dwl_speed * math.sin(wind_rad) + particle.jibe_sign * cwl_speed * math.cos(wind_rad)
        v_leeway = dwl_speed * math.cos(wind_rad) - particle.jibe_sign * cwl_speed * math.sin(wind_rad)

        return u_leeway, v_leeway

    def _update_crew_state_machine(
        self,
        particle: DriftParticle,
        wind_speed: float,
        wave_height: float,
        elapsed_seconds: float,
    ) -> None:
        """Update crew behavioral transitions under severe storm conditions."""
        if not self.enable_crew_behavior or particle.is_terminal:
            return

        # 1. SAILING_DAMAGED -> HEAVED_TO: Triggered when storm winds (> 22.5 m/s) or seas (> 5.2 m) overwhelm steerage
        if particle.state == ParticleState.SAILING_DAMAGED:
            if wind_speed > 22.5 or wave_height > 5.2:
                particle.state = ParticleState.HEAVED_TO

        # 2. HEAVED_TO -> JETTISONING_CARGO: Water ingress exceeds pumps (stress > 45%)
        elif particle.state == ParticleState.HEAVED_TO:
            if particle.cumulative_stress > (particle.stress_threshold * 0.45):
                particle.state = ParticleState.JETTISONING_CARGO
                # Jettison heavy cargo: reduces cargo mass by 40%, increases reserve buoyancy
                particle.cargo_mass_kg *= 0.60
                particle.buoyancy_factor = min(0.60, particle.buoyancy_factor + 0.15)

        # 3. JETTISONING_CARGO -> DERELICT_DEAD_DRIFT: Steering lost or hull severely compromised
        elif particle.state == ParticleState.JETTISONING_CARGO:
            if particle.cumulative_stress > (particle.stress_threshold * 0.70):
                particle.state = ParticleState.DERELICT_DEAD_DRIFT
                particle.is_dragging_anchor = False

    def _update_flooding_dismasting_and_anchor(
        self,
        particle: DriftParticle,
        wind_speed: float,
        wave_height: float,
        local_depth_m: float,
        dt_step_s: float,
        flood_multiplier: float = 1.0,
    ) -> None:
        """Advance progressive hull flooding, hurricane dismasting, and outer-shelf anchor dragging."""
        if particle.is_terminal:
            return
        dt_h = dt_step_s / 3600.0
        damage_frac = min(1.0, max(0.0, particle.cumulative_stress / max(1.0, particle.stress_threshold)))

        # 1. Progressive Flooding: water ingress shrinks freeboard & deepens keel draft after 35% stress
        if damage_frac > 0.35:
            raw_flood = (((damage_frac - 0.35) / 0.65) ** 1.35) * float(flood_multiplier)
            if self.profile.cargo_density_class == "dense_bullion_ore":
                raw_flood *= 1.15
            elif self.profile.cargo_density_class == "light_buoyant":
                raw_flood *= 0.68
            if particle.buoyancy_factor > 0.42:
                # Cargo jettison restores partial reserve buoyancy
                raw_flood *= 0.80
            target_flood = min(0.88, max(0.0, raw_flood))
            if target_flood > particle.flooding_fraction:
                relax = 1.0 - math.exp(-dt_h / 1.5)
                particle.flooding_fraction += relax * (target_flood - particle.flooding_fraction)

        # 2. Stochastic Dismasting: standing masts can snap or be cut away in hurricane gusts (>= 24 m/s)
        if self.profile.mast_count > 0 and not particle.is_dismasted and wind_speed >= 24.0 and damage_frac >= 0.32:
            dismast_rate_per_h = 0.085 * (((wind_speed - 22.0) / 10.0) ** 1.5)
            if self.rng.random() < (1.0 - math.exp(-dismast_rate_per_h * dt_h)):
                particle.is_dismasted = True
                particle.mast_remaining_fraction = 0.38

        # 3. Outer-Shelf Emergency Anchor Dragging (12–28 m coastal approach before total steerage loss)
        if self.enable_crew_behavior and not particle.anchor_cable_parted:
            eff_draft = self.profile.effective_draft_at_flooding(particle.flooding_fraction)
            if (
                not particle.is_dragging_anchor
                and particle.state != ParticleState.DERELICT_DEAD_DRIFT
                and max(6.0, 1.4 * eff_draft) <= local_depth_m <= 20.0
                and wind_speed >= 18.0
            ):
                particle.is_dragging_anchor = True

            if particle.is_dragging_anchor:
                if local_depth_m > 24.0 or particle.state == ParticleState.DERELICT_DEAD_DRIFT:
                    particle.is_dragging_anchor = False
                else:
                    part_rate_per_h = 0.85 * (((wind_speed / 20.0) ** 2) + ((wave_height / 4.0) ** 2))
                    if self.rng.random() < (1.0 - math.exp(-part_rate_per_h * dt_h)):
                        particle.is_dragging_anchor = False
                        particle.anchor_cable_parted = True

    def _evaluate_surface_velocity(
        self,
        lat: float,
        lon: float,
        elapsed_hours: float,
        particle: DriftParticle,
        env: EnvironmentalConditions,
        u_wind_pert: float,
        v_wind_pert: float,
        cyc_wspd: float,
        syn_hs: Optional[float] = None,
        syn_tp: Optional[float] = None,
        syn_wave_dir: Optional[float] = None,
        psych_tactical_override: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Compute total surface velocity (vx, vy), local (hs, tp), and tide height at (lat, lon, t)."""
        wind_speed = math.hypot(u_wind_pert, v_wind_pert)
        hs = syn_hs if syn_hs is not None else env.wave_height_hs_m
        tp = syn_tp if syn_tp is not None else env.wave_period_tp_s
        eff_draft = self.profile.effective_draft_at_flooding(particle.flooding_fraction)

        if env.active_cyclone is not None and wind_speed > 15.0:
            hs = max(hs, min(14.5, 0.22 * wind_speed))
            tp = max(tp, min(15.0, 4.4 * (hs ** 0.42)))
            _, wave_dir = wind_speed_and_direction(u_wind_pert, v_wind_pert)
        elif syn_wave_dir is not None:
            wave_dir = syn_wave_dir
        elif env.wave_direction_deg is not None:
            wave_dir = env.wave_direction_deg
        else:
            _, wave_dir = wind_speed_and_direction(u_wind_pert, v_wind_pert)

        u_stokes, v_stokes = compute_depth_averaged_stokes_drift(
            wave_height_m=hs,
            peak_period_s=tp,
            draft_m=eff_draft,
            wave_direction_deg=wave_dir,
        )

        u_geo, v_geo = env.sample_ocean_current(lat, lon, meander_shift_km=particle.meander_shift_km)
        u_res, v_res = env.sample_residual_velocity(
            lat=lat,
            lon=lon,
            u_clim=u_geo,
            v_clim=v_geo,
            is_surface_exposed=1,
            active_cyclone_wind_ms=cyc_wspd,
        )
        tide_h, u_tide, v_tide = env.sample_tides(lat, lon, elapsed_hours=elapsed_hours)
        u_curr, v_curr = compute_total_surface_drift_current(
            u_ocean_geostrophic=u_geo + u_res + u_tide + particle.u_current_anom,
            v_ocean_geostrophic=v_geo + v_res + v_tide + particle.v_current_anom,
            u10_wind=u_wind_pert,
            v10_wind=v_wind_pert,
            latitude_deg=lat,
            include_ekman=True,
            current_includes_clim_ekman=env.current_includes_clim_ekman,
        )

        u_leeway, v_leeway = self._compute_leeway_vector(u_wind_pert, v_wind_pert, particle)
        u_tactical = 0.0
        v_tactical = 0.0
        if psych_tactical_override is not None:
            u_tactical, v_tactical = psych_tactical_override
        elif (
            self.enable_crew_behavior
            and particle.state == ParticleState.SAILING_DAMAGED
            and not particle.is_dismasted
            and not particle.is_dragging_anchor
        ):
            dmg_frac = min(1.0, max(0.0, particle.cumulative_stress / max(1.0, particle.stress_threshold)))
            depth_fn = env.sample_water_depth if env.bathymetry_source is not None else None
            u_tactical, v_tactical = compute_tactical_seamanship_velocity(
                lat=lat,
                lon=lon,
                u_wind=u_wind_pert,
                v_wind=v_wind_pert,
                profile=self.profile,
                damage_fraction=dmg_frac,
                depth_sampler=depth_fn,
            )
        vx_tot = u_curr + u_stokes + u_leeway + u_tactical
        vy_tot = v_curr + v_stokes + v_leeway + v_tactical
        if particle.is_dragging_anchor:
            vx_tot *= 0.32
            vy_tot *= 0.32
        return vx_tot, vy_tot, hs, tp, tide_h

    def run(
        self,
        lkp_lat: float,
        lkp_lon: float,
        total_hours: float,
        env: EnvironmentalConditions,
    ) -> ForwardSimulationResult:
        """Execute ensemble Monte Carlo simulation forward in time using RK2 midpoint integration."""
        particles = self._initialize_particles(lkp_lat, lkp_lon, env=env)
        for p in particles:
            if self.prior is not None and (
                isinstance(env.active_cyclone, StormTrack) or env.subdaily_wind_series is not None
            ):
                p.t_offset_hours = self.prior.sample_temporal_offset_hours(
                    rng=self.rng,
                    max_abs_hours=max(0.5, 0.25 * total_hours),
                )
            if env.enable_meander_ensemble:
                p.meander_shift_km = float(np.clip(self.rng.normal(0.0, 18.0), -34.0, 34.0))
            if self.initial_damage_fraction > 0.35:
                p.flooding_fraction = min(0.65, ((self.initial_damage_fraction - 0.35) / 0.65) ** 1.35 * 0.6)
            if isinstance(env.current_source, OceanCurrentGrid):
                sig_u, sig_v = env.sample_eddy_std(p.lat, p.lon)
                p.u_current_anom = float(self.rng.normal(0.0, sig_u))
                p.v_current_anom = float(self.rng.normal(0.0, sig_v))

        total_seconds = max(0.0, total_hours * 3600.0)
        num_steps = int(math.ceil(total_seconds / self.dt_seconds)) if total_seconds > 0.0 else 0
        ou_tau_s = 3.0 * 3600.0  # 3-hour synoptic/mesoscale correlation timescale

        for step in range(num_steps):
            current_t = step * self.dt_seconds
            dt_step = min(self.dt_seconds, total_seconds - current_t)
            if dt_step <= 1e-6:
                break
            elapsed_h_base = current_t / 3600.0

            for p in particles:
                if p.is_terminal:
                    continue

                t_h = elapsed_h_base + p.t_offset_hours

                # Advance temporally correlated OU eddy current anomaly
                if isinstance(env.current_source, OceanCurrentGrid):
                    sig_u, sig_v = env.sample_eddy_std(p.lat, p.lon)
                    p.u_current_anom = step_ou_process(p.u_current_anom, dt_step, ou_tau_s, sig_u, rng=self.rng)
                    p.v_current_anom = step_ou_process(p.v_current_anom, dt_step, ou_tau_s, sig_v, rng=self.rng)

                # 1. Sub-Daily Synoptic Wind/Swell & Radially Blended Moving Hurricane Evaluation
                u_syn, v_syn, syn_hs, syn_tp, syn_wdir, cross_sea_deg = env.sample_synoptic_wind_and_waves(t_h)
                u_wind = u_syn
                v_wind = v_syn
                cyc_wspd = 0.0
                if env.active_cyclone is not None:
                    u_cyc, v_cyc, _ = env.sample_cyclone_wind(p.lat, p.lon, elapsed_hours=t_h)
                    cyc_wspd = math.hypot(u_cyc, v_cyc)
                    eye_info = cyclone_eye_distance_and_rmw_km(env.active_cyclone, p.lat, p.lon, elapsed_hours=t_h)
                    if eye_info is not None:
                        u_wind, v_wind = blend_cyclone_and_ambient_wind(
                            u_syn, v_syn, u_cyc, v_cyc, eye_info[0], eye_info[1]
                        )

                # Correlated synoptic wind anomaly + dt-scaled Weibull gust turbulence
                base_wspd = math.hypot(u_wind, v_wind)
                if base_wspd > 1.0:
                    w_sig = min(3.5, 0.08 * base_wspd)
                    p.u_wind_anom = step_ou_process(p.u_wind_anom, dt_step, ou_tau_s, w_sig, rng=self.rng)
                    p.v_wind_anom = step_ou_process(p.v_wind_anom, dt_step, ou_tau_s, w_sig, rng=self.rng)

                u_wind_pert, v_wind_pert = perturb_wind_vector(
                    u10=u_wind + p.u_wind_anom,
                    v10=v_wind + p.v_wind_anom,
                    turbulence_intensity=0.10,
                    dt_seconds=dt_step,
                    rng=self.rng,
                )
                gust_du = u_wind_pert - u_wind
                gust_dv = v_wind_pert - v_wind
                wind_speed = math.hypot(u_wind_pert, v_wind_pert)

                # 2. Stochastic Jibe Switching
                jibe_rate = self.profile.jibe_probability_per_hour / 3600.0
                if self.rng.random() < (1.0 - math.exp(-jibe_rate * dt_step)):
                    p.jibe_sign *= -1

                # 2b. Optional Experimental Human & Captain Psychology Evaluation (isolated psych_rng stream)
                psych_tac_override: Optional[Tuple[float, float]] = None
                psych_flood_mult = 1.0
                if self.psych_engine is not None and self.enable_crew_behavior:
                    u_geo_p, v_geo_p = env.sample_ocean_current(p.lat, p.lon, meander_shift_km=p.meander_shift_km)
                    hs_est_p = syn_hs if syn_hs is not None else env.wave_height_hs_m
                    if env.active_cyclone is not None and wind_speed > 15.0:
                        hs_est_p = max(hs_est_p, min(14.5, 0.22 * wind_speed))
                    loc_d_p = max(0.0, float(env.sample_water_depth(p.lat, p.lon)))
                    p_mod = self.psych_engine.step_particle_psychology(
                        particle=p,
                        dt_seconds=dt_step,
                        elapsed_hours=t_h,
                        u_wind=u_wind_pert,
                        v_wind=v_wind_pert,
                        u_curr=u_geo_p,
                        v_curr=v_geo_p,
                        wave_height_hs_m=hs_est_p,
                        true_local_depth_m=loc_d_p,
                        depth_sampler=env.sample_water_depth if env.bathymetry_source is not None else None,
                    )
                    psych_tac_override = (p_mod["u_tactical"], p_mod["v_tactical"])
                    psych_flood_mult = p_mod["flood_mult"]

                # 3. RK2 (Midpoint) Spatial Step
                vx1, vy1, hs, tp, tide_h = self._evaluate_surface_velocity(
                    p.lat,
                    p.lon,
                    t_h,
                    p,
                    env,
                    u_wind_pert,
                    v_wind_pert,
                    cyc_wspd,
                    syn_hs=syn_hs,
                    syn_tp=syn_tp,
                    syn_wave_dir=syn_wdir,
                    psych_tactical_override=psych_tac_override,
                )
                mid_dlat, mid_dlon = meters_to_lat_lon_offsets(
                    0.5 * vx1 * dt_step, 0.5 * vy1 * dt_step, p.lat
                )
                mid_lat = p.lat + mid_dlat
                mid_lon = p.lon + mid_dlon

                t_mid_h = t_h + 0.5 * (dt_step / 3600.0)
                u_syn_m, v_syn_m, syn_hs_m, syn_tp_m, syn_wdir_m, cross_mid_deg = env.sample_synoptic_wind_and_waves(
                    t_mid_h
                )
                if env.active_cyclone is not None:
                    u_cm, v_cm, _ = env.sample_cyclone_wind(mid_lat, mid_lon, elapsed_hours=t_mid_h)
                    cyc_wspd_mid = math.hypot(u_cm, v_cm)
                    eye_mid = cyclone_eye_distance_and_rmw_km(env.active_cyclone, mid_lat, mid_lon, elapsed_hours=t_mid_h)
                    if eye_mid is not None:
                        u_bm, v_bm = blend_cyclone_and_ambient_wind(
                            u_syn_m, v_syn_m, u_cm, v_cm, eye_mid[0], eye_mid[1]
                        )
                    else:
                        u_bm, v_bm = u_syn_m, v_syn_m
                    u_wm_pert = u_bm + gust_du
                    v_wm_pert = v_bm + gust_dv
                elif env.subdaily_wind_series is not None:
                    u_wm_pert = u_syn_m + gust_du
                    v_wm_pert = v_syn_m + gust_dv
                    cyc_wspd_mid = cyc_wspd
                else:
                    u_wm_pert, v_wm_pert, cyc_wspd_mid = u_wind_pert, v_wind_pert, cyc_wspd

                vx_mid, vy_mid, hs_mid, tp_mid, tide_h_mid = self._evaluate_surface_velocity(
                    mid_lat,
                    mid_lon,
                    t_mid_h,
                    p,
                    env,
                    u_wm_pert,
                    v_wm_pert,
                    cyc_wspd_mid,
                    syn_hs=syn_hs_m,
                    syn_tp=syn_tp_m,
                    syn_wave_dir=syn_wdir_m,
                    psych_tactical_override=psych_tac_override,
                )
                hs, tp, tide_h = hs_mid, tp_mid, tide_h_mid
                cross_sea_deg = max(cross_sea_deg, cross_mid_deg)

                dx_m = vx_mid * dt_step
                dy_m = vy_mid * dt_step
                d_lat, d_lon = meters_to_lat_lon_offsets(dx_m, dy_m, p.lat)
                next_lat = p.lat + d_lat
                next_lon = p.lon + d_lon

                # 4. Sub-step Bathymetric Reef & Vector Coastline Collision Check (with paleobathymetry & flooding draft)
                eff_draft_chk = self.profile.effective_draft_at_flooding(p.flooding_fraction)
                grounding_event = None
                for frac in (0.5, 1.0):
                    chk_lat = p.lat + frac * d_lat
                    chk_lon = p.lon + frac * d_lon
                    ge = check_particle_grounding(
                        lat=chk_lat,
                        lon=chk_lon,
                        vessel_draft_m=eff_draft_chk,
                        bathymetry_source=env.sample_water_depth,
                        tide_height_m=tide_h,
                        wave_height_m=hs,
                        timestamp_s=current_t + frac * dt_step,
                    )
                    grounding_event = ge
                    land_hit_pt: Optional[Tuple[float, float]] = None
                    if env.coastline_mask is not None:
                        land_hit_pt = env.coastline_mask.segment_land_intersection_point(
                            p.lat, p.lon, chk_lat, chk_lon
                        )
                    if ge.is_grounded or land_hit_pt is not None:
                        if land_hit_pt is not None and not ge.is_grounded:
                            p.lat, p.lon = land_hit_pt
                        else:
                            p.lat, p.lon = chk_lat, chk_lon
                        p.trajectory.append((current_t + frac * dt_step, p.lat, p.lon))
                        p.state = ParticleState.GROUNDED_ON_REEF
                        p.terminal_info.update({
                            "cause": ge.cause if ge.is_grounded else "vector_coastline_grounding",
                            "water_depth_m": ge.water_depth_m,
                            "effective_depth_m": ge.effective_depth_m,
                            "time_hours": round((current_t + frac * dt_step) / 3600.0, 2),
                        })
                        break

                if p.state == ParticleState.GROUNDED_ON_REEF:
                    continue

                p.lat = next_lat
                p.lon = next_lon
                p.trajectory.append((current_t + dt_step, p.lat, p.lon))
                assert grounding_event is not None

                # 5. Dynamic Hull Stress Accumulation, Crossed-Sea Multiplier, Free-Surface Flooding & Crew State
                wave_steepness = (2.0 * math.pi * hs) / max(1.0, 9.80665 * (tp**2))
                cross_sea_mult = 1.0 + 0.18 * math.sin(math.radians(min(90.0, max(0.0, cross_sea_deg))))
                free_surface_mult = 1.0 + 0.30 * p.flooding_fraction
                stress_rate = (
                    (wind_speed / 15.0) ** 1.5
                    + (hs / 3.0) ** 2.0
                    + (wave_steepness * 50.0)
                ) * self.profile.structural_fatigue_rate * cross_sea_mult * free_surface_mult

                p.cumulative_stress += stress_rate * (dt_step / 3600.0)
                if self.psych_engine is None:
                    self._update_crew_state_machine(p, wind_speed, hs, current_t)
                self._update_flooding_dismasting_and_anchor(
                    p,
                    wind_speed,
                    hs,
                    grounding_event.water_depth_m,
                    dt_step,
                    flood_multiplier=psych_flood_mult,
                )

                # 6. Foundering Check: Dynamic Survival Model gated by progressive hull flooding & cargo buoyancy
                should_founder = False
                cargo_founder_mult = (
                    1.22
                    if self.profile.cargo_density_class == "dense_bullion_ore"
                    else (0.55 if self.profile.cargo_density_class == "light_buoyant" else 1.0)
                )
                if self.survival_model is not None:
                    macro_val = getattr(self.profile.macro_archetype, "value", str(self.profile.macro_archetype))
                    effective_freeboard = self.profile.effective_freeboard_at_flooding(p.flooding_fraction) * (
                        p.buoyancy_factor / 0.35
                    )
                    step_hazard = self.survival_model.predict_instantaneous_hazard(
                        hs_m=hs,
                        tp_s=tp,
                        wind_speed_ms=wind_speed,
                        freeboard_m=effective_freeboard,
                        cumulative_stress=p.cumulative_stress,
                        vessel_subtype=self.profile.class_name,
                        macro_archetype=macro_val,
                        dt_seconds=dt_step,
                    )
                    # Convert casualty-conditioned loss hazard into open-water progressive-flooding transition
                    damage_frac = min(1.0, max(0.0, p.cumulative_stress / max(1.0, p.stress_threshold)))
                    flood_gate = ((damage_frac - 0.42) / 0.58) ** 2 if damage_frac > 0.42 else 0.0
                    effective_hazard = step_hazard * flood_gate * cargo_founder_mult
                    stress_limit = p.stress_threshold / max(0.65, cargo_founder_mult ** 0.5)
                    if self.rng.random() < effective_hazard or p.cumulative_stress >= stress_limit:
                        should_founder = True
                        p.terminal_info["survival_hazard_step"] = round(effective_hazard, 6)
                else:
                    stress_limit = p.stress_threshold / max(0.65, cargo_founder_mult ** 0.5)
                    if p.cumulative_stress >= stress_limit:
                        should_founder = True

                if should_founder:
                    p.state = ParticleState.FOUNDERED
                    water_depth = grounding_event.water_depth_m
                    sps_lat_ref = p.lat
                    sps_lon_ref = p.lon
                    u_sps_surf, v_sps_surf = env.sample_ocean_current(
                        sps_lat_ref, sps_lon_ref, meander_shift_km=p.meander_shift_km
                    )
                    u_sps_surf += p.u_current_anom
                    v_sps_surf += p.v_current_anom

                    # Execute 3D water column descent tracking horizontal (x, y) glide & upslope collision (H4)
                    def _descent_current_fn(
                        x_m: float,
                        y_m: float,
                        z: float,
                        la0: float = sps_lat_ref,
                        lo0: float = sps_lon_ref,
                        us: float = u_sps_surf,
                        vs: float = v_sps_surf,
                    ) -> Tuple[float, float]:
                        dla, dlo = meters_to_lat_lon_offsets(x_m, y_m, la0)
                        if env.current_3d_grid is not None or env.current_source is not None:
                            return env.sample_deep_current_at_depth(
                                la0 + dla, lo0 + dlo, z, u_surface_override=us, v_surface_override=vs
                            )
                        return env.deep_current_u_m_s, env.deep_current_v_m_s

                    def _seafloor_depth_fn(
                        x_m: float,
                        y_m: float,
                        la0: float = sps_lat_ref,
                        lo0: float = sps_lon_ref,
                        d_fallback: float = water_depth,
                    ) -> float:
                        if env.bathymetry_source is None:
                            return max(10.0, d_fallback)
                        dla, dlo = meters_to_lat_lon_offsets(x_m, y_m, la0)
                        return max(2.0, env.sample_water_depth(la0 + dla, lo0 + dlo))

                    # Mid-water structural breakup on slender dense-ore/tanker steel hulls in deep water
                    hull_sec: Any = "intact"
                    if (
                        self.profile.is_modern
                        and self.profile.slenderness_ratio >= 6.4
                        and self.profile.cargo_density_class == "dense_bullion_ore"
                        and water_depth >= 250.0
                    ):
                        hull_sec = "heavy_stern" if (p.particle_id % 2 == 0) else "bow_section"
                    p.hull_section = hull_sec

                    # Heading-biased underwater pitch/glide envelope aligned with final drift/weathervane axis
                    glide_hdg: Optional[float] = None
                    if self.profile.glide_ratio > 0.0:
                        if math.hypot(vx_mid, vy_mid) > 0.05:
                            drift_az = (math.degrees(math.atan2(vx_mid, vy_mid)) + 360.0) % 360.0
                            axis_az = (drift_az + 180.0) % 360.0 if p.state == ParticleState.HEAVED_TO else drift_az
                            glide_hdg = float((axis_az + self.rng.normal(0.0, 52.0)) % 360.0)
                        else:
                            glide_hdg = float(self.rng.uniform(0.0, 360.0))

                    final_x_m, final_y_m, descent_time_s, _ = simulate_3d_descent(
                        sps_x_m=0.0,
                        sps_y_m=0.0,
                        seafloor_depth_m=max(10.0, water_depth),
                        profile=self.profile,
                        current_field_fn=_descent_current_fn,
                        glide_heading_deg=glide_hdg,
                        seafloor_depth_fn=_seafloor_depth_fn if env.bathymetry_source is not None else None,
                        hull_section=hull_sec,
                    )

                    d_seafloor_lat, d_seafloor_lon = meters_to_lat_lon_offsets(final_x_m, final_y_m, p.lat)
                    p.seafloor_lat = p.lat + d_seafloor_lat
                    p.seafloor_lon = p.lon + d_seafloor_lon

                    # Compute archaeological debris field using bottom current at touchdown site
                    u_bot, v_bot = env.sample_deep_current_at_depth(
                        p.seafloor_lat, p.seafloor_lon, max(10.0, water_depth)
                    )
                    p.debris_field = estimate_debris_field(
                        touchdown_lat=p.seafloor_lat,
                        touchdown_lon=p.seafloor_lon,
                        deep_current_u_m_s=u_bot,
                        deep_current_v_m_s=v_bot,
                        descent_duration_s=descent_time_s,
                        profile=self.profile,
                    )

                    p.terminal_info.update({
                        "cause": "dynamic_hull_stress_failure",
                        "sinking_depth_m": water_depth,
                        "descent_time_seconds": round(descent_time_s, 1),
                        "time_hours": round((current_t + dt_step) / 3600.0, 2),
                        "flooding_fraction": round(p.flooding_fraction, 3),
                        "is_dismasted": p.is_dismasted,
                        "hull_section": p.hull_section,
                    })
                    continue

        psych_summary = self.psych_engine.summarize_ensemble() if self.psych_engine is not None else None
        return ForwardSimulationResult(
            particles=particles,
            profile=self.profile,
            simulation_duration_hours=total_hours,
            dt_seconds=self.dt_seconds,
            psychology_summary=psych_summary,
        )
