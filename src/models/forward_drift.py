"""Forward Monte Carlo Lagrangian drift engine and crew behavioral state machine."""

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

from src.agents.schemas import EpistemicPrior
from src.models.debris_field import DebrisField, estimate_debris_field
from src.modules.collision import BathymetricGrid, check_particle_grounding
from src.modules.current import (
    OceanCurrentGrid,
    compute_total_surface_drift_current,
    interpolate_current_with_depth,
)
from src.modules.deep_water import simulate_3d_descent
from src.modules.extreme_event import StormTrack, TropicalCyclone
from src.modules.stokes import compute_stokes_drift_vector
from src.modules.tides import evaluate_tidal_state
from src.modules.wind import perturb_wind_vector, step_ou_process, wind_speed_and_direction
from src.profiles.presets import SPANISH_GALLEON_1620
from src.profiles.vessel_class import VesselProfile
from src.utils.geo import meters_to_lat_lon_offsets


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
    current_source: Optional[Union[OceanCurrentGrid, Callable[[float, float], Tuple[float, float]]]] = None
    month: Optional[int] = None
    drift_residual_corrector: Optional[Any] = None
    active_cyclone: Optional[Union[TropicalCyclone, StormTrack]] = None
    deep_current_u_m_s: float = 0.05
    deep_current_v_m_s: float = -0.02

    @property
    def current_includes_clim_ekman(self) -> bool:
        """True when current_source embeds climatological Ekman transport (e.g. AOML drifters)."""
        return bool(getattr(self.current_source, "includes_climatological_ekman", False))

    def sample_water_depth(self, lat: float, lon: float) -> float:
        """Sample local water depth in meters (<= 0 indicates dry land)."""
        if isinstance(self.bathymetry_source, BathymetricGrid):
            return float(self.bathymetry_source.sample_depth_bilinear(lat, lon))
        if callable(self.bathymetry_source):
            return float(self.bathymetry_source(lat, lon))
        return float(self.water_depth_m)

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

    def sample_ocean_current(self, lat: float, lon: float) -> Tuple[float, float]:
        """Sample background ocean current (u, v) in m/s at (lat, lon)."""
        if self.current_source is None:
            return self.u_ocean_current_m_s, self.v_ocean_current_m_s
        if isinstance(self.current_source, OceanCurrentGrid):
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
            d_n = self.bathymetry_source.sample_depth_bilinear(lat + 0.02, lon)
            d_s = self.bathymetry_source.sample_depth_bilinear(lat - 0.02, lon)
            d_e = self.bathymetry_source.sample_depth_bilinear(lat, lon + 0.02)
            d_w = self.bathymetry_source.sample_depth_bilinear(lat, lon - 0.02)
            dz_dy = (d_n - d_s) / (0.04 * 111320.0)
            dz_dx = (d_e - d_w) / max(100.0, 0.04 * 111320.0 * math.cos(math.radians(lat)))
            slope_deg = math.degrees(math.atan(math.hypot(dz_dx, dz_dy)))
            dist_coast_km = min(400.0, max(1.0, local_depth * 0.08))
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
    ) -> None:
        self.profile = profile
        self.prior = prior
        self.survival_model = survival_model
        self.dt_seconds = dt_seconds
        self.num_particles = num_particles
        self.enable_crew_behavior = enable_crew_behavior
        self.initial_damage_fraction = max(0.0, min(0.90, float(initial_damage_fraction)))
        self.rng = np.random.default_rng(rng_seed)

    def _initialize_particles(
        self, lkp_lat: float, lkp_lon: float
    ) -> List[DriftParticle]:
        """Seed initial particle swarm around LKP using epistemic prior covariance."""
        particles: List[DriftParticle] = []

        for pid in range(self.num_particles):
            if self.prior is not None:
                p_lat, p_lon = self.prior.sample_initial_position(lkp_lat, lkp_lon, rng=self.rng)
            else:
                # Default 2-nautical-mile perturbation
                d_lat, d_lon = meters_to_lat_lon_offsets(
                    float(self.rng.normal(0.0, 3704.0)),
                    float(self.rng.normal(0.0, 3704.0)),
                    lkp_lat,
                )
                p_lat, p_lon = lkp_lat + d_lat, lkp_lon + d_lon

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

        # Downwind leeway component (DWL)
        dwl_slope = self.profile.downwind_leeway_slope
        dwl_offset = self.profile.downwind_leeway_offset

        # State machine adjustments to leeway:
        # If HEAVED_TO, crew heads vessel into wind; downwind leeway drops by ~50%
        if particle.state == ParticleState.HEAVED_TO:
            dwl_slope *= 0.50
        elif particle.state == ParticleState.SAILING_DAMAGED:
            # Under jury rig, ship is partially steered
            dwl_slope *= 0.75

        dwl_speed = dwl_slope * wind_speed + dwl_offset

        # Crosswind leeway component (CWL)
        cwl_slope = self.profile.crosswind_leeway_slope
        cwl_offset = self.profile.crosswind_leeway_offset
        divergence_deg = self.profile.crosswind_divergence_deg

        if particle.state == ParticleState.HEAVED_TO:
            divergence_deg *= 0.5

        if cwl_slope > 0.0:
            cwl_speed = cwl_slope * wind_speed + cwl_offset
            if particle.state == ParticleState.HEAVED_TO:
                cwl_speed *= 0.5
        else:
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

        # 1. SAILING_DAMAGED -> HEAVED_TO: Triggered if wind > 20 m/s or wave > 4.5m
        if particle.state == ParticleState.SAILING_DAMAGED:
            if wind_speed > 20.0 or wave_height > 4.5:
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
    ) -> Tuple[float, float, float, float, float]:
        """Compute total surface velocity (vx, vy), local (hs, tp), and tide height at (lat, lon, t)."""
        wind_speed = math.hypot(u_wind_pert, v_wind_pert)
        hs = env.wave_height_hs_m
        tp = env.wave_period_tp_s
        if env.active_cyclone is not None and wind_speed > 15.0:
            hs = max(hs, min(14.5, 0.22 * wind_speed))
            tp = max(tp, min(14.0, 0.26 * wind_speed))
            _, wave_dir = wind_speed_and_direction(u_wind_pert, v_wind_pert)
        elif env.wave_direction_deg is not None:
            wave_dir = env.wave_direction_deg
        else:
            _, wave_dir = wind_speed_and_direction(u_wind_pert, v_wind_pert)

        u_stokes, v_stokes = compute_stokes_drift_vector(
            wave_height_m=hs,
            peak_period_s=tp,
            wave_direction_deg=wave_dir,
        )

        u_geo, v_geo = env.sample_ocean_current(lat, lon)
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
        return u_curr + u_stokes + u_leeway, v_curr + v_stokes + v_leeway, hs, tp, tide_h

    def run(
        self,
        lkp_lat: float,
        lkp_lon: float,
        total_hours: float,
        env: EnvironmentalConditions,
    ) -> ForwardSimulationResult:
        """Execute ensemble Monte Carlo simulation forward in time using RK2 midpoint integration."""
        particles = self._initialize_particles(lkp_lat, lkp_lon)
        for p in particles:
            if self.prior is not None and isinstance(env.active_cyclone, StormTrack):
                p.t_offset_hours = self.prior.sample_temporal_offset_hours(
                    rng=self.rng,
                    max_abs_hours=max(0.5, 0.25 * total_hours),
                )
            if isinstance(env.current_source, OceanCurrentGrid):
                sig_u, sig_v = env.sample_eddy_std(p.lat, p.lon)
                p.u_current_anom = float(self.rng.normal(0.0, sig_u))
                p.v_current_anom = float(self.rng.normal(0.0, sig_v))

        total_seconds = total_hours * 3600.0
        num_steps = int(total_seconds / self.dt_seconds)
        ou_tau_s = 3.0 * 3600.0  # 3-hour synoptic/mesoscale correlation timescale

        for step in range(num_steps):
            current_t = step * self.dt_seconds
            elapsed_h_base = current_t / 3600.0

            for p in particles:
                if p.is_terminal:
                    continue

                t_h = elapsed_h_base + p.t_offset_hours

                # Advance temporally correlated OU eddy current anomaly
                if isinstance(env.current_source, OceanCurrentGrid):
                    sig_u, sig_v = env.sample_eddy_std(p.lat, p.lon)
                    p.u_current_anom = step_ou_process(p.u_current_anom, self.dt_seconds, ou_tau_s, sig_u, rng=self.rng)
                    p.v_current_anom = step_ou_process(p.v_current_anom, self.dt_seconds, ou_tau_s, sig_v, rng=self.rng)

                # 1. Environmental Winds & Moving Hurricane Evaluation
                u_wind = env.u10_wind_m_s
                v_wind = env.v10_wind_m_s
                cyc_wspd = 0.0
                if env.active_cyclone is not None:
                    u_cyc, v_cyc, _ = env.sample_cyclone_wind(p.lat, p.lon, elapsed_hours=t_h)
                    cyc_wspd = math.hypot(u_cyc, v_cyc)
                    u_wind += u_cyc
                    v_wind += v_cyc

                # Correlated synoptic wind anomaly + Weibull gust turbulence
                base_wspd = math.hypot(u_wind, v_wind)
                if base_wspd > 1.0:
                    w_sig = min(3.5, 0.08 * base_wspd)
                    p.u_wind_anom = step_ou_process(p.u_wind_anom, self.dt_seconds, ou_tau_s, w_sig, rng=self.rng)
                    p.v_wind_anom = step_ou_process(p.v_wind_anom, self.dt_seconds, ou_tau_s, w_sig, rng=self.rng)

                u_wind_pert, v_wind_pert = perturb_wind_vector(
                    u10=u_wind + p.u_wind_anom,
                    v10=v_wind + p.v_wind_anom,
                    turbulence_intensity=0.10,
                    rng=self.rng,
                )
                wind_speed = math.hypot(u_wind_pert, v_wind_pert)

                # 2. Stochastic Jibe Switching
                jibe_rate = self.profile.jibe_probability_per_hour / 3600.0
                if self.rng.random() < (1.0 - math.exp(-jibe_rate * self.dt_seconds)):
                    p.jibe_sign *= -1

                # 3. RK2 (Midpoint) Spatial Step
                vx1, vy1, hs, tp, tide_h = self._evaluate_surface_velocity(
                    p.lat, p.lon, t_h, p, env, u_wind_pert, v_wind_pert, cyc_wspd
                )
                mid_dlat, mid_dlon = meters_to_lat_lon_offsets(
                    0.5 * vx1 * self.dt_seconds, 0.5 * vy1 * self.dt_seconds, p.lat
                )
                mid_lat = p.lat + mid_dlat
                mid_lon = p.lon + mid_dlon

                t_mid_h = t_h + 0.5 * (self.dt_seconds / 3600.0)
                if env.active_cyclone is not None:
                    u_cm, v_cm, _ = env.sample_cyclone_wind(mid_lat, mid_lon, elapsed_hours=t_mid_h)
                    u_wm_pert = u_wind_pert + (u_cm - (u_wind - env.u10_wind_m_s))
                    v_wm_pert = v_wind_pert + (v_cm - (v_wind - env.v10_wind_m_s))
                    cyc_wspd_mid = math.hypot(u_cm, v_cm)
                else:
                    u_wm_pert, v_wm_pert, cyc_wspd_mid = u_wind_pert, v_wind_pert, cyc_wspd

                vx_mid, vy_mid, hs_mid, tp_mid, tide_h_mid = self._evaluate_surface_velocity(
                    mid_lat, mid_lon, t_mid_h, p, env, u_wm_pert, v_wm_pert, cyc_wspd_mid
                )
                hs, tp, tide_h = hs_mid, tp_mid, tide_h_mid

                dx_m = vx_mid * self.dt_seconds
                dy_m = vy_mid * self.dt_seconds
                d_lat, d_lon = meters_to_lat_lon_offsets(dx_m, dy_m, p.lat)
                next_lat = p.lat + d_lat
                next_lon = p.lon + d_lon

                # 4. Sub-step Bathymetric Reef Collision Check (prevents jumping narrow reefs)
                bathymetry_source = env.bathymetry_source if env.bathymetry_source is not None else env.water_depth_m
                grounding_event = None
                for frac in (0.5, 1.0):
                    chk_lat = p.lat + frac * d_lat
                    chk_lon = p.lon + frac * d_lon
                    ge = check_particle_grounding(
                        lat=chk_lat,
                        lon=chk_lon,
                        vessel_draft_m=self.profile.draft_meters,
                        bathymetry_source=bathymetry_source,
                        tide_height_m=tide_h,
                        wave_height_m=hs,
                        timestamp_s=current_t + frac * self.dt_seconds,
                    )
                    grounding_event = ge
                    if ge.is_grounded:
                        p.lat = chk_lat
                        p.lon = chk_lon
                        p.trajectory.append((current_t + frac * self.dt_seconds, p.lat, p.lon))
                        p.state = ParticleState.GROUNDED_ON_REEF
                        p.terminal_info = {
                            "cause": ge.cause,
                            "water_depth_m": ge.water_depth_m,
                            "effective_depth_m": ge.effective_depth_m,
                            "time_hours": round((current_t + frac * self.dt_seconds) / 3600.0, 2),
                        }
                        break

                if p.state == ParticleState.GROUNDED_ON_REEF:
                    continue

                p.lat = next_lat
                p.lon = next_lon
                p.trajectory.append((current_t + self.dt_seconds, p.lat, p.lon))
                assert grounding_event is not None

                # 5. Dynamic Hull Stress Accumulation & Crew State Machine
                wave_steepness = (2.0 * math.pi * hs) / max(1.0, 9.80665 * (tp**2))
                stress_rate = (
                    (wind_speed / 15.0) ** 1.5
                    + (hs / 3.0) ** 2.0
                    + (wave_steepness * 50.0)
                ) * self.profile.structural_fatigue_rate

                p.cumulative_stress += stress_rate * (self.dt_seconds / 3600.0)
                self._update_crew_state_machine(p, wind_speed, hs, current_t)

                # 6. Foundering Check: Dynamic Survival Model or Structural Stress Threshold
                should_founder = False
                if self.survival_model is not None:
                    macro_val = getattr(self.profile.macro_archetype, "value", str(self.profile.macro_archetype))
                    effective_freeboard = self.profile.freeboard_meters * (p.buoyancy_factor / 0.35)
                    step_hazard = self.survival_model.predict_instantaneous_hazard(
                        hs_m=hs,
                        tp_s=tp,
                        wind_speed_ms=wind_speed,
                        freeboard_m=effective_freeboard,
                        cumulative_stress=p.cumulative_stress,
                        vessel_subtype=self.profile.class_name,
                        macro_archetype=macro_val,
                        dt_seconds=self.dt_seconds,
                    )
                    damage_frac = min(1.0, max(0.0, p.cumulative_stress / max(1.0, p.stress_threshold)))
                    flood_gate = ((damage_frac - 0.45) / 0.55) ** 2 if damage_frac > 0.45 else 0.0
                    effective_hazard = step_hazard * flood_gate
                    if self.rng.random() < effective_hazard or p.cumulative_stress >= p.stress_threshold:
                        should_founder = True
                        p.terminal_info["survival_hazard_step"] = round(effective_hazard, 6)
                else:
                    if p.cumulative_stress >= p.stress_threshold:
                        should_founder = True

                if should_founder:
                    p.state = ParticleState.FOUNDERED
                    water_depth = grounding_event.water_depth_m

                    # Execute 3D water column descent down to seafloor (with symmetric stochastic glide)
                    if env.current_source is not None:
                        u_sps_surf, v_sps_surf = env.sample_ocean_current(p.lat, p.lon)
                        u_sps_surf += p.u_current_anom
                        v_sps_surf += p.v_current_anom

                        def _descent_current_fn(
                            _x: float,
                            _y: float,
                            z: float,
                            us: float = u_sps_surf,
                            vs: float = v_sps_surf,
                        ) -> Tuple[float, float]:
                            return interpolate_current_with_depth(
                                depth_m=z,
                                u_surface=us,
                                v_surface=vs,
                                u_deep=env.deep_current_u_m_s,
                                v_deep=env.deep_current_v_m_s,
                            )
                    else:
                        def _descent_current_fn(_x: float, _y: float, _z: float) -> Tuple[float, float]:
                            return env.deep_current_u_m_s, env.deep_current_v_m_s

                    glide_hdg = float(self.rng.uniform(0.0, 360.0)) if self.profile.glide_ratio > 0.0 else None
                    final_x_m, final_y_m, descent_time_s, _ = simulate_3d_descent(
                        sps_x_m=0.0,
                        sps_y_m=0.0,
                        seafloor_depth_m=max(10.0, water_depth),
                        profile=self.profile,
                        current_field_fn=_descent_current_fn,
                        glide_heading_deg=glide_hdg,
                    )

                    d_seafloor_lat, d_seafloor_lon = meters_to_lat_lon_offsets(final_x_m, final_y_m, p.lat)
                    p.seafloor_lat = p.lat + d_seafloor_lat
                    p.seafloor_lon = p.lon + d_seafloor_lon

                    # Compute archaeological debris field
                    p.debris_field = estimate_debris_field(
                        touchdown_lat=p.seafloor_lat,
                        touchdown_lon=p.seafloor_lon,
                        deep_current_u_m_s=env.deep_current_u_m_s,
                        deep_current_v_m_s=env.deep_current_v_m_s,
                        descent_duration_s=descent_time_s,
                        profile=self.profile,
                    )

                    p.terminal_info.update({
                        "cause": "dynamic_hull_stress_failure",
                        "sinking_depth_m": water_depth,
                        "descent_time_seconds": round(descent_time_s, 1),
                        "time_hours": round((current_t + self.dt_seconds) / 3600.0, 2),
                    })
                    continue

        return ForwardSimulationResult(
            particles=particles,
            profile=self.profile,
            simulation_duration_hours=total_hours,
            dt_seconds=self.dt_seconds,
        )
