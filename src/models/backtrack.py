"""Discrete Lagrangian reverse-time trajectory backtracker with Bayesian speed gating."""

from dataclasses import dataclass, field
import json
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.models.forward_drift import EnvironmentalConditions, ForwardSimulationResult
from src.modules.current import (
    OceanCurrentGrid,
    compute_total_surface_drift_current,
)
from src.modules.deep_water import simulate_3d_ascent_backtrack
from src.modules.extreme_event import (
    blend_cyclone_and_ambient_wind,
    cyclone_eye_distance_and_rmw_km,
)
from src.modules.stokes import compute_depth_averaged_stokes_drift
from src.modules.wind import perturb_wind_vector, step_ou_process, wind_speed_and_direction
from src.profiles.presets import SPANISH_GALLEON_1620
from src.profiles.vessel_class import VesselProfile
from src.utils.geo import (
    METERS_PER_DEGREE_LAT,
    knots_to_m_s,
    lat_lon_to_meters_offsets,
    meters_to_lat_lon_offsets,
)


@dataclass
class BacktrackParticle:
    """Individual particle traced backward through time from seafloor to surface origin."""

    particle_id: int
    seafloor_lat: float
    seafloor_lon: float
    seafloor_depth_m: float
    sps_lat: float
    sps_lon: float
    ascent_duration_s: float
    current_lat: float
    current_lon: float
    jibe_sign: int = 1
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)  # (t_elapsed_s, lat, lon)
    weight: float = 1.0
    is_valid: bool = True
    speed_clipped_steps: int = 0
    u_current_anom: float = 0.0
    v_current_anom: float = 0.0
    u_wind_anom: float = 0.0
    v_wind_anom: float = 0.0
    meander_shift_km: float = 0.0


@dataclass
class IntersectionResult:
    """Quantifies bi-directional Bayesian closure between forward drift and backtracker."""

    overlap_lat_min: float
    overlap_lat_max: float
    overlap_lon_min: float
    overlap_lon_max: float
    intersection_area_km2: float
    forward_area_km2: float
    backtrack_area_km2: float
    search_area_reduction_pct: float
    map_centroid_lat: float
    map_centroid_lon: float
    has_overlap: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_overlap": self.has_overlap,
            "overlap_bounds": {
                "lat_min": round(self.overlap_lat_min, 5),
                "lat_max": round(self.overlap_lat_max, 5),
                "lon_min": round(self.overlap_lon_min, 5),
                "lon_max": round(self.overlap_lon_max, 5),
            },
            "intersection_area_km2": round(self.intersection_area_km2, 2),
            "forward_area_km2": round(self.forward_area_km2, 2),
            "backtrack_area_km2": round(self.backtrack_area_km2, 2),
            "search_area_reduction_pct": round(self.search_area_reduction_pct, 2),
            "map_centroid_lat": round(self.map_centroid_lat, 5),
            "map_centroid_lon": round(self.map_centroid_lon, 5),
        }


@dataclass
class BacktrackSimulationResult:
    """Encapsulates reverse-time ensemble trajectories, SPS distribution, and metrics."""

    particles: List[BacktrackParticle]
    profile: VesselProfile
    total_backtrack_hours: float
    dt_seconds: float
    max_velocity_ms: float

    @property
    def total_count(self) -> int:
        return len(self.particles)

    @property
    def valid_particles(self) -> List[BacktrackParticle]:
        return [p for p in self.particles if p.is_valid]

    @property
    def mean_sps_coords(self) -> Tuple[float, float]:
        """Mean Surface Point of Sink (latitude, longitude)."""
        valid = self.valid_particles
        if not valid:
            return (0.0, 0.0)
        mean_lat = float(np.mean([p.sps_lat for p in valid]))
        mean_lon = float(np.mean([p.sps_lon for p in valid]))
        return mean_lat, mean_lon

    @property
    def mean_origin_coords(self) -> Tuple[float, float]:
        """Mean backtracked surface origin / LKP (latitude, longitude)."""
        valid = self.valid_particles
        if not valid:
            return (0.0, 0.0)
        mean_lat = float(np.mean([p.current_lat for p in valid]))
        mean_lon = float(np.mean([p.current_lon for p in valid]))
        return mean_lat, mean_lon

    def sps_spatial_covariance_m(self) -> Tuple[float, float, float]:
        """Compute spatial variance in meters (var_x, var_y, cov_xy) of the SPS ensemble."""
        valid = self.valid_particles
        if len(valid) < 2:
            return (0.0, 0.0, 0.0)

        ref_lat, ref_lon = self.mean_sps_coords
        dx_list = []
        dy_list = []
        for p in valid:
            dx, dy = lat_lon_to_meters_offsets(p.sps_lat, p.sps_lon, ref_lat, ref_lon)
            dx_list.append(dx)
            dy_list.append(dy)

        var_x = float(np.var(dx_list, ddof=1))
        var_y = float(np.var(dy_list, ddof=1))
        cov_xy = float(np.cov(dx_list, dy_list)[0, 1])
        return var_x, var_y, cov_xy

    def summary(self) -> Dict[str, Any]:
        """Summary statistics of the inverse backtrack simulation."""
        sps_lat, sps_lon = self.mean_sps_coords
        orig_lat, orig_lon = self.mean_origin_coords
        var_x, var_y, _ = self.sps_spatial_covariance_m()
        sps_spread_radius_m = math.sqrt(var_x + var_y) if (var_x + var_y) > 0 else 0.0

        total_clipped = sum(p.speed_clipped_steps for p in self.particles)

        return {
            "total_particles": self.total_count,
            "valid_particles": len(self.valid_particles),
            "total_backtrack_hours": self.total_backtrack_hours,
            "vessel_class": self.profile.class_name,
            "mean_sps_lat": round(sps_lat, 5),
            "mean_sps_lon": round(sps_lon, 5),
            "sps_spread_radius_m": round(sps_spread_radius_m, 1),
            "mean_origin_lat": round(orig_lat, 5),
            "mean_origin_lon": round(orig_lon, 5),
            "max_velocity_knots": round(self.max_velocity_ms * 1.94384, 1),
            "total_speed_clipped_steps": total_clipped,
        }

    def compute_intersection(
        self,
        forward_result: ForwardSimulationResult,
        target_stage: str = "auto",
    ) -> IntersectionResult:
        """Compute bi-directional Bayesian closure intersection with a forward drift simulation.

        Args:
            forward_result: Output from ForwardDriftSimulator.
            target_stage: 'auto', 'origin' (reconstructed LKP vs initial LKP),
                'sps' (seafloor-seeded ascent SPS vs forward terminal sites), or
                'downstream_to_wreck' (backtracked surface downstream clue origin vs forward terminal sites).
        """
        has_terminal = any(p.is_terminal for p in forward_result.particles)
        valid_bwd = self.valid_particles
        mean_seed_depth = (
            float(np.mean([p.seafloor_depth_m for p in valid_bwd])) if valid_bwd else 100.0
        )
        is_surface_clue = mean_seed_depth <= 2.5

        if target_stage == "downstream_to_wreck" or (target_stage == "auto" and has_terminal and is_surface_clue):
            src_particles = (
                [p for p in forward_result.particles if p.is_terminal]
                if has_terminal
                else forward_result.particles
            )
            fwd_lats = [p.seafloor_lat if p.seafloor_lat is not None else p.lat for p in src_particles]
            fwd_lons = [p.seafloor_lon if p.seafloor_lon is not None else p.lon for p in src_particles]
            bwd_lats = [p.current_lat for p in valid_bwd]
            bwd_lons = [p.current_lon for p in valid_bwd]
        elif target_stage == "sps" or (target_stage == "auto" and has_terminal):
            fwd_lats = [p.seafloor_lat if p.seafloor_lat is not None else p.lat for p in forward_result.particles if p.is_terminal]
            fwd_lons = [p.seafloor_lon if p.seafloor_lon is not None else p.lon for p in forward_result.particles if p.is_terminal]
            bwd_lats = [p.sps_lat for p in valid_bwd]
            bwd_lons = [p.sps_lon for p in valid_bwd]
        else:
            # Compare reconstructed origin estimates at t=0 against forward initial positions
            fwd_lats = [p.trajectory[0][1] if p.trajectory else p.lat for p in forward_result.particles]
            fwd_lons = [p.trajectory[0][2] if p.trajectory else p.lon for p in forward_result.particles]
            bwd_lats = [p.current_lat for p in valid_bwd]
            bwd_lons = [p.current_lon for p in valid_bwd]

        if not fwd_lats or not bwd_lats:
            raise ValueError("Both forward and backtrack results must have valid positions.")

        # Forward bounding box covering central 95% (2.5th to 97.5th percentiles)
        f_lat_min, f_lat_max = float(np.percentile(fwd_lats, 2.5)), float(np.percentile(fwd_lats, 97.5))
        f_lon_min, f_lon_max = float(np.percentile(fwd_lons, 2.5)), float(np.percentile(fwd_lons, 97.5))

        # Backtrack bounding box covering central 95%
        b_lat_min, b_lat_max = float(np.percentile(bwd_lats, 2.5)), float(np.percentile(bwd_lats, 97.5))
        b_lon_min, b_lon_max = float(np.percentile(bwd_lons, 2.5)), float(np.percentile(bwd_lons, 97.5))

        # Overlapping intersection bounds
        ov_lat_min = max(f_lat_min, b_lat_min)
        ov_lat_max = min(f_lat_max, b_lat_max)
        ov_lon_min = max(f_lon_min, b_lon_min)
        ov_lon_max = min(f_lon_max, b_lon_max)

        # Compute bounding areas in km^2 using the joint mean latitude as reference
        ref_lat = (float(np.mean(fwd_lats)) + float(np.mean(bwd_lats))) / 2.0
        cos_ref = max(0.01, abs(math.cos(math.radians(ref_lat))))
        km_per_lat = METERS_PER_DEGREE_LAT / 1000.0
        km_per_lon = (METERS_PER_DEGREE_LAT * cos_ref) / 1000.0

        fwd_area = max(0.1, (f_lat_max - f_lat_min) * km_per_lat * (f_lon_max - f_lon_min) * km_per_lon)
        bwd_area = max(0.1, (b_lat_max - b_lat_min) * km_per_lat * (b_lon_max - b_lon_min) * km_per_lon)

        has_overlap = ov_lat_max > ov_lat_min and ov_lon_max > ov_lon_min
        if has_overlap:
            inter_area = (ov_lat_max - ov_lat_min) * km_per_lat * (ov_lon_max - ov_lon_min) * km_per_lon
            centroid_lat = (ov_lat_min + ov_lat_max) / 2.0
            centroid_lon = (ov_lon_min + ov_lon_max) / 2.0
            sar_pct = max(0.0, min(99.0, (1.0 - (inter_area / fwd_area)) * 100.0))
        else:
            # Disjoint bounding boxes: report zero overlap and zero SAR instead of fabricating area
            inter_area = 0.0
            sar_pct = 0.0
            centroid_lat = (float(np.mean(fwd_lats)) + float(np.mean(bwd_lats))) / 2.0
            centroid_lon = (float(np.mean(fwd_lons)) + float(np.mean(bwd_lons))) / 2.0
            ov_lat_min = ov_lat_max = centroid_lat
            ov_lon_min = ov_lon_max = centroid_lon

        return IntersectionResult(
            overlap_lat_min=ov_lat_min,
            overlap_lat_max=ov_lat_max,
            overlap_lon_min=ov_lon_min,
            overlap_lon_max=ov_lon_max,
            intersection_area_km2=inter_area,
            forward_area_km2=fwd_area,
            backtrack_area_km2=bwd_area,
            search_area_reduction_pct=sar_pct,
            map_centroid_lat=centroid_lat,
            map_centroid_lon=centroid_lon,
            has_overlap=has_overlap,
        )

    def to_geojson(self) -> Dict[str, Any]:
        """Export backtracked SPS sites, reconstructed origins, and trajectory tracks."""
        features: List[Dict[str, Any]] = []

        for p in self.valid_particles:
            # 1. Surface Point of Sink point
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(p.sps_lon, 6), round(p.sps_lat, 6)],
                },
                "properties": {
                    "particle_id": p.particle_id,
                    "feature_type": "surface_point_of_sink",
                    "ascent_duration_s": round(p.ascent_duration_s, 1),
                },
            })

            # 2. Reconstructed origin point
            features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(p.current_lon, 6), round(p.current_lat, 6)],
                },
                "properties": {
                    "particle_id": p.particle_id,
                    "feature_type": "backtracked_origin_estimate",
                },
            })

            # 3. LineString trajectory
            if len(p.trajectory) > 1:
                coords = [[round(lon, 6), round(lat, 6)] for _, lat, lon in p.trajectory]
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": coords,
                    },
                    "properties": {
                        "particle_id": p.particle_id,
                        "feature_type": "reverse_trajectory_track",
                    },
                })

        return {"type": "FeatureCollection", "features": features}

    def to_geojson_str(self, indent: int = 2) -> str:
        """Export GeoJSON as formatted string."""
        return json.dumps(self.to_geojson(), indent=indent)


class ReverseLagrangianBacktracker:
    """Discrete Lagrangian reverse-time particle filter with Bayesian velocity constraints."""

    def __init__(
        self,
        profile: VesselProfile = SPANISH_GALLEON_1620,
        max_velocity_knots: float = 6.0,
        dt_seconds: float = 600.0,
        num_particles: int = 100,
        rng_seed: Optional[int] = 42,
    ) -> None:
        r"""Initialize the reverse-time Lagrangian backtracker.

        Args:
            profile: Hydrodynamic and aerodynamic vessel profile.
            max_velocity_knots: Physical speed limit ($V_{max} \le 6\text{ knots}$) to prune
                reverse-time numerical diffusion.
            dt_seconds: Reverse time step in seconds (default: 600 s = 10 min).
            num_particles: Number of Monte Carlo backtracker particles.
            rng_seed: Deterministic random seed.
        """
        self.profile = profile
        self.max_velocity_ms = knots_to_m_s(max_velocity_knots)
        self.dt_seconds = dt_seconds
        self.num_particles = num_particles
        self.rng = np.random.default_rng(rng_seed)

    def _compute_reverse_leeway_vector(
        self,
        u_wind: float,
        v_wind: float,
        jibe_sign: int,
    ) -> Tuple[float, float]:
        """Compute downwind and crosswind leeway velocity vector for negative time integration."""
        wind_speed, wind_dir_to = wind_speed_and_direction(u_wind, v_wind)
        if wind_speed == 0.0:
            return 0.0, 0.0

        dwl_speed = self.profile.downwind_leeway_slope * wind_speed + self.profile.downwind_leeway_offset

        cwl_slope = self.profile.crosswind_leeway_slope
        cwl_offset = self.profile.crosswind_leeway_offset
        divergence_deg = self.profile.crosswind_divergence_deg

        if cwl_slope > 0.0:
            cwl_speed = cwl_slope * wind_speed + cwl_offset
        else:
            cwl_speed = dwl_speed * math.tan(math.radians(divergence_deg))

        wind_rad = math.radians(wind_dir_to)
        u_leeway = dwl_speed * math.sin(wind_rad) + jibe_sign * cwl_speed * math.cos(wind_rad)
        v_leeway = dwl_speed * math.cos(wind_rad) - jibe_sign * cwl_speed * math.sin(wind_rad)
        return u_leeway, v_leeway

    def run(
        self,
        seafloor_lat: float,
        seafloor_lon: float,
        seafloor_depth_m: float,
        total_hours: float,
        env: EnvironmentalConditions,
        seafloor_uncertainty_m: float = 30.0,
        glide_heading_deg: Optional[float] = None,
        start_elapsed_hours: Optional[float] = None,
    ) -> BacktrackSimulationResult:
        """Execute reverse-time particle filter from seafloor resting site.

        1. Vertical Ascent: Traces particles backward through the water column
           from seafloor to surface (Surface Point of Sink) against deep currents and glide.
        2. Surface Reverse Drift: Integrates backward from SPS across surface
           wind, Ekman shear, and Stokes drift vectors while bounding reverse speed.

        Args:
            seafloor_lat: Known or estimated seafloor wreck latitude.
            seafloor_lon: Known or estimated seafloor wreck longitude.
            seafloor_depth_m: Seafloor depth in meters (must be > 0).
            total_hours: Duration in hours to backtrack in time.
            env: Environmental forcing conditions.
            seafloor_uncertainty_m: Standard deviation of initial wreck detection anomaly in meters.
            glide_heading_deg: Heading of hull glide (sampled randomly if None).

        Returns:
            BacktrackSimulationResult containing particle trajectories, SPS distribution,
            and Bayesian metrics.
        """
        if seafloor_depth_m <= 0:
            raise ValueError(f"seafloor_depth_m must be strictly positive, got {seafloor_depth_m}")
        if total_hours <= 0:
            raise ValueError(f"total_hours must be strictly positive, got {total_hours}")

        particles: List[BacktrackParticle] = []
        w_term = self.profile.effective_terminal_descent_rate()
        base_ascent_time_s = seafloor_depth_m / w_term

        # Vertical ascent backtrack from seafloor to Surface Point of Sink (SPS),
        # evaluating multi-depth currents at each particle's perturbed & horizontally evolving position (H4)
        for pid in range(self.num_particles):
            # Perturb seafloor coordinates within detection anomaly covariance
            p_dx = float(self.rng.normal(0.0, seafloor_uncertainty_m))
            p_dy = float(self.rng.normal(0.0, seafloor_uncertainty_m))
            p_dlat, p_dlon = meters_to_lat_lon_offsets(p_dx, p_dy, seafloor_lat)
            p_seafloor_lat = seafloor_lat + p_dlat
            p_seafloor_lon = seafloor_lon + p_dlon

            u_anom = 0.0
            v_anom = 0.0
            meander_km = (
                float(np.clip(self.rng.normal(0.0, 18.0), -34.0, 34.0))
                if getattr(env, "enable_meander_ensemble", False)
                else 0.0
            )
            if isinstance(env.current_source, OceanCurrentGrid):
                sig_u, sig_v = env.sample_eddy_std(p_seafloor_lat, p_seafloor_lon)
                u_anom = float(self.rng.normal(0.0, sig_u))
                v_anom = float(self.rng.normal(0.0, sig_v))

            u_surf_p, v_surf_p = env.sample_ocean_current(
                p_seafloor_lat, p_seafloor_lon, meander_shift_km=meander_km
            )
            u_surf_p += u_anom
            v_surf_p += v_anom

            def _particle_ascent_current_fn(
                x_m: float,
                y_m: float,
                z: float,
                la0: float = p_seafloor_lat,
                lo0: float = p_seafloor_lon,
                us: float = u_surf_p,
                vs: float = v_surf_p,
            ) -> Tuple[float, float]:
                dla, dlo = meters_to_lat_lon_offsets(x_m, y_m, la0)
                if env.current_3d_grid is not None or env.current_source is not None:
                    return env.sample_deep_current_at_depth(
                        la0 + dla, lo0 + dlo, z, u_surface_override=us, v_surface_override=vs
                    )
                return env.deep_current_u_m_s, env.deep_current_v_m_s

            # Sample glide heading if unconstrained
            p_glide_heading = (
                glide_heading_deg
                if glide_heading_deg is not None
                else float(self.rng.uniform(0.0, 360.0))
            )

            # Deep ascent displacement relative to particle's perturbed seafloor site (0, 0)
            ascent_dx, ascent_dy, ascent_t = simulate_3d_ascent_backtrack(
                seafloor_x_m=0.0,
                seafloor_y_m=0.0,
                seafloor_depth_m=seafloor_depth_m,
                profile=self.profile,
                current_field_fn=_particle_ascent_current_fn,
                glide_heading_deg=p_glide_heading,
                num_depth_steps=max(10, int(seafloor_depth_m / 20.0)),
            )

            sps_dlat, sps_dlon = meters_to_lat_lon_offsets(ascent_dx, ascent_dy, p_seafloor_lat)
            sps_lat = p_seafloor_lat + sps_dlat
            sps_lon = p_seafloor_lon + sps_dlon

            initial_jibe = 1 if self.rng.random() > 0.5 else -1

            p = BacktrackParticle(
                particle_id=pid,
                seafloor_lat=p_seafloor_lat,
                seafloor_lon=p_seafloor_lon,
                seafloor_depth_m=seafloor_depth_m,
                sps_lat=sps_lat,
                sps_lon=sps_lon,
                ascent_duration_s=ascent_t,
                current_lat=sps_lat,
                current_lon=sps_lon,
                jibe_sign=initial_jibe,
                trajectory=[(0.0, sps_lat, sps_lon)],
                u_current_anom=u_anom,
                v_current_anom=v_anom,
                meander_shift_km=meander_km,
            )
            particles.append(p)

        # Reverse surface drift integration from SPS backward in time
        total_seconds = total_hours * 3600.0
        remaining_surface_time_s = max(0.0, total_seconds - base_ascent_time_s)
        total_steps = int(math.ceil(remaining_surface_time_s / self.dt_seconds)) if remaining_surface_time_s > 0.0 else 0
        # C7.2: Surface drift begins at SPS timestamp (touchdown time minus ascent duration)
        ascent_h = (base_ascent_time_s / 3600.0) if seafloor_depth_m > 2.5 else 0.0
        t_start_h = (start_elapsed_hours - ascent_h) if start_elapsed_hours is not None else max(0.0, total_hours - ascent_h)
        ou_tau_s = 3.0 * 3600.0
        has_bathy_blocking = env.bathymetry_source is not None

        def _eval_fwd_vel(
            lat_q: float,
            lon_q: float,
            t_query_h: float,
            part: BacktrackParticle,
            u_wp: float,
            v_wp: float,
            cyc_ws: float,
            syn_hs: Optional[float] = None,
            syn_tp: Optional[float] = None,
            syn_wdir: Optional[float] = None,
        ) -> Tuple[float, float]:
            u_geo, v_geo = env.sample_ocean_current(lat_q, lon_q, meander_shift_km=part.meander_shift_km)
            u_res, v_res = env.sample_residual_velocity(
                lat=lat_q,
                lon=lon_q,
                u_clim=u_geo,
                v_clim=v_geo,
                is_surface_exposed=1,
                active_cyclone_wind_ms=cyc_ws,
            )
            _, u_tide, v_tide = env.sample_tides(lat_q, lon_q, elapsed_hours=t_query_h)
            u_curr, v_curr = compute_total_surface_drift_current(
                u_ocean_geostrophic=u_geo + u_res + u_tide + part.u_current_anom,
                v_ocean_geostrophic=v_geo + v_res + v_tide + part.v_current_anom,
                u10_wind=u_wp,
                v10_wind=v_wp,
                latitude_deg=lat_q,
                include_ekman=True,
                current_includes_clim_ekman=env.current_includes_clim_ekman,
            )
            hs_b = syn_hs if syn_hs is not None else env.wave_height_hs_m
            tp_b = syn_tp if syn_tp is not None else env.wave_period_tp_s
            wspd_b = math.hypot(u_wp, v_wp)
            if env.active_cyclone is not None and wspd_b > 15.0:
                hs_b = max(hs_b, min(14.5, 0.22 * wspd_b))
                tp_b = max(tp_b, min(15.0, 4.4 * (hs_b ** 0.42)))
                _, wdir_b = wind_speed_and_direction(u_wp, v_wp)
            elif syn_wdir is not None:
                wdir_b = syn_wdir
            elif env.wave_direction_deg is not None:
                wdir_b = env.wave_direction_deg
            else:
                _, wdir_b = wind_speed_and_direction(u_wp, v_wp)
            u_stokes, v_stokes = compute_depth_averaged_stokes_drift(
                wave_height_m=hs_b,
                peak_period_s=tp_b,
                draft_m=self.profile.draft_meters,
                wave_direction_deg=wdir_b,
            )
            u_leeway, v_leeway = self._compute_reverse_leeway_vector(u_wp, v_wp, part.jibe_sign)
            return u_curr + u_stokes + u_leeway, v_curr + v_stokes + v_leeway

        for step_idx in range(total_steps):
            prev_elapsed_s = step_idx * self.dt_seconds
            dt_step = min(self.dt_seconds, remaining_surface_time_s - prev_elapsed_s)
            if dt_step <= 1e-6:
                break
            t_elapsed_s = prev_elapsed_s + dt_step
            # Moving backward from t_start_h toward t_start_h - remaining_surface_time_h
            t_curr_h = t_start_h - (prev_elapsed_s / 3600.0)
            t_mid_h = t_curr_h - 0.5 * (dt_step / 3600.0)

            for p in particles:
                if isinstance(env.current_source, OceanCurrentGrid):
                    sig_u, sig_v = env.sample_eddy_std(p.current_lat, p.current_lon)
                    p.u_current_anom = step_ou_process(p.u_current_anom, dt_step, ou_tau_s, sig_u, rng=self.rng)
                    p.v_current_anom = step_ou_process(p.v_current_anom, dt_step, ou_tau_s, sig_v, rng=self.rng)

                # 1. Sample time-varying synoptic wind/swell with radial cyclone blending & correlated wind OU
                u_syn, v_syn, syn_hs, syn_tp, syn_wdir, _ = env.sample_synoptic_wind_and_waves(t_curr_h)
                u_wind = u_syn
                v_wind = v_syn
                cyc_wspd = 0.0
                if env.active_cyclone is not None:
                    u_cyc, v_cyc, _ = env.sample_cyclone_wind(p.current_lat, p.current_lon, elapsed_hours=t_curr_h)
                    cyc_wspd = math.hypot(u_cyc, v_cyc)
                    eye_info = cyclone_eye_distance_and_rmw_km(
                        env.active_cyclone, p.current_lat, p.current_lon, elapsed_hours=t_curr_h
                    )
                    if eye_info is not None:
                        u_wind, v_wind = blend_cyclone_and_ambient_wind(
                            u_syn, v_syn, u_cyc, v_cyc, eye_info[0], eye_info[1]
                        )

                base_wspd = math.hypot(u_wind, v_wind)
                if base_wspd > 1.0:
                    w_sig = min(3.5, 0.08 * base_wspd)
                    p.u_wind_anom = step_ou_process(p.u_wind_anom, dt_step, ou_tau_s, w_sig, rng=self.rng)
                    p.v_wind_anom = step_ou_process(p.v_wind_anom, dt_step, ou_tau_s, w_sig, rng=self.rng)

                u_wind_pert, v_wind_pert = perturb_wind_vector(
                    u_wind + p.u_wind_anom,
                    v_wind + p.v_wind_anom,
                    turbulence_intensity=0.10,
                    dt_seconds=dt_step,
                    rng=self.rng,
                )
                gust_du = u_wind_pert - u_wind
                gust_dv = v_wind_pert - v_wind

                # 2. RK2 (Midpoint) Reverse Step
                u_fwd1, v_fwd1 = _eval_fwd_vel(
                    p.current_lat,
                    p.current_lon,
                    t_curr_h,
                    p,
                    u_wind_pert,
                    v_wind_pert,
                    cyc_wspd,
                    syn_hs=syn_hs,
                    syn_tp=syn_tp,
                    syn_wdir=syn_wdir,
                )
                spd1 = math.hypot(u_fwd1, v_fwd1)
                if spd1 > self.max_velocity_ms:
                    sc1 = self.max_velocity_ms / spd1
                    u_fwd1 *= sc1
                    v_fwd1 *= sc1

                mid_dlat, mid_dlon = meters_to_lat_lon_offsets(
                    -0.5 * u_fwd1 * dt_step, -0.5 * v_fwd1 * dt_step, p.current_lat
                )
                mid_lat = p.current_lat + mid_dlat
                mid_lon = p.current_lon + mid_dlon

                u_syn_m, v_syn_m, syn_hs_m, syn_tp_m, syn_wdir_m, _ = env.sample_synoptic_wind_and_waves(t_mid_h)
                if env.active_cyclone is not None:
                    u_cm, v_cm, _ = env.sample_cyclone_wind(mid_lat, mid_lon, elapsed_hours=t_mid_h)
                    cyc_wspd_m = math.hypot(u_cm, v_cm)
                    eye_mid = cyclone_eye_distance_and_rmw_km(env.active_cyclone, mid_lat, mid_lon, elapsed_hours=t_mid_h)
                    if eye_mid is not None:
                        u_bm, v_bm = blend_cyclone_and_ambient_wind(
                            u_syn_m, v_syn_m, u_cm, v_cm, eye_mid[0], eye_mid[1]
                        )
                    else:
                        u_bm, v_bm = u_syn_m, v_syn_m
                    u_wm = u_bm + gust_du
                    v_wm = v_bm + gust_dv
                elif getattr(env, "subdaily_wind_series", None) is not None:
                    u_wm = u_syn_m + gust_du
                    v_wm = v_syn_m + gust_dv
                    cyc_wspd_m = cyc_wspd
                else:
                    u_wm, v_wm, cyc_wspd_m = u_wind_pert, v_wind_pert, cyc_wspd

                u_fwd, v_fwd = _eval_fwd_vel(
                    mid_lat,
                    mid_lon,
                    t_mid_h,
                    p,
                    u_wm,
                    v_wm,
                    cyc_wspd_m,
                    syn_hs=syn_hs_m,
                    syn_tp=syn_tp_m,
                    syn_wdir=syn_wdir_m,
                )

                # 3. Bayesian Speed Bounding (clip reverse vector to V_max)
                fwd_speed = math.hypot(u_fwd, v_fwd)
                if fwd_speed > self.max_velocity_ms:
                    scale = self.max_velocity_ms / fwd_speed
                    u_fwd *= scale
                    v_fwd *= scale
                    p.speed_clipped_steps += 1

                # 4. Negative time step with full vector coastline land-blocking (C8: no <80 m depth skip)
                dx_step_m = -u_fwd * dt_step
                dy_step_m = -v_fwd * dt_step
                dlat_deg, dlon_deg = meters_to_lat_lon_offsets(dx_step_m, dy_step_m, p.current_lat)
                cand_lat = p.current_lat + dlat_deg
                cand_lon = p.current_lon + dlon_deg

                cur_depth = env.sample_water_depth(p.current_lat, p.current_lon) if has_bathy_blocking else 0.0
                if env.coastline_mask is not None:
                    cur_on_land = env.coastline_mask.is_land(p.current_lat, p.current_lon)
                    if not cur_on_land:
                        if env.coastline_mask.segment_crosses_land(p.current_lat, p.current_lon, cand_lat, cand_lon):
                            if not env.coastline_mask.segment_crosses_land(
                                p.current_lat, p.current_lon, cand_lat, p.current_lon
                            ):
                                cand_lon = p.current_lon
                            elif not env.coastline_mask.segment_crosses_land(
                                p.current_lat, p.current_lon, p.current_lat, cand_lon
                            ):
                                cand_lat = p.current_lat
                            else:
                                cand_lat, cand_lon = p.current_lat, p.current_lon
                    else:
                        # Beach-seeded survivor clue: allow stepping seaward off land, block stepping deeper inland
                        if env.coastline_mask.is_land(cand_lat, cand_lon):
                            if not env.coastline_mask.is_land(cand_lat, p.current_lon):
                                cand_lon = p.current_lon
                            elif not env.coastline_mask.is_land(p.current_lat, cand_lon):
                                cand_lat = p.current_lat
                            elif has_bathy_blocking and env.sample_water_depth(cand_lat, cand_lon) <= cur_depth:
                                cand_lat, cand_lon = p.current_lat, p.current_lon

                if has_bathy_blocking:
                    cand_depth = env.sample_water_depth(cand_lat, cand_lon)
                    if cand_depth <= 0.0 and (cur_depth > 0.0 or cand_depth <= cur_depth):
                        lat_only_d = env.sample_water_depth(cand_lat, p.current_lon)
                        lon_only_d = env.sample_water_depth(p.current_lat, cand_lon)
                        if lat_only_d > max(0.0, cur_depth if cur_depth <= 0.0 else 0.0):
                            cand_lon = p.current_lon
                        elif lon_only_d > max(0.0, cur_depth if cur_depth <= 0.0 else 0.0):
                            cand_lat = p.current_lat
                        else:
                            cand_lat, cand_lon = p.current_lat, p.current_lon

                p.current_lat = cand_lat
                p.current_lon = cand_lon
                p.trajectory.append((t_elapsed_s, p.current_lat, p.current_lon))

                # Stochastic jibe tack switching in reverse time
                jibe_rate = self.profile.jibe_probability_per_hour / 3600.0
                if self.rng.random() < (1.0 - math.exp(-jibe_rate * dt_step)):
                    p.jibe_sign *= -1

        return BacktrackSimulationResult(
            particles=particles,
            profile=self.profile,
            total_backtrack_hours=total_hours,
            dt_seconds=self.dt_seconds,
            max_velocity_ms=self.max_velocity_ms,
        )
