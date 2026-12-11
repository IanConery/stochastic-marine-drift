"""Trainable physics-informed inverse backtracking model calibrated on paired found shipwrecks.

Trains on real discovered Caribbean & Western Atlantic shipwrecks that pair confirmed seafloor
resting coordinates with independently documented sinking (SPS) or Last Known Position (LKP)
coordinates, vessel physical dimensions (above-water windage/sail area, below-water keel area,
and displacement mass), and historical NOAA environmental conditions.

Using universal nondimensional hull parameters — specifically the aerodynamic-to-hydrodynamic
windage ratio sqrt(A_above / A_below) and mass/depth scaling — parameters learned on well-documented
20th-century wrecks transfer physically to 16th-19th century wooden sailing vessels.

Provides three coupled capabilities for missing-shipwreck search:
  A. Empirical leeway & descent parameter calibration transferable across vessel eras.
  B. Closed-loop forward verification: evaluates candidate seafloor grid points backward through
     the trained inverse model and scores consistency with the historical LKP/SPS prior.
  C. Leave-One-Wreck-Out Cross-Validation (LOOCV) calibrated uncertainty envelopes.
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from src.modules.data_loaders import (
    DEFAULT_CURRENTS_PATH,
    DEFAULT_ETOPO_PATH,
    DEFAULT_IBTRACS_PATH,
    build_ibtracs_storm_track,
    ibtracs_row_to_cyclone,
    load_etopo_bathymetry,
    load_ibtracs_tracks,
    load_ocean_currents,
    resolve_best_bathymetry_path,
    resolve_data_path,
)
from src.modules.eddy_currents import HistoricalEddyCurrentProvider
from src.modules.extreme_event import (
    blend_cyclone_and_ambient_wind,
    cyclone_eye_distance_and_rmw_km,
)
from src.modules.paleoclimate import (
    calibration_fix_precision_weight,
    paleo_western_boundary_current_scale,
)
from src.modules.reanalysis import HistoricalReanalysisProvider
from src.profiles.presets import profile_from_physical_dimensions
from src.profiles.vessel_class import RigType, VesselProfile
from src.utils.geo import METERS_PER_DEGREE_LAT, haversine_distance_m, lat_lon_to_meters_offsets

DEFAULT_PAIRED_WRECKS_PATH = "data/paired_found_wrecks.json"
DEFAULT_INVERSE_MODEL_PATH = "data/processed/inverse_backtracker_model.pkl"


@dataclass(frozen=True)
class PairedFoundWreck:
    """Verified found shipwreck record pairing seafloor resting site with archival SPS/LKP."""

    wreck_id: str
    vessel_name: str
    year: int
    loss_date_iso: Optional[str]
    era_group: str  # "modern_20c" or "historical_pre1900"
    anchor_type: str  # "sps" or "lkp"
    anchor_lat: float
    anchor_lon: float
    anchor_source: str
    resting_lat: float
    resting_lon: float
    resting_source: str
    water_depth_m: float
    drift_hours_est: float
    profile: VesselProfile
    u10_wind_m_s: Optional[float] = None
    v10_wind_m_s: Optional[float] = None
    benchmark_role: str = "calibration"
    reanalysis_wind_source: Optional[str] = None

    @property
    def observed_reverse_offset_m(self) -> Tuple[float, float]:
        """Observed reverse displacement (dx_east_m, dy_north_m) from resting site -> anchor."""
        return lat_lon_to_meters_offsets(
            self.anchor_lat, self.anchor_lon, self.resting_lat, self.resting_lon
        )


def load_paired_found_wrecks(
    json_path: str | Path = DEFAULT_PAIRED_WRECKS_PATH,
) -> List[PairedFoundWreck]:
    """Load provenance-cited paired found shipwrecks and instantiate universal VesselProfiles."""
    path = resolve_data_path(json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", payload) if isinstance(payload, dict) else payload

    wrecks: List[PairedFoundWreck] = []
    for r in rows:
        rig = RigType(str(r.get("rig_type", "unmasted_power")).lower())
        prof = profile_from_physical_dimensions(
            class_name=str(r["wreck_id"]),
            length_m=float(r["length_m"]),
            beam_m=float(r["beam_m"]),
            draft_m=float(r["draft_m"]),
            freeboard_m=float(r["freeboard_m"]),
            displacement_tonnes=float(r["displacement_tonnes"]),
            superstructure_or_rig_height_m=float(r.get("superstructure_or_rig_height_m", 8.0)),
            rig_solidity=float(r.get("rig_solidity", 0.45)),
            hull_material=r.get("hull_material", "steel"),
            is_modern=bool(r.get("is_modern", True)),
            mast_count=int(r.get("mast_count", 0)),
            rig_type=rig,
        )
        wrecks.append(
            PairedFoundWreck(
                wreck_id=str(r["wreck_id"]),
                vessel_name=str(r["vessel_name"]),
                year=int(r["year"]),
                loss_date_iso=r.get("loss_date_iso"),
                era_group=str(r.get("era_group", "modern_20c")),
                anchor_type=str(r.get("anchor_type", "sps")).lower(),
                anchor_lat=float(r["anchor_lat"]),
                anchor_lon=float(r["anchor_lon"]),
                anchor_source=str(r.get("anchor_source", "")),
                resting_lat=float(r["resting_lat"]),
                resting_lon=float(r["resting_lon"]),
                resting_source=str(r.get("resting_source", "")),
                water_depth_m=float(r["water_depth_m"]),
                drift_hours_est=float(r.get("drift_hours_est", 0.0)),
                profile=prof,
                u10_wind_m_s=float(r["u10_wind_m_s"]) if r.get("u10_wind_m_s") is not None else None,
                v10_wind_m_s=float(r["v10_wind_m_s"]) if r.get("v10_wind_m_s") is not None else None,
                benchmark_role=str(r.get("benchmark_role", "calibration")),
                reanalysis_wind_source=r.get("reanalysis_wind_source"),
            )
        )
    return wrecks


def _parse_month(iso_str: Optional[str]) -> Optional[int]:
    if not iso_str:
        return None
    parts = iso_str.strip().split("-")
    if len(parts) >= 2:
        try:
            m = int(parts[1])
            return m if 1 <= m <= 12 else None
        except ValueError:
            return None
    return None


def _resolve_wreck_environment(
    wreck: PairedFoundWreck,
    curr_grid: Any,
    tracks_df: Any,
    bathy_grid: Any,
    eddy_provider: Optional[HistoricalEddyCurrentProvider] = None,
    reanalysis_provider: Optional[HistoricalReanalysisProvider] = None,
) -> Dict[str, float]:
    """Resolve daily eddy / AOML surface current, storm/sub-daily wind, and depth strictly at anchor."""
    anc_lat = wreck.anchor_lat
    anc_lon = wreck.anchor_lon
    month = _parse_month(wreck.loss_date_iso)

    u_curr, v_curr = 0.15, 0.05
    used_eddy = False
    if wreck.year >= 1993 and wreck.loss_date_iso:
        e_prov = eddy_provider or HistoricalEddyCurrentProvider(allow_network=False)
        patch = e_prov.get_patch(anc_lat, anc_lon, wreck.loss_date_iso)
        if patch is not None:
            surf_g, _ = patch.to_surface_and_3d_grids()
            u_curr, v_curr = surf_g.sample_velocity_bilinear(anc_lat, anc_lon, fallback=(0.15, 0.05))
            used_eddy = True

    if not used_eddy and curr_grid is not None:
        u_curr, v_curr = curr_grid.sample_velocity_bilinear(anc_lat, anc_lon, month=month, fallback=(0.15, 0.05))
        lia_sc = paleo_western_boundary_current_scale(wreck.year, anc_lat, anc_lon)
        u_curr *= lia_sc
        v_curr *= lia_sc

    r_prov = reanalysis_provider or HistoricalReanalysisProvider(allow_network=False)
    u_wind = wreck.u10_wind_m_s
    v_wind = wreck.v10_wind_m_s

    # Integrate sub-daily frontal/storm wind evolution across [0, drift_hours_est] when cached
    if wreck.year >= 1836 and wreck.loss_date_iso and wreck.drift_hours_est >= 0.5:
        s_ser = r_prov.get_subdaily_series(
            anc_lat, anc_lon, wreck.loss_date_iso, duration_hours=max(12.0, wreck.drift_hours_est + 6.0)
        )
        if s_ser is not None:
            sample_pts = np.linspace(0.0, float(wreck.drift_hours_est), 7)
            evals = [s_ser.evaluate_at_hour(float(th)) for th in sample_pts]
            u_mean = float(np.mean([ev[0] for ev in evals]))
            v_mean = float(np.mean([ev[1] for ev in evals]))
            max_s = max(math.hypot(ev[0], ev[1]) for ev in evals)
            ref_s = math.hypot(u_wind, v_wind) if (u_wind is not None and v_wind is not None) else 0.0
            if ref_s <= 1e-3 or max_s >= 0.65 * ref_s:
                u_wind, v_wind = u_mean, v_mean

    if (u_wind is None or v_wind is None) and wreck.loss_date_iso:
        snap = r_prov.get_forcing(anc_lat, anc_lon, wreck.loss_date_iso)
        if snap is not None:
            u_wind = snap.u10_wind_m_s
            v_wind = snap.v10_wind_m_s
    if u_wind is None:
        u_wind = -6.0
    if v_wind is None:
        v_wind = -1.5

    # Resolve real IBTrACS cyclone wind at loss timestamp when post-1851 and storm passed within 400 km
    if tracks_df is not None and wreck.year >= 1851 and wreck.loss_date_iso:
        sub = tracks_df[tracks_df["season"] == wreck.year]
        ts_prefix = wreck.loss_date_iso.strip()
        if not sub.empty:
            day_sub = sub[sub["iso_time"].dt.strftime("%Y-%m-%d") == ts_prefix[:10]]
            if not day_sub.empty:
                dists = [
                    haversine_distance_m(anc_lat, anc_lon, float(r.lat), float(r.lon)) / 1000.0
                    for r in day_sub.itertuples(index=False)
                ]
                best_i = int(np.argmin(dists))
                if dists[best_i] <= 400.0:
                    row = day_sub.iloc[best_i]
                    ref_ts = row["iso_time"]
                    if len(ts_prefix) >= 13:
                        try:
                            parsed_ts = pd.Timestamp(ts_prefix)
                            if parsed_ts.tzinfo is not None:
                                parsed_ts = parsed_ts.tz_convert("UTC").tz_localize(None)
                            ref_ts = parsed_ts
                        except Exception:
                            ref_ts = row["iso_time"]
                    track = build_ibtracs_storm_track(tracks_df, sid=str(row["sid"]), ref_time=ref_ts)
                    storm = track if track is not None else ibtracs_row_to_cyclone(row)
                    t_eval = 0.5 * max(0.0, wreck.drift_hours_est)
                    u_cyc, v_cyc, _ = storm.evaluate_at_time(anc_lat, anc_lon, elapsed_hours=t_eval)
                    eye_info = cyclone_eye_distance_and_rmw_km(storm, anc_lat, anc_lon, elapsed_hours=t_eval)
                    if eye_info is not None:
                        u_wind, v_wind = blend_cyclone_and_ambient_wind(
                            u_wind, v_wind, u_cyc, v_cyc, dist_to_eye_km=eye_info[0], r_max_km=eye_info[1]
                        )

    depth = wreck.water_depth_m
    if depth <= 0.0 and bathy_grid is not None:
        depth = max(2.0, float(bathy_grid.sample_depth_bilinear(anc_lat, anc_lon)))

    return {
        "u_curr": float(u_curr),
        "v_curr": float(v_curr),
        "u_wind": float(u_wind),
        "v_wind": float(v_wind),
        "depth_m": float(max(2.0, depth)),
    }


def _fit_surface_parameters(
    samples: Sequence[Tuple[PairedFoundWreck, Dict[str, float]]],
    beta_sub: float,
    ridge_alpha: float = 0.35,
) -> Tuple[float, float, float]:
    """Fit physically bounded (c_curr, k_windage, deflection_deg) via regularized least squares.

    Models forward displacement from anchor -> resting site as:
        dx_fwd = T * [c_curr * V_curr + k_windage * R_w * R(theta) * W_10] + beta_sub * V_curr * t_desc
    where R_w = sqrt(A_above / A_below) is the universal vessel windage ratio.
    Using linear parametrization:
        a = k_windage * cos(theta),   b = k_windage * sin(theta)
    gives an exact closed-form ridge solution with prior centered on physical theory
    (c_curr_0 = 0.85, a_0 = 0.025, b_0 = 0.005).
    """
    if not samples:
        return 0.85, 0.025, 10.0

    X_rows: List[List[float]] = []
    y_vals: List[float] = []
    # Physical prior center [c_curr, a = k*cos(theta), b = k*sin(theta)]
    theta0 = np.array([0.85, 0.025, 0.005], dtype=np.float64)

    for w, env in samples:
        dt_s = max(0.5, w.drift_hours_est) * 3600.0
        # Observed forward displacement (resting - anchor) = -reverse_offset
        rev_dx, rev_dy = w.observed_reverse_offset_m
        fwd_dx, fwd_dy = -rev_dx, -rev_dy

        # Subtract subsurface descent current drift using cargo-adjusted terminal descent velocity
        t_desc = env["depth_m"] / max(0.3, w.profile.effective_terminal_descent_rate())
        sub_dx = beta_sub * env["u_curr"] * t_desc
        sub_dy = beta_sub * env["v_curr"] * t_desc

        rw = w.profile.windage_ratio
        uw, vw = env["u_wind"], env["v_wind"]
        uc, vc = env["u_curr"], env["v_curr"]

        # Scale rows by chronological fix-precision weight and 1 / (dt_s * max(1.0, wind_spd / 15.0))
        prec_w = math.sqrt(calibration_fix_precision_weight(w.year, w.anchor_type))
        wspd_norm = max(1.0, math.hypot(uw, vw) / 15.0)
        inv_s = prec_w / (dt_s * wspd_norm)
        row_scale = prec_w / wspd_norm
        # East equation: c_curr * uc + a * (rw * uw) + b * (rw * vw)  (clockwise +theta right of wind in NH)
        X_rows.append([uc * row_scale, rw * uw * row_scale, rw * vw * row_scale])
        y_vals.append((fwd_dx - sub_dx) * inv_s)
        # North equation: c_curr * vc + a * (rw * vw) - b * (rw * uw)
        X_rows.append([vc * row_scale, rw * vw * row_scale, -rw * uw * row_scale])
        y_vals.append((fwd_dy - sub_dy) * inv_s)

    X = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)

    # Regularized normal equations centered on physical prior theta0 (zero-mean jibe + mild NH Ekman)
    P = np.diag([ridge_alpha * 1.0, ridge_alpha * 400.0, ridge_alpha * 1200.0])
    A = X.T @ X + P
    rhs = X.T @ y + P @ theta0
    sol = np.linalg.solve(A, rhs)

    c_curr = float(np.clip(sol[0], 0.25, 1.50))
    a_val = float(sol[1])
    b_val = float(sol[2])
    k_windage = float(np.clip(math.hypot(a_val, b_val), 0.012, 0.055))
    deflection_deg = float(np.clip(math.degrees(math.atan2(b_val, max(1e-6, a_val))), -15.0, 25.0))
    return c_curr, k_windage, deflection_deg


@dataclass
class InverseBacktrackModel:
    """Empirically calibrated inverse backtracking model trained on paired found wrecks.

    Predicts reverse displacement (resting seafloor -> surface sinking/LKP origin) and calibrated
    spatial uncertainty from universal vessel geometry (windage ratio sqrt(A_above/A_below),
    displacement weight, draft) and environmental forcing.
    """

    c_curr: float = 0.85
    k_windage: float = 0.025
    deflection_deg: float = 10.0
    beta_subsurface: float = 0.35
    sps_sigma_base_m: float = 1400.0
    sps_sigma_per_depth_m: float = 0.45
    lkp_sigma_per_hour_m: float = 1600.0
    timber_sail_windage_mult: float = 1.0
    metrics: Dict[str, Any] = field(default_factory=dict)

    def _effective_k_windage(self, profile: VesselProfile) -> float:
        """Apply hierarchical partially pooled hull-construction windage multiplier."""
        if not profile.is_modern and profile.mast_count > 0:
            return self.k_windage * self.timber_sail_windage_mult
        return self.k_windage

    def predict_reverse_offset_m(
        self,
        profile: VesselProfile,
        drift_hours: float,
        u_wind: float,
        v_wind: float,
        u_curr: float,
        v_curr: float,
        water_depth_m: float,
    ) -> Tuple[float, float]:
        """Predict reverse displacement (dx_east_m, dy_north_m) from seafloor resting -> LKP/SPS."""
        dt_s = max(0.0, drift_hours) * 3600.0
        rw = profile.windage_ratio
        rad = math.radians(self.deflection_deg)
        cos_d, sin_d = math.cos(rad), math.sin(rad)

        # Wind vector rotated clockwise by learned deflection_deg (Northern Hemisphere leeway+Ekman)
        u_w_rot = u_wind * cos_d + v_wind * sin_d
        v_w_rot = -u_wind * sin_d + v_wind * cos_d

        k_eff = self._effective_k_windage(profile)
        u_surf = self.c_curr * u_curr + k_eff * rw * u_w_rot
        v_surf = self.c_curr * v_curr + k_eff * rw * v_w_rot

        t_desc = max(0.0, water_depth_m) / max(0.3, profile.effective_terminal_descent_rate())
        sub_dx = self.beta_subsurface * u_curr * t_desc
        sub_dy = self.beta_subsurface * v_curr * t_desc

        # Reverse displacement is negative forward displacement
        rev_dx = -(u_surf * dt_s + sub_dx)
        rev_dy = -(v_surf * dt_s + sub_dy)
        return rev_dx, rev_dy

    def predict_uncertainty_std_m(
        self,
        profile: VesselProfile,
        drift_hours: float,
        water_depth_m: float,
    ) -> float:
        """Return LOOCV-calibrated 1-sigma radial localization uncertainty in meters."""
        # Heavier ships sink faster and scatter less per meter of depth (~ M^(-1/6))
        mass_scale = (500.0 / max(20.0, profile.displacement_tonnes)) ** (1.0 / 6.0)
        mass_scale = min(1.5, max(0.6, mass_scale))
        sig_sub = math.hypot(self.sps_sigma_base_m, self.sps_sigma_per_depth_m * max(0.0, water_depth_m) * mass_scale)
        sig_surf = self.lkp_sigma_per_hour_m * math.sqrt(max(0.0, drift_hours))
        return math.hypot(sig_sub, sig_surf)

    def score_seafloor_grid(
        self,
        grid_lats: np.ndarray,
        grid_lons: np.ndarray,
        lkp_lat: float,
        lkp_lon: float,
        profile: VesselProfile,
        drift_hours: float,
        u_wind: float,
        v_wind: float,
        env: Any,
        prior_std_m: float = 5556.0,
    ) -> np.ndarray:
        """Evaluate closed-loop backward consistency P_check(LKP | seafloor_cell, hull, env) over 2D grid.

        For every candidate seafloor grid cell (lat, lon), applies the empirically trained inverse
        backtracking model to estimate where the vessel would have started, and scores agreement
        against the historical LKP/SPS prior using the combined prior + LOOCV residual variance.
        """
        n_lat = len(grid_lats)
        n_lon = len(grid_lons)
        log_like = np.zeros((n_lat, n_lon), dtype=np.float64)

        cos_ref = max(0.05, math.cos(math.radians(lkp_lat)))
        m_per_lat = METERS_PER_DEGREE_LAT
        m_per_lon = METERS_PER_DEGREE_LAT * cos_ref
        u_curr_anc, v_curr_anc = env.sample_ocean_current(lkp_lat, lkp_lon)

        for i in range(n_lat):
            la = float(grid_lats[i])
            for j in range(n_lon):
                lo = float(grid_lons[j])
                raw_depth = float(env.sample_water_depth(la, lo))
                # Dry land cells receive near-zero seafloor likelihood
                if (env.bathymetry_source is not None and raw_depth <= -1.0) or (
                    getattr(env, "coastline_mask", None) is not None and env.coastline_mask.is_land(la, lo)
                ):
                    log_like[i, j] = -40.0
                    continue
                depth_m = max(0.0, raw_depth)

                uc_cand, vc_cand = env.sample_ocean_current(la, lo)
                u_curr = 0.5 * (u_curr_anc + uc_cand)
                v_curr = 0.5 * (v_curr_anc + vc_cand)
                if getattr(env, "subdaily_wind_series", None) is not None:
                    us0, vs0, _, _, _, _ = env.sample_synoptic_wind_and_waves(0.0)
                    usm, vsm, _, _, _, _ = env.sample_synoptic_wind_and_waves(0.5 * drift_hours)
                    us1, vs1, _, _, _, _ = env.sample_synoptic_wind_and_waves(drift_hours)
                    u_w_loc = (us0 + 2.0 * usm + us1) / 4.0
                    v_w_loc = (vs0 + 2.0 * vsm + vs1) / 4.0
                else:
                    u_w_loc, v_w_loc = u_wind, v_wind
                if env.active_cyclone is not None:
                    # Sample midpoint storm forcing across [0, drift_hours] and blend radially (C5)
                    uc0, vc0, _ = env.sample_cyclone_wind(lkp_lat, lkp_lon, elapsed_hours=0.0)
                    uc1, vc1, _ = env.sample_cyclone_wind(la, lo, elapsed_hours=drift_hours)
                    u_cyc_mid = 0.5 * (uc0 + uc1)
                    v_cyc_mid = 0.5 * (vc0 + vc1)
                    eye_info = cyclone_eye_distance_and_rmw_km(
                        env.active_cyclone,
                        0.5 * (lkp_lat + la),
                        0.5 * (lkp_lon + lo),
                        elapsed_hours=0.5 * drift_hours,
                    )
                    if eye_info is not None:
                        u_w_loc, v_w_loc = blend_cyclone_and_ambient_wind(
                            u_wind, v_wind, u_cyc_mid, v_cyc_mid, dist_to_eye_km=eye_info[0], r_max_km=eye_info[1]
                        )

                rev_dx, rev_dy = self.predict_reverse_offset_m(
                    profile=profile,
                    drift_hours=drift_hours,
                    u_wind=u_w_loc,
                    v_wind=v_w_loc,
                    u_curr=u_curr,
                    v_curr=v_curr,
                    water_depth_m=depth_m,
                )
                pred_lkp_lat = la + (rev_dy / m_per_lat)
                pred_lkp_lon = lo + (rev_dx / m_per_lon)

                dlon_deg = ((pred_lkp_lon - lkp_lon + 180.0) % 360.0) - 180.0
                err_x = dlon_deg * m_per_lon
                err_y = (pred_lkp_lat - lkp_lat) * m_per_lat
                err2 = err_x * err_x + err_y * err_y

                inv_sig = self.predict_uncertainty_std_m(profile, drift_hours, depth_m)
                total_var = max(1e6, prior_std_m * prior_std_m + inv_sig * inv_sig)
                log_like[i, j] = -0.5 * (err2 / total_var)

        # Normalize to numerical stability [0, 1] relative likelihood
        max_ll = float(np.max(log_like))
        like = np.exp(np.clip(log_like - max_ll, -40.0, 0.0))
        return like

    def fit(
        self,
        wrecks: Sequence[PairedFoundWreck],
        currents_path: str | Path = DEFAULT_CURRENTS_PATH,
        ibtracs_path: str | Path = DEFAULT_IBTRACS_PATH,
        etopo_path: str | Path = DEFAULT_ETOPO_PATH,
        exclude_blind_holdout: bool = True,
        exclude_benchmarks: bool = True,
    ) -> "InverseBacktrackModel":
        """Fit subsurface and surface inverse parameters on paired found wrecks with strict LOOCV.

        When ``exclude_benchmarks=True`` and ``exclude_blind_holdout=True`` (both default to True),
        records tagged ``benchmark_role='curated_benchmark'`` (all 10 historical benchmark wrecks)
        and ``benchmark_role='blind_holdout'`` are strictly withheld from parameter estimation,
        eliminating any circular overlap between inverse calibration and benchmark evaluation.
        """
        curr_p = resolve_data_path(currents_path)
        curr_grid = load_ocean_currents(curr_p) if curr_p.exists() else None
        ib_p = resolve_data_path(ibtracs_path)
        tracks_df = load_ibtracs_tracks(ib_p) if ib_p.exists() else None
        et_p = resolve_best_bathymetry_path(etopo_path)
        bathy_grid = load_etopo_bathymetry(et_p) if et_p.exists() else None

        cal_wrecks = [
            w
            for w in wrecks
            if not (exclude_blind_holdout and w.benchmark_role == "blind_holdout")
            and not (exclude_benchmarks and w.benchmark_role == "curated_benchmark")
        ]
        blind_wrecks = [w for w in wrecks if w.benchmark_role == "blind_holdout"]
        bench_withheld = [w for w in wrecks if exclude_benchmarks and w.benchmark_role == "curated_benchmark"]

        eddy_prov = HistoricalEddyCurrentProvider(allow_network=False)
        rean_prov = HistoricalReanalysisProvider(allow_network=False)
        enriched: List[Tuple[PairedFoundWreck, Dict[str, float]]] = [
            (
                w,
                _resolve_wreck_environment(
                    w, curr_grid, tracks_df, bathy_grid, eddy_provider=eddy_prov, reanalysis_provider=rean_prov
                ),
            )
            for w in cal_wrecks
        ]
        blind_enriched: List[Tuple[PairedFoundWreck, Dict[str, float]]] = [
            (
                w,
                _resolve_wreck_environment(
                    w, curr_grid, tracks_df, bathy_grid, eddy_provider=eddy_prov, reanalysis_provider=rean_prov
                ),
            )
            for w in blind_wrecks
        ]
        sps_samples = [(w, e) for w, e in enriched if w.anchor_type == "sps"]
        lkp_samples = [(w, e) for w, e in enriched if w.anchor_type == "lkp"]

        # 1. Fit subsurface current deflection & dispersion on SPS pairs
        # Prior weight in m^2 (~400 m characteristic navigational rounding scale) prevents 1-arc-min
        # wartime coordinate rounding noise from overwhelming 50-200 m subsurface current displacements.
        prior_m2 = 400.0 * 400.0
        num = prior_m2 * 0.35
        den = prior_m2
        sps_offsets_m: List[float] = []
        sps_depth_ratios: List[float] = []
        for w, env in sps_samples:
            rev_dx, rev_dy = w.observed_reverse_offset_m
            sps_offsets_m.append(math.hypot(rev_dx, rev_dy))
            t_desc = env["depth_m"] / max(0.3, w.profile.terminal_descent_rate_m_s)
            cdx, cdy = env["u_curr"] * t_desc, env["v_curr"] * t_desc
            # Forward offset is -rev_offset
            num += (-rev_dx * cdx) + (-rev_dy * cdy)
            den += (cdx * cdx) + (cdy * cdy)
            if env["depth_m"] >= 100.0:
                sps_depth_ratios.append(math.hypot(rev_dx, rev_dy) / env["depth_m"])

        self.beta_subsurface = float(np.clip(num / max(1e-6, den), 0.0, 1.5))
        if sps_offsets_m:
            # Shallow SPS reporting/survey dispersion (median * 1.4826 robust sigma, capped sensibly)
            shallow_offs = [
                math.hypot(*w.observed_reverse_offset_m)
                for w, e in sps_samples
                if e["depth_m"] < 100.0
            ]
            if shallow_offs:
                self.sps_sigma_base_m = float(np.clip(np.median(shallow_offs) * 1.4826, 600.0, 2500.0))
            if sps_depth_ratios:
                self.sps_sigma_per_depth_m = float(np.clip(np.median(sps_depth_ratios), 0.15, 1.5))

        # 2. Fit shared universal windage & current parameters + partially pooled timber/sail multiplier
        self.c_curr, self.k_windage, self.deflection_deg = _fit_surface_parameters(
            lkp_samples, beta_sub=self.beta_subsurface
        )
        sail_samples = [(w, e) for w, e in lkp_samples if not w.profile.is_modern and w.profile.mast_count > 0]
        if sail_samples:
            _, k_sail_raw, _ = _fit_surface_parameters(sail_samples, beta_sub=self.beta_subsurface, ridge_alpha=0.60)
            kappa_pool = 6.0
            omega_sail = len(sail_samples) / (len(sail_samples) + kappa_pool)
            raw_ratio = k_sail_raw / max(1e-5, self.k_windage)
            self.timber_sail_windage_mult = float(np.clip(1.0 + omega_sail * (raw_ratio - 1.0), 0.80, 1.25))
        else:
            self.timber_sail_windage_mult = 1.0

        # 3. Strict Leave-One-Wreck-Out Cross-Validation (LOOCV) on LKP pairs
        lkp_zero_errs_km: List[float] = []
        lkp_loocv_errs_km: List[float] = []
        lkp_norm_resids: List[float] = []

        for idx, (w_val, env_val) in enumerate(lkp_samples):
            rev_dx_true, rev_dy_true = w_val.observed_reverse_offset_m
            lkp_zero_errs_km.append(math.hypot(rev_dx_true, rev_dy_true) / 1000.0)

            train_fold = [item for k, item in enumerate(lkp_samples) if k != idx]
            c_f, k_f, d_f = _fit_surface_parameters(train_fold, beta_sub=self.beta_subsurface)
            fold_model = InverseBacktrackModel(
                c_curr=c_f,
                k_windage=k_f,
                deflection_deg=d_f,
                beta_subsurface=self.beta_subsurface,
                sps_sigma_base_m=self.sps_sigma_base_m,
                sps_sigma_per_depth_m=self.sps_sigma_per_depth_m,
            )
            p_dx, p_dy = fold_model.predict_reverse_offset_m(
                profile=w_val.profile,
                drift_hours=w_val.drift_hours_est,
                u_wind=env_val["u_wind"],
                v_wind=env_val["v_wind"],
                u_curr=env_val["u_curr"],
                v_curr=env_val["v_curr"],
                water_depth_m=env_val["depth_m"],
            )
            err_m = math.hypot(p_dx - rev_dx_true, p_dy - rev_dy_true)
            lkp_loocv_errs_km.append(err_m / 1000.0)
            lkp_norm_resids.append(err_m / math.sqrt(max(1.0, w_val.drift_hours_est)))

        if lkp_norm_resids:
            self.lkp_sigma_per_hour_m = float(np.clip(np.median(lkp_norm_resids) * 1.15, 1000.0, 6000.0))

        # 4. Cross-century transfer test: train strictly on modern_20c LKP wrecks -> evaluate blind on historical_pre1900
        modern_lkp = [(w, e) for w, e in lkp_samples if w.era_group == "modern_20c"]
        hist_lkp = [(w, e) for w, e in lkp_samples if w.era_group == "historical_pre1900"]
        transfer_zero_km: List[float] = []
        transfer_pred_km: List[float] = []
        if modern_lkp and hist_lkp:
            c_m, k_m, d_m = _fit_surface_parameters(modern_lkp, beta_sub=self.beta_subsurface)
            mod_model = InverseBacktrackModel(
                c_curr=c_m,
                k_windage=k_m,
                deflection_deg=d_m,
                beta_subsurface=self.beta_subsurface,
                sps_sigma_base_m=self.sps_sigma_base_m,
                sps_sigma_per_depth_m=self.sps_sigma_per_depth_m,
            )
            for w_h, env_h in hist_lkp:
                rdx, rdy = w_h.observed_reverse_offset_m
                transfer_zero_km.append(math.hypot(rdx, rdy) / 1000.0)
                pdx, pdy = mod_model.predict_reverse_offset_m(
                    profile=w_h.profile,
                    drift_hours=w_h.drift_hours_est,
                    u_wind=env_h["u_wind"],
                    v_wind=env_h["v_wind"],
                    u_curr=env_h["u_curr"],
                    v_curr=env_h["v_curr"],
                    water_depth_m=env_h["depth_m"],
                )
                transfer_pred_km.append(math.hypot(pdx - rdx, pdy - rdy) / 1000.0)

        # 5. Strictly blind holdout evaluation on untouched ERA5-forced AWOIS wrecks
        blind_zero_km: List[float] = []
        blind_pred_km: List[float] = []
        for w_b, env_b in blind_enriched:
            rdx, rdy = w_b.observed_reverse_offset_m
            blind_zero_km.append(math.hypot(rdx, rdy) / 1000.0)
            pdx, pdy = self.predict_reverse_offset_m(
                profile=w_b.profile,
                drift_hours=w_b.drift_hours_est,
                u_wind=env_b["u_wind"],
                v_wind=env_b["v_wind"],
                u_curr=env_b["u_curr"],
                v_curr=env_b["v_curr"],
                water_depth_m=env_b["depth_m"],
            )
            blind_pred_km.append(math.hypot(pdx - rdx, pdy - rdy) / 1000.0)

        self.metrics = {
            "total_paired_wrecks": len(wrecks),
            "calibration_wrecks": len(enriched),
            "curated_benchmark_withheld_n": len(bench_withheld),
            "blind_holdout_n": len(blind_enriched),
            "sps_pairs": len(sps_samples),
            "lkp_pairs": len(lkp_samples),
             "c_curr": round(self.c_curr, 4),
             "k_windage": round(self.k_windage, 4),
             "timber_sail_windage_mult": round(self.timber_sail_windage_mult, 4),
             "deflection_deg": round(self.deflection_deg, 2),
            "beta_subsurface": round(self.beta_subsurface, 4),
            "sps_median_offset_km": round(float(np.median(sps_offsets_m)) / 1000.0, 2) if sps_offsets_m else 0.0,
            "lkp_naive_zero_mean_err_km": round(float(np.mean(lkp_zero_errs_km)), 2) if lkp_zero_errs_km else 0.0,
            "lkp_loocv_mean_err_km": round(float(np.mean(lkp_loocv_errs_km)), 2) if lkp_loocv_errs_km else 0.0,
            "lkp_loocv_median_err_km": round(float(np.median(lkp_loocv_errs_km)), 2) if lkp_loocv_errs_km else 0.0,
            "modern_to_historical_n": len(hist_lkp),
            "modern_to_historical_naive_km": round(float(np.mean(transfer_zero_km)), 2) if transfer_zero_km else 0.0,
            "modern_to_historical_err_km": round(float(np.mean(transfer_pred_km)), 2) if transfer_pred_km else 0.0,
            "blind_holdout_naive_km": round(float(np.mean(blind_zero_km)), 2) if blind_zero_km else 0.0,
            "blind_holdout_err_km": round(float(np.mean(blind_pred_km)), 2) if blind_pred_km else 0.0,
            "sps_sigma_base_m": round(self.sps_sigma_base_m, 1),
            "lkp_sigma_per_hour_m": round(self.lkp_sigma_per_hour_m, 1),
        }
        return self

    def save(self, path: str | Path = DEFAULT_INVERSE_MODEL_PATH) -> Path:
        """Persist calibrated inverse model parameters as a portable state dictionary."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "c_curr": self.c_curr,
            "k_windage": self.k_windage,
            "deflection_deg": self.deflection_deg,
            "beta_subsurface": self.beta_subsurface,
            "sps_sigma_base_m": self.sps_sigma_base_m,
            "sps_sigma_per_depth_m": self.sps_sigma_per_depth_m,
            "lkp_sigma_per_hour_m": self.lkp_sigma_per_hour_m,
            "timber_sail_windage_mult": self.timber_sail_windage_mult,
            "metrics": self.metrics,
        }
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path = DEFAULT_INVERSE_MODEL_PATH) -> "InverseBacktrackModel":
        """Load persisted InverseBacktrackModel state dictionary."""
        resolved = resolve_data_path(path)
        payload = joblib.load(resolved)
        if isinstance(payload, cls):
            return payload
        return cls(**payload)


def train_and_save_inverse_backtracker(
    paired_json: str | Path = DEFAULT_PAIRED_WRECKS_PATH,
    output_path: str | Path = DEFAULT_INVERSE_MODEL_PATH,
) -> InverseBacktrackModel:
    """Train InverseBacktrackModel on paired found wrecks and save to disk."""
    wrecks = load_paired_found_wrecks(paired_json)
    model = InverseBacktrackModel().fit(wrecks)
    model.save(output_path)
    return model


if __name__ == "__main__":
    trained = train_and_save_inverse_backtracker()
    print("=== InverseBacktrackModel Trained on Paired Found Wrecks ===")
    for k, v in trained.metrics.items():
        print(f"  {k:32s}: {v}")
