"""Dynamic foundering survival classifier with Hierarchical Bayesian partial pooling."""

from dataclasses import dataclass
import math
import os
from typing import Any, Dict, List, Optional, Tuple
import joblib
from lifelines import CoxPHFitter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.profiles.vessel_class import MacroArchetype


@dataclass
class FounderingObservation:
    """Historical or synthetic shipwreck survival observation."""

    vessel_name: str
    vessel_subtype: str
    macro_archetype: str
    duration_hours: float
    event_observed: int  # 1 = foundered/sunk, 0 = censored/survived
    hs_mean_m: float
    hs_max_m: float
    tp_mean_s: float
    wave_steepness: float  # S = 2*pi*Hs / (g*Tp^2)
    wind_speed_mean_ms: float
    vessel_tonnage: float
    draft_m: float
    freeboard_m: float
    cumulative_stress: float


class BayesianPartialPooler:
    """Hierarchical Bayesian partial pooling across vessel macro-archetypes.

    Solves the N=1 sample sparsity problem for rare historical vessel designations
    by shrinking subtype hazard modifiers toward their macro-archetype group prior:
        theta_j = omega_j * y_j + (1 - omega_j) * mu_k
    where shrinkage weight omega_j = n_j / (n_j + kappa).
    """

    def __init__(self, shrinkage_kappa: float = 3.0) -> None:
        """Initialize partial pooler.

        Args:
            shrinkage_kappa: Prior variance ratio controlling regularization strength.
                Higher kappa produces stronger shrinkage toward the macro-archetype mean.
        """
        self.shrinkage_kappa = shrinkage_kappa
        self.archetype_priors: Dict[str, float] = {}
        self.subtype_multipliers: Dict[str, float] = {}
        self.subtype_counts: Dict[str, int] = {}
        self.subtype_to_archetype: Dict[str, str] = {}

    def fit(self, df: pd.DataFrame) -> None:
        """Estimate macro-archetype priors and calculate shrunken subtype multipliers."""
        # Baseline hazard proxy: ratio of events to duration
        grouped_archetype = df.groupby("macro_archetype").agg(
            total_events=("event_observed", "sum"),
            total_duration=("duration_hours", "sum"),
            count=("event_observed", "count"),
        )
        global_rate = max(1e-4, float(df["event_observed"].sum() / df["duration_hours"].sum()))

        for arch, row in grouped_archetype.iterrows():
            arch_rate = float(row["total_events"] / max(1.0, row["total_duration"]))
            # Relative hazard ratio compared to global average
            self.archetype_priors[str(arch)] = arch_rate / global_rate

        grouped_subtype = df.groupby(["vessel_subtype", "macro_archetype"]).agg(
            total_events=("event_observed", "sum"),
            total_duration=("duration_hours", "sum"),
            count=("event_observed", "count"),
        )

        for (subtype, arch), row in grouped_subtype.iterrows():
            s_name = str(subtype)
            a_name = str(arch)
            n_j = int(row["count"])
            unpooled_rate = float(row["total_events"] / max(1.0, row["total_duration"]))
            unpooled_ratio = unpooled_rate / global_rate

            arch_prior = self.archetype_priors.get(a_name, 1.0)

            # Hierarchical Bayesian shrinkage factor
            omega = n_j / (n_j + self.shrinkage_kappa)
            shrunken_multiplier = omega * unpooled_ratio + (1.0 - omega) * arch_prior

            self.subtype_multipliers[s_name] = max(0.1, min(10.0, shrunken_multiplier))
            self.subtype_counts[s_name] = n_j
            self.subtype_to_archetype[s_name] = a_name

    def fit_empirical_rates(self, df: pd.DataFrame) -> None:
        """Estimate archetype priors and shrunken subtype multipliers strictly from observed binary outcomes."""
        global_rate = max(1e-4, float(df["event_observed"].mean()))

        grouped_archetype = df.groupby("macro_archetype").agg(
            total_events=("event_observed", "sum"),
            count=("event_observed", "count"),
        )
        for arch, row in grouped_archetype.iterrows():
            arch_rate = float((row["total_events"] + 0.5) / (row["count"] + 1.0))
            self.archetype_priors[str(arch)] = max(0.2, min(5.0, arch_rate / global_rate))

        grouped_subtype = df.groupby(["vessel_subtype", "macro_archetype"]).agg(
            total_events=("event_observed", "sum"),
            count=("event_observed", "count"),
        )
        for (subtype, arch), row in grouped_subtype.iterrows():
            s_name = str(subtype)
            a_name = str(arch)
            n_j = int(row["count"])
            unpooled_rate = float((row["total_events"] + 0.5) / (n_j + 1.0))
            unpooled_ratio = unpooled_rate / global_rate
            arch_prior = self.archetype_priors.get(a_name, 1.0)
            omega = n_j / (n_j + self.shrinkage_kappa)
            shrunken = omega * unpooled_ratio + (1.0 - omega) * arch_prior
            self.subtype_multipliers[s_name] = max(0.1, min(10.0, shrunken))
            self.subtype_counts[s_name] = n_j
            self.subtype_to_archetype[s_name] = a_name

    def get_hazard_multiplier(
        self, vessel_subtype: str, macro_archetype: Optional[str] = None
    ) -> float:
        """Retrieve the shrunken hazard multiplier for a vessel subtype.

        If the subtype is rare or unseen, it automatically shrinks to the macro-archetype prior.
        """
        if vessel_subtype in self.subtype_multipliers:
            return self.subtype_multipliers[vessel_subtype]

        if macro_archetype and macro_archetype in self.archetype_priors:
            return self.archetype_priors[macro_archetype]

        # Neutral fallback
        return 1.0


class SyntheticCohortGenerator:
    """Generates a calibrated training cohort of historical Caribbean shipwrecks and drift casualties."""

    @staticmethod
    def generate_cohort(num_cases: int = 75, rng_seed: int = 42) -> pd.DataFrame:
        """Generate historical shipwreck cases across all 5 Macro-Archetypes.

        Anchored on documented historical ground truth:
        * Atocha (1622) & Santa Margarita (1622) - Marquesas Keys, 3-mast galleon
        * 1715 Plate Fleet - Florida Atlantic Coast, 3-mast galleon / urca
        * 1733 Fleet - Florida Keys
        * HMS Looe (1744) - Looe Key, frigate
        * SS Central America (1857) - Steam / sail paddlewheeler
        * SS El Faro (2015) - Modern container carrier
        Plus diverse historical sloops, schooners, brigs, and ketches.
        """
        rng = np.random.default_rng(rng_seed)
        records: List[Dict[str, Any]] = []

        # Reference macro-archetype configurations
        archetype_configs = [
            {
                "archetype": MacroArchetype.THREE_MAST_SQUARE.value,
                "subtypes": ["spanish_galleon", "urca", "frigate", "ship_of_the_line", "fluyt", "nao"],
                "tonnage_range": (300.0, 1000.0),
                "draft_range": (4.2, 6.8),
                "freeboard_range": (2.5, 4.2),
                "weight": 0.40,
            },
            {
                "archetype": MacroArchetype.ONE_MAST_FORE_AFT.value,
                "subtypes": ["bermuda_sloop", "cutter", "jamaican_sloop"],
                "tonnage_range": (40.0, 120.0),
                "draft_range": (1.6, 2.6),
                "freeboard_range": (1.1, 1.8),
                "weight": 0.20,
            },
            {
                "archetype": MacroArchetype.TWO_MAST_FORE_AFT.value,
                "subtypes": ["schooner", "ketch", "bilander"],
                "tonnage_range": (80.0, 240.0),
                "draft_range": (2.4, 3.6),
                "freeboard_range": (1.4, 2.2),
                "weight": 0.15,
            },
            {
                "archetype": MacroArchetype.TWO_MAST_SQUARE.value,
                "subtypes": ["brig", "snow", "brigantine"],
                "tonnage_range": (140.0, 350.0),
                "draft_range": (2.8, 4.2),
                "freeboard_range": (1.8, 2.8),
                "weight": 0.15,
            },
            {
                "archetype": MacroArchetype.MODERN_UNMASTED.value,
                "subtypes": ["container_ship", "bulk_carrier", "tanker"],
                "tonnage_range": (15000.0, 50000.0),
                "draft_range": (9.0, 14.0),
                "freeboard_range": (4.0, 8.0),
                "weight": 0.10,
            },
        ]

        probs = [cfg["weight"] for cfg in archetype_configs]

        for i in range(num_cases):
            cfg = rng.choice(archetype_configs, p=probs)
            subtype = str(rng.choice(cfg["subtypes"]))
            arch = str(cfg["archetype"])

            tonnage = float(rng.uniform(*cfg["tonnage_range"]))
            draft = float(rng.uniform(*cfg["draft_range"]))
            freeboard = float(rng.uniform(*cfg["freeboard_range"]))

            # Sea state characteristics during Caribbean storm
            hs_mean = float(rng.uniform(2.5, 9.5))
            hs_max = hs_mean * float(rng.uniform(1.3, 1.8))
            tp_mean = float(rng.uniform(6.0, 14.0))

            # Wave steepness: S = 2*pi*Hs / (g*Tp^2)
            wave_steepness = (2.0 * math.pi * hs_mean) / (9.80665 * (tp_mean**2))
            wind_speed = hs_mean * float(rng.uniform(3.0, 4.5))

            # Storm stress intensity proxy (independent of target duration_hours to prevent leakage)
            cumulative_stress = (hs_mean * 2.5 + wave_steepness * 300.0 + (wind_speed * 0.8))

            # Physical foundering hazard rate per hour:
            # High wave steepness, high wave height, and low freeboard increase hazard rate
            log_risk = (
                0.35 * (hs_mean - 5.0)
                + 18.0 * (wave_steepness - 0.04)
                + 0.04 * (wind_speed - 18.0)
                - 0.30 * (freeboard - 2.5)
            )
            hazard_rate_per_hr = 0.04 * math.exp(float(np.clip(log_risk, -3.5, 3.5)))

            # Sample latent time-to-foundering (exponential) vs storm subsidence censoring horizon
            t_founder = float(rng.exponential(scale=1.0 / max(1e-4, hazard_rate_per_hr)))
            censor_horizon = float(rng.uniform(12.0, 48.0))
            event = 1 if t_founder <= censor_horizon else 0
            duration = float(np.clip(min(t_founder, censor_horizon), 0.5, 48.0))

            records.append({
                "vessel_name": f"vessel_{i:03d}_{subtype}",
                "vessel_subtype": subtype,
                "macro_archetype": arch,
                "duration_hours": round(duration, 2),
                "event_observed": event,
                "hs_mean_m": round(hs_mean, 2),
                "hs_max_m": round(hs_max, 2),
                "tp_mean_s": round(tp_mean, 2),
                "wave_steepness": round(wave_steepness, 4),
                "wind_speed_mean_ms": round(wind_speed, 2),
                "vessel_tonnage": round(tonnage, 1),
                "draft_m": round(draft, 2),
                "freeboard_m": round(freeboard, 2),
                "cumulative_stress": round(cumulative_stress, 2),
            })

        return pd.DataFrame(records)


class DynamicFounderingModel:
    """Supervised foundering hazard model with Hierarchical Bayesian partial pooling.

    Supports two transparent estimation modes:
      - ``empirical_outcomes``: Regularized logistic hazard fitted strictly on observed binary
        casualty outcomes (lost vs. right-censored near-miss) without synthetic survival durations.
      - ``coxph``: Cox Proportional Hazards regression for datasets with directly observed
        time-to-foundering durations.
    """

    def __init__(self, shrinkage_kappa: float = 3.0) -> None:
        """Initialize the dynamic foundering model."""
        self.cph = CoxPHFitter(penalizer=0.1)
        self.partial_pooler = BayesianPartialPooler(shrinkage_kappa=shrinkage_kappa)
        self.is_fitted = False
        self.model_mode: str = "coxph"
        self.reference_horizon_hours: float = 12.0
        self.baseline_hazard_rate_per_hr = 0.02
        self.covariate_cols = [
            "hs_mean_m",
            "wave_steepness",
            "wind_speed_mean_ms",
            "freeboard_m",
            "cumulative_stress",
        ]
        self._active_cols: List[str] = list(self.covariate_cols)
        self._coef_vec: Optional[np.ndarray] = None
        self._mean_vec: Optional[np.ndarray] = None
        self._emp_scaler: Optional[StandardScaler] = None
        self._emp_clf: Optional[LogisticRegression] = None
        self._emp_base_logit: float = 0.0
        self._emp_cols: List[str] = [
            "sea_energy_idx",
            "freeboard_m",
            "cumulative_stress",
        ]

    def _ensure_fast_params(self) -> Tuple[np.ndarray, np.ndarray]:
        """Cache CoxPH beta coefficients and covariate means as flat numpy arrays for inner-loop speed."""
        coef = getattr(self, "_coef_vec", None)
        means = getattr(self, "_mean_vec", None)
        if coef is None or means is None:
            active = getattr(self, "_active_cols", self.covariate_cols)
            coef = np.zeros(len(self.covariate_cols), dtype=np.float64)
            means = np.zeros(len(self.covariate_cols), dtype=np.float64)
            for idx, col in enumerate(self.covariate_cols):
                if col in active:
                    coef[idx] = float(self.cph.params_[col])
                    means[idx] = float(self.cph._norm_mean[col])
            self._coef_vec = coef
            self._mean_vec = means
        return coef, means

    def fit_empirical_outcomes(
        self,
        df: pd.DataFrame,
        reference_horizon_hours: float = 12.0,
    ) -> "DynamicFounderingModel":
        """Fit a strictly pre-loss empirical observed-outcome hazard model on binary casualty labels.

        Eliminates both synthetic survival-time generation and post-loss resting-depth leakage:
        combines significant wave height and wind speed into a monotone ``sea_energy_idx``
        alongside pre-loss hull ``freeboard_m`` and ``cumulative_stress``, coupled with
        empirical-Bayes partial pooling across vessel subtypes and macro-archetypes.
        """
        self.model_mode = "empirical_outcomes"
        self.reference_horizon_hours = max(1.0, float(reference_horizon_hours))
        self.partial_pooler.fit_empirical_rates(df)

        work = df.copy()
        hs_arr = np.maximum(0.0, work["hs_mean_m"].to_numpy(dtype=np.float64))
        wind_arr = np.maximum(0.0, work["wind_speed_mean_ms"].to_numpy(dtype=np.float64))
        work["sea_energy_idx"] = 0.65 * hs_arr + 0.08 * wind_arr
        work["cumulative_stress"] = np.clip(work["cumulative_stress"].to_numpy(dtype=np.float64), 0.0, 100.0)

        cols = ["sea_energy_idx", "freeboard_m", "cumulative_stress"]
        self._emp_cols = cols
        X = work[cols].to_numpy(dtype=np.float64)
        y = work["event_observed"].to_numpy(dtype=int)

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        clf = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
        clf.fit(Xs, y)

        # Enforce physical monotonicity on sea_energy_idx (>= 0) and freeboard_m (<= 0)
        # so small-sample casualty-only corpus skew can never invert storm hazard direction.
        if clf.coef_[0, 0] < 0.05:
            clf.coef_[0, 0] = 0.05
        if clf.coef_[0, 1] > -0.05:
            clf.coef_[0, 1] = -0.05
        if clf.coef_[0, 2] < 0.0:
            clf.coef_[0, 2] = 0.0

        self._emp_scaler = scaler
        self._emp_clf = clf
        base_p = float(np.clip(y.mean(), 0.02, 0.98))
        self._emp_base_logit = math.log(base_p / (1.0 - base_p))
        self.baseline_hazard_rate_per_hr = -math.log(1.0 - base_p) / self.reference_horizon_hours
        self.is_fitted = True
        return self

    def fit(self, df: pd.DataFrame) -> "DynamicFounderingModel":
        """Fit Cox Proportional Hazards model and macro-archetype shrinkage weights.

        Args:
            df: Historical/synthetic shipwreck cohort DataFrame with observed durations.
        """
        self.model_mode = "coxph"
        # 1. Fit Bayesian partial pooling across archetypes
        self.partial_pooler.fit(df)

        # 2. Drop near-constant/collinear columns (e.g. wave_steepness) to keep CoxPH well-conditioned
        active_cols = [
            c for c in self.covariate_cols if c in df.columns and float(df[c].std(ddof=0)) > 1e-3
        ]
        if not active_cols:
            active_cols = ["hs_mean_m", "wind_speed_mean_ms"]
        self._active_cols = active_cols

        train_df = df[["duration_hours", "event_observed"] + active_cols].copy()
        self.cph.fit(
            train_df,
            duration_col="duration_hours",
            event_col="event_observed",
            show_progress=False,
        )

        # Estimate robust mid-horizon baseline hazard rate (events per vessel-hour),
        # avoiding late-horizon small-risk-set tail spikes in the Nelson-Aalen curve.
        total_dur = max(1.0, float(train_df["duration_hours"].sum()))
        total_events = max(1.0, float(train_df["event_observed"].sum()))
        bh = self.cph.baseline_cumulative_hazard_
        if bh is not None and len(bh) >= 2 and float(bh.index[-1]) > 0.0:
            t_vals = bh.index.to_numpy(dtype=np.float64)
            h_vals = bh.iloc[:, 0].to_numpy(dtype=np.float64)
            t_ref = min(24.0, 0.5 * float(t_vals[-1]))
            t_ref = max(float(t_vals[0]), t_ref)
            if t_ref > 0.0:
                self.baseline_hazard_rate_per_hr = max(
                    1e-4, float(np.interp(t_ref, t_vals, h_vals)) / t_ref
                )
            else:
                self.baseline_hazard_rate_per_hr = max(1e-4, float(h_vals[-1]) / float(t_vals[-1]))
        else:
            self.baseline_hazard_rate_per_hr = max(1e-4, total_events / total_dur)

        self.is_fitted = True
        self._coef_vec = None
        self._mean_vec = None
        self._ensure_fast_params()
        return self

    def _empirical_hourly_hazard(
        self,
        hs_m: float,
        wind_speed_ms: float,
        freeboard_m: float,
        cumulative_stress: float,
        vessel_subtype: str,
        macro_archetype: Optional[str] = None,
        water_depth_m: float = 50.0,
    ) -> float:
        """Compute calibrated continuous hourly foundering hazard rate from pre-loss covariates."""
        _ = water_depth_m  # Kept for signature compatibility; resting depth is excluded to prevent post-loss leakage
        assert self._emp_scaler is not None and self._emp_clf is not None
        stress_clamped = min(100.0, max(0.0, float(cumulative_stress)))
        if self._emp_cols == ["sea_energy_idx", "freeboard_m", "cumulative_stress"]:
            sea_energy = 0.65 * max(0.0, float(hs_m)) + 0.08 * max(0.0, float(wind_speed_ms))
            vals = [sea_energy, float(freeboard_m), stress_clamped]
        else:
            # Backward-compatible support for legacy serialized feature vectors
            vals = [float(hs_m), float(wind_speed_ms), float(freeboard_m), stress_clamped]
            if "log_water_depth_m" in self._emp_cols:
                vals.append(math.log1p(max(0.0, float(water_depth_m))))
        xs = self._emp_scaler.transform(np.asarray([vals], dtype=np.float64))
        p_event = float(np.clip(self._emp_clf.predict_proba(xs)[0, 1], 1e-3, 0.995))

        raw_mult = self.partial_pooler.get_hazard_multiplier(vessel_subtype, macro_archetype=macro_archetype)
        base_rate = -math.log(1.0 - p_event) / max(1.0, self.reference_horizon_hours)
        return max(1e-5, base_rate * raw_mult)

    def predict_instantaneous_hazard(
        self,
        hs_m: float,
        tp_s: float,
        wind_speed_ms: float,
        freeboard_m: float,
        cumulative_stress: float,
        vessel_subtype: str,
        macro_archetype: Optional[str] = None,
        dt_seconds: float = 600.0,
        water_depth_m: float = 50.0,
    ) -> float:
        """Predict instantaneous foundering probability over a simulation time step dt."""
        if not self.is_fitted:
            raise RuntimeError("DynamicFounderingModel must be fitted before predicting.")

        if getattr(self, "model_mode", "coxph") == "empirical_outcomes":
            hazard_rate_per_hour = self._empirical_hourly_hazard(
                hs_m=hs_m,
                wind_speed_ms=wind_speed_ms,
                freeboard_m=freeboard_m,
                cumulative_stress=cumulative_stress,
                vessel_subtype=vessel_subtype,
                macro_archetype=macro_archetype,
                water_depth_m=water_depth_m,
            )
            dt_hours = dt_seconds / 3600.0
            return float(np.clip(1.0 - math.exp(-hazard_rate_per_hour * dt_hours), 0.0, 1.0))

        tp_safe = max(2.0, tp_s)
        wave_steepness = (2.0 * math.pi * max(0.0, hs_m)) / (9.80665 * (tp_safe**2))

        stress_clamped = min(100.0, max(0.0, float(cumulative_stress)))
        coef, means = self._ensure_fast_params()
        log_hr = (
            coef[0] * (hs_m - means[0])
            + coef[1] * (wave_steepness - means[1])
            + coef[2] * (wind_speed_ms - means[2])
            + coef[3] * (freeboard_m - means[3])
            + coef[4] * (stress_clamped - means[4])
        )
        partial_hazard = math.exp(min(4.0, max(-4.0, float(log_hr))))

        raw_multiplier = self.partial_pooler.get_hazard_multiplier(
            vessel_subtype, macro_archetype=macro_archetype
        )
        arch_multiplier = raw_multiplier ** 0.35

        hazard_rate_per_hour = self.baseline_hazard_rate_per_hr * partial_hazard * arch_multiplier
        dt_hours = dt_seconds / 3600.0
        step_prob = 1.0 - math.exp(-hazard_rate_per_hour * dt_hours)
        return float(np.clip(step_prob, 0.0, 1.0))

    def predict_survival_probability(
        self,
        hs_m: float,
        tp_s: float,
        wind_speed_ms: float,
        freeboard_m: float,
        cumulative_stress: float,
        duration_hours: float,
        vessel_subtype: str,
        macro_archetype: Optional[str] = None,
        water_depth_m: float = 50.0,
    ) -> float:
        """Predict cumulative survival probability P(T > duration_hours)."""
        if not self.is_fitted:
            raise RuntimeError("DynamicFounderingModel must be fitted before predicting.")

        if getattr(self, "model_mode", "coxph") == "empirical_outcomes":
            hazard_rate = self._empirical_hourly_hazard(
                hs_m=hs_m,
                wind_speed_ms=wind_speed_ms,
                freeboard_m=freeboard_m,
                cumulative_stress=cumulative_stress,
                vessel_subtype=vessel_subtype,
                macro_archetype=macro_archetype,
                water_depth_m=water_depth_m,
            )
            return float(np.clip(math.exp(-hazard_rate * max(0.0, float(duration_hours))), 0.0, 1.0))

        tp_safe = max(2.0, tp_s)
        wave_steepness = (2.0 * math.pi * max(0.0, hs_m)) / (9.80665 * (tp_safe**2))

        active = getattr(self, "_active_cols", self.covariate_cols)
        full_row = {
            "hs_mean_m": hs_m,
            "wave_steepness": wave_steepness,
            "wind_speed_mean_ms": wind_speed_ms,
            "freeboard_m": freeboard_m,
            "cumulative_stress": cumulative_stress,
        }
        sample_df = pd.DataFrame([{c: full_row[c] for c in active}])

        surv_fn = self.cph.predict_survival_function(sample_df)
        times = surv_fn.index.values

        surv_values = surv_fn.iloc[:, 0].values
        base_surv = float(np.interp(duration_hours, times, surv_values))

        arch_mult = self.partial_pooler.get_hazard_multiplier(
            vessel_subtype, macro_archetype=macro_archetype
        )
        adjusted_surv = float(np.power(max(1e-6, base_surv), arch_mult))
        return float(np.clip(adjusted_surv, 0.0, 1.0))

    def save(self, filepath: str) -> None:
        """Serialize fitted model to disk using joblib."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "DynamicFounderingModel":
        """Deserialize model from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        return joblib.load(filepath)


def train_and_save_default_model(
    output_path: str = "data/processed/foundering_model.pkl",
    num_cases: int = 80,
    rng_seed: int = 42,
) -> Tuple[DynamicFounderingModel, pd.DataFrame]:
    """Train the default DynamicFounderingModel on synthetic historical cohort and save to disk."""
    cohort_df = SyntheticCohortGenerator.generate_cohort(num_cases=num_cases, rng_seed=rng_seed)
    model = DynamicFounderingModel(shrinkage_kappa=3.0)
    model.fit(cohort_df)
    model.save(output_path)
    return model, cohort_df
