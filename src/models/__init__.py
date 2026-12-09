"""Core simulation engines, forward drift models, inverse backtrackers, neural ODEs, survival models, convoy GNNs, post-depositional models, and validation benchmarks.

Uses lazy attribute loading so importing lightweight physics/survival submodules does not
require optional heavy dependencies such as ``torch_geometric`` unless explicitly accessed.
"""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # Debris field
    "DebrisField": ("src.models.debris_field", "DebrisField"),
    "estimate_debris_field": ("src.models.debris_field", "estimate_debris_field"),
    "generate_confidence_ellipse_points": ("src.models.debris_field", "generate_confidence_ellipse_points"),
    "meters_to_lat_lon_offsets": ("src.models.debris_field", "meters_to_lat_lon_offsets"),
    # Forward drift
    "ParticleState": ("src.models.forward_drift", "ParticleState"),
    "DriftParticle": ("src.models.forward_drift", "DriftParticle"),
    "EnvironmentalConditions": ("src.models.forward_drift", "EnvironmentalConditions"),
    "ForwardSimulationResult": ("src.models.forward_drift", "ForwardSimulationResult"),
    "ForwardDriftSimulator": ("src.models.forward_drift", "ForwardDriftSimulator"),
    # Backtrack
    "BacktrackParticle": ("src.models.backtrack", "BacktrackParticle"),
    "BacktrackSimulationResult": ("src.models.backtrack", "BacktrackSimulationResult"),
    "IntersectionResult": ("src.models.backtrack", "IntersectionResult"),
    "ReverseLagrangianBacktracker": ("src.models.backtrack", "ReverseLagrangianBacktracker"),
    # Neural ODE
    "ReverseDriftVectorField": ("src.models.neural_ode", "ReverseDriftVectorField"),
    "ContinuousODESolver": ("src.models.neural_ode", "ContinuousODESolver"),
    "PhysicsInformedNeuralODE": ("src.models.neural_ode", "PhysicsInformedNeuralODE"),
    # Survival & Foundering
    "BayesianPartialPooler": ("src.models.foundering", "BayesianPartialPooler"),
    "DynamicFounderingModel": ("src.models.foundering", "DynamicFounderingModel"),
    "FounderingObservation": ("src.models.foundering", "FounderingObservation"),
    "SyntheticCohortGenerator": ("src.models.foundering", "SyntheticCohortGenerator"),
    "train_and_save_default_model": ("src.models.foundering", "train_and_save_default_model"),
    # Drift Residual Corrector
    "DriftResidualCorrector": ("src.models.drift_residual", "DriftResidualCorrector"),
    "train_and_save_drift_residual_corrector": ("src.models.drift_residual", "train_and_save_drift_residual_corrector"),
    # Paired-Wreck Inverse Backtracker
    "InverseBacktrackModel": ("src.models.inverse_backtracker", "InverseBacktrackModel"),
    "PairedFoundWreck": ("src.models.inverse_backtracker", "PairedFoundWreck"),
    "load_paired_found_wrecks": ("src.models.inverse_backtracker", "load_paired_found_wrecks"),
    "train_and_save_inverse_backtracker": ("src.models.inverse_backtracker", "train_and_save_inverse_backtracker"),
    # Convoy GNN
    "ConvoyBreakdownGNN": ("src.models.convoy_gnn", "ConvoyBreakdownGNN"),
    "ConvoyCohesionEvaluator": ("src.models.convoy_gnn", "ConvoyCohesionEvaluator"),
    "load_convoy_network": ("src.models.convoy_gnn", "load_convoy_network"),
    "train_convoy_gnn": ("src.models.convoy_gnn", "train_convoy_gnn"),
    # Post-Depositional Dispersal
    "PostDepositionalDispersalModel": ("src.models.post_depositional", "PostDepositionalDispersalModel"),
    "PostDepositionalSiteState": ("src.models.post_depositional", "PostDepositionalSiteState"),
    "StormImpactEvent": ("src.models.post_depositional", "StormImpactEvent"),
    "compute_bottom_orbital_velocity": ("src.models.post_depositional", "compute_bottom_orbital_velocity"),
    "solve_wave_wavenumber": ("src.models.post_depositional", "solve_wave_wavenumber"),
    # Validation & Benchmarks
    "HISTORICAL_BENCHMARKS": ("src.models.validation", "HISTORICAL_BENCHMARKS"),
    "HistoricalWreckTarget": ("src.models.validation", "HistoricalWreckTarget"),
    "HistoricalBenchmarkRunner": ("src.models.validation", "HistoricalBenchmarkRunner"),
    "CaseBenchmarkResult": ("src.models.validation", "CaseBenchmarkResult"),
    # Retraining Pipeline
    "RetrainingMetrics": ("src.models.retrain_pipeline", "RetrainingMetrics"),
    "extract_features_from_corpus": ("src.models.retrain_pipeline", "extract_features_from_corpus"),
    "map_archetype_to_profile": ("src.models.retrain_pipeline", "map_archetype_to_profile"),
    "retrain_models": ("src.models.retrain_pipeline", "retrain_models"),
    "run_backtrack_for_training_wrecks": ("src.models.retrain_pipeline", "run_backtrack_for_training_wrecks"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
