"""
Pruebas unitarias de verificación matemática y topológica para el pipeline KDE + TDA.
"""

import numpy as np
from src.kde_tda import compute_kde_1d, superlevel_persistence_h0, topological_bifurcation_index
from src.actuarial_metrics import compute_solvency_metrics


def test_unimodal_distribution_has_low_tbi():
    rng = np.random.default_rng(123)
    samples = rng.normal(loc=0.0, scale=0.3, size=1000)
    xg, dens, _ = compute_kde_1d(samples)
    feats = superlevel_persistence_h0(xg, dens)
    tbi = topological_bifurcation_index(feats)
    assert len(feats) >= 1
    assert tbi < 0.15


def test_bimodal_distribution_has_high_tbi():
    rng = np.random.default_rng(123)
    s1 = rng.normal(loc=-1.2, scale=0.25, size=600)
    s2 = rng.normal(loc=1.2, scale=0.25, size=600)
    samples = np.concatenate([s1, s2])
    xg, dens, _ = compute_kde_1d(samples)
    feats = superlevel_persistence_h0(xg, dens)
    tbi = topological_bifurcation_index(feats)
    assert len(feats) >= 2
    assert tbi > 0.60


def test_actuarial_solvency_bounds():
    samples = np.array([-0.8, -0.5, -0.1, 0.2, 0.5, 0.9])
    metrics = compute_solvency_metrics(samples, ruin_threshold=-0.35, confidence_level=0.95)
    assert 0.0 <= metrics["probabilidad_ruina"] <= 1.0
    assert metrics["tvar_95_inferior"] <= metrics["var_95_inferior"]
