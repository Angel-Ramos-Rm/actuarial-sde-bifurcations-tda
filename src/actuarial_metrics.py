"""
Módulo de métricas actuariales de solvencia y riesgo de cola asociadas a las
distribuciones estacionarias obtenidas mediante KDE.
"""

from typing import Dict
import numpy as np


def compute_solvency_metrics(
    samples: np.ndarray, ruin_threshold: float = -0.35, confidence_level: float = 0.95
) -> Dict[str, float]:
    """
    Calcula indicadores actuariales clave a partir de las trayectorias del capital normalizado:
    - Probabilidad de ruina técnica: P(X_T < ruin_threshold)
    - Value at Risk (VaR) al nivel (1 - confidence_level) en la cola inferior
    - Tail Value at Risk (TVaR / Expected Shortfall) en la cola inferior
    - Índice de asimetría (Skewness) y curtosis excesiva
    """
    samples = np.asarray(samples, dtype=np.float64)
    mean_val = float(np.mean(samples))
    std_val = float(np.std(samples, ddof=1))

    prob_ruin = float(np.mean(samples < ruin_threshold))
    alpha_tail = 1.0 - confidence_level
    var_lower = float(np.quantile(samples, alpha_tail))
    tail_samples = samples[samples <= var_lower]
    tvar_lower = float(np.mean(tail_samples)) if len(tail_samples) > 0 else var_lower

    centered = samples - mean_val
    skewness = float(np.mean(centered ** 3) / (std_val ** 3 + 1e-12))

    return {
        "media_capital": round(mean_val, 5),
        "volatilidad_capital": round(std_val, 5),
        "probabilidad_ruina": round(prob_ruin, 5),
        "var_95_inferior": round(var_lower, 5),
        "tvar_95_inferior": round(tvar_lower, 5),
        "asimetria": round(skewness, 5),
    }
