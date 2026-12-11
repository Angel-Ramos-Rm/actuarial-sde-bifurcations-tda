"""
Módulo de simulación numérica de Ecuaciones Diferenciales Estocásticas (SDEs)
aplicadas a la dinámica de capital excedente (surplus) bajo regímenes no lineales
con biestabilidad y riesgo de ruina actuarial.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def drift_potential(x: np.ndarray, mu: float, alpha: float, beta: float) -> np.ndarray:
    """
    Calcula el término de deriva f(x) = -V'(x) derivado de un potencial de cuarto orden
    (modelo de Ginzburg-Landau / doble pozo asimétrico para dinámica de capital).

    Ecuación:
        dX_t = (mu + alpha * X_t - beta * X_t^3) dt + sigma * dW_t

    Parámetros:
        x: Arreglo de estados de capital normalizado.
        mu: Tasa neta de flujo de primas menos siniestros esperados (parámetro de control).
        alpha: Coeficiente de retroalimentación lineal del rendimiento de inversión.
        beta: Coeficiente de saturación / fricción regulatoria de capital (beta > 0).
    """
    return mu + alpha * x - beta * (x ** 3)


def simulate_euler_maruyama(
    x0: float = 0.5,
    mu: float = 0.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    sigma: float = 0.45,
    dt: float = 0.005,
    n_steps: int = 20000,
    n_trajectories: int = 400,
    seed: int = 42,
) -> np.ndarray:
    """
    Integra un ensamble de trayectorias de la SDE mediante el esquema de Euler-Maruyama.
    Retorna la distribución estacionaria aproximada evaluada en el horizonte final T = n_steps * dt.
    """
    rng = np.random.default_rng(seed)
    sqrt_dt = np.sqrt(dt)
    x = np.full(shape=(n_trajectories,), fill_value=x0, dtype=np.float64)

    for _ in range(n_steps):
        dw = rng.normal(loc=0.0, scale=sqrt_dt, size=n_trajectories)
        x = x + drift_potential(x, mu=mu, alpha=alpha, beta=beta) * dt + sigma * dw

    return x


def generate_regime_dataset(output_csv: Path, seed: int = 42) -> pd.DataFrame:
    """
    Genera y guarda un conjunto de datos reproducible con muestras estacionarias
    a través de un barrido del parámetro de bifurcación alpha (inestabilidad de mercado)
    manteniendo fijo el ruido de siniestralidad sigma.
    """
    alphas = np.round(np.linspace(-0.8, 1.6, 13), 2)
    records = []

    for idx, alpha_val in enumerate(alphas):
        samples = simulate_euler_maruyama(
            x0=0.0,
            mu=0.02,
            alpha=float(alpha_val),
            beta=1.0,
            sigma=0.50,
            dt=0.005,
            n_steps=16000,
            n_trajectories=500,
            seed=seed + idx,
        )
        regime_label = "unimodal_estable" if alpha_val <= 0.2 else "bimodal_bifurcado"
        for traj_id, val in enumerate(samples):
            records.append(
                {
                    "alpha": float(alpha_val),
                    "trayectoria_id": traj_id,
                    "capital_normalizado": float(val),
                    "regimen_teorico": regime_label,
                }
            )

    df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
