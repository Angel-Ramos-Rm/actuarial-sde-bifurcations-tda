"""
Módulo de Estimación de Densidad Kernel (KDE) con selección automática de ancho de banda
(Regla de Silverman / Scott) y cálculo exacto de Homología Persistente en dimensión 0 (H_0)
sobre filtraciones de supernivel (superlevel set filtration) para detección de P-bifurcaciones.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from scipy.stats import gaussian_kde


@dataclass
class PersistenceFeature:
    birth: float
    death: float
    persistence: float
    location: float


def compute_kde_1d(
    samples: np.ndarray, grid_points: int = 512, bw_method: str = "silverman"
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Estima la función de densidad de probabilidad f_h(x) mediante núcleos gaussianos.
    Retorna la malla x, la densidad evaluada y el ancho de banda h utilizado.
    """
    samples = np.asarray(samples, dtype=np.float64)
    kde = gaussian_kde(samples, bw_method=bw_method)
    margin = 0.25 * (np.max(samples) - np.min(samples) + 1e-6)
    x_grid = np.linspace(np.min(samples) - margin, np.max(samples) + margin, grid_points)
    density = kde(x_grid)
    bandwidth = float(kde.factor * np.std(samples, ddof=1))
    return x_grid, density, bandwidth


def superlevel_persistence_h0(
    x_grid: np.ndarray, density: np.ndarray
) -> List[PersistenceFeature]:
    """
    Calcula el diagrama de persistencia de dimensión 0 (H_0) para la filtración por
    conjuntos de supernivel L_c^+ = {x : f_h(x) >= c} al descender el umbral c desde max(f_h) hasta 0.

    Por la regla del ancestro más antiguo (Elder Rule):
    - Cada máximo local en f_h(x) engendra una componente conexa (nacimiento = valor del máximo).
    - Cada mínimo local entre dos componentes fusiona la componente más joven con la más antigua
      (muerte = valor del mínimo local).
    - La componente global máxima muere en c = 0.0.
    """
    n = len(density)
    if n < 3:
        return []

    # Identificar máximos locales y mínimos locales interiores
    extrema = []  # (indice, valor, tipo: 'max' o 'min')
    for i in range(1, n - 1):
        if density[i] > density[i - 1] and density[i] >= density[i + 1]:
            extrema.append((i, float(density[i]), "max"))
        elif density[i] < density[i - 1] and density[i] <= density[i + 1]:
            extrema.append((i, float(density[i]), "min"))

    # Filtrar casos degenerados donde no se detectan máximos interiores
    maxima = [e for e in extrema if e[2] == "max"]
    if not maxima:
        idx_max = int(np.argmax(density))
        return [
            PersistenceFeature(
                birth=float(density[idx_max]),
                death=0.0,
                persistence=float(density[idx_max]),
                location=float(x_grid[idx_max]),
            )
        ]

    # Ordenar eventos por altura descendente (barrido de supernivel de arriba hacia abajo)
    extrema.sort(key=lambda item: (-item[1], item[0]))

    # Estructura Union-Find para rastrear componentes conexas y la regla del ancestro más antiguo
    active_components = []  # lista de dicts: {'left': int, 'right': int, 'birth': float, 'loc': float}
    features: List[PersistenceFeature] = []

    for idx, val, kind in extrema:
        if kind == "max":
            active_components.append(
                {
                    "left": idx,
                    "right": idx,
                    "birth": val,
                    "loc": float(x_grid[idx]),
                }
            )
        elif kind == "min":
            # Buscar la componente inmediatamente a la izquierda y a la derecha del mínimo
            left_comp = None
            right_comp = None
            for comp in active_components:
                if comp["right"] < idx:
                    if left_comp is None or comp["right"] > left_comp["right"]:
                        left_comp = comp
                elif comp["left"] > idx:
                    if right_comp is None or comp["left"] < right_comp["left"]:
                        right_comp = comp

            if left_comp is not None and right_comp is not None and left_comp is not right_comp:
                # Elder Rule: sobrevive la componente con mayor valor de nacimiento
                if left_comp["birth"] >= right_comp["birth"]:
                    older, younger = left_comp, right_comp
                else:
                    older, younger = right_comp, left_comp

                pers = younger["birth"] - val
                features.append(
                    PersistenceFeature(
                        birth=younger["birth"],
                        death=val,
                        persistence=pers,
                        location=younger["loc"],
                    )
                )

                # Fusionar intervalos
                older["left"] = min(older["left"], younger["left"])
                older["right"] = max(older["right"], younger["right"])
                active_components.remove(younger)

    # Cualquier componente remanente (incluyendo el máximo global) muere en 0.0
    for comp in active_components:
        features.append(
            PersistenceFeature(
                birth=comp["birth"],
                death=0.0,
                persistence=comp["birth"],
                location=comp["loc"],
            )
        )

    features.sort(key=lambda f: f.persistence, reverse=True)
    return features


def topological_bifurcation_index(features: List[PersistenceFeature]) -> float:
    """
    Calcula el Índice Topológico de Bifurcación (TBI):
    Cociente entre la segunda mayor persistencia en H_0 (modo secundario)
    y la persistencia principal (modo dominante).
    Un salto significativo en TBI indica la transición de unimodalidad a multimodalidad (P-bifurcación).
    """
    if len(features) < 2:
        return 0.0
    p1 = features[0].persistence
    p2 = features[1].persistence
    if p1 <= 1e-12:
        return 0.0
    return float(p2 / p1)
