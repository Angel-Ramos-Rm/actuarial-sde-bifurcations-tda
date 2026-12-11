"""
Script principal de ejecución del pipeline completo:
1. Genera o carga el conjunto de datos de trayectorias estocásticas (SDE).
2. Estima las densidades no paramétricas mediante KDE para cada valor del parámetro de control alpha.
3. Extrae diagramas de persistencia H_0 sobre filtraciones de supernivel y calcula el Índice Topológico de Bifurcación (TBI).
4. Calcula métricas actuariales de solvencia (Probabilidad de Ruina, VaR, TVaR).
5. Exporta reportes tabulares en CSV/JSON y visualizaciones de alta resolución.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.sde_simulator import generate_regime_dataset
from src.kde_tda import compute_kde_1d, superlevel_persistence_h0, topological_bifurcation_index
from src.actuarial_metrics import compute_solvency_metrics


def run_pipeline(regenerate_data: bool = False) -> pd.DataFrame:
    base_dir = Path(__file__).resolve().parent.parent
    raw_csv = base_dir / "data" / "raw" / "trayectorias_sde_capital.csv"
    processed_csv = base_dir / "data" / "processed" / "resumen_kde_tda_solvencia.csv"
    report_json = base_dir / "outputs" / "reports" / "diagnostico_bifurcacion.json"
    fig_dir = base_dir / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    processed_csv.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

    if regenerate_data or not raw_csv.exists():
        print(f"[1/4] Generando simulaciones de SDE en {raw_csv.relative_to(base_dir)}...")
        df_raw = generate_regime_dataset(output_csv=raw_csv, seed=42)
    else:
        print(f"[1/4] Cargando datos existentes desde {raw_csv.relative_to(base_dir)}...")
        df_raw = pd.read_csv(raw_csv)

    print("[2/4] Ejecutando KDE, Homología Persistente H_0 y métricas actuariales...")
    summary_rows = []
    kde_curves = {}
    persistence_snapshots = {}

    for alpha_val, group in df_raw.groupby("alpha", sort=True):
        samples = group["capital_normalizado"].to_numpy()
        x_grid, density, bw = compute_kde_1d(samples, grid_points=512, bw_method="silverman")
        features = superlevel_persistence_h0(x_grid, density)
        tbi = topological_bifurcation_index(features)
        solvency = compute_solvency_metrics(samples, ruin_threshold=-0.35, confidence_level=0.95)

        n_significant_modes = sum(1 for feat in features if feat.persistence > 0.08 * features[0].persistence)

        row = {
            "alpha": float(alpha_val),
            "ancho_banda_kde": round(bw, 5),
            "modos_significativos_h0": int(n_significant_modes),
            "persistencia_p1": round(features[0].persistence, 5) if len(features) >= 1 else 0.0,
            "persistencia_p2": round(features[1].persistence, 5) if len(features) >= 2 else 0.0,
            "indice_bifurcacion_tbi": round(tbi, 5),
            "alerta_bifurcacion_p": bool(tbi >= 0.25),
            **solvency,
        }
        summary_rows.append(row)
        kde_curves[float(alpha_val)] = (x_grid, density)
        persistence_snapshots[float(alpha_val)] = features

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(processed_csv, index=False)

    # Detectar punto crítico estimado donde TBI cruza el umbral 0.25
    bifurcated = df_summary[df_summary["alerta_bifurcacion_p"]]
    critical_alpha = float(bifurcated["alpha"].min()) if not bifurcated.empty else None

    diagnostic = {
        "modelo_sde": "dX_t = (mu + alpha * X_t - beta * X_t^3) dt + sigma * dW_t",
        "parametros_fijos": {"mu": 0.02, "beta": 1.0, "sigma": 0.50, "umbral_ruina": -0.35},
        "umbral_alerta_tbi": 0.25,
        "alpha_critico_detectado": critical_alpha,
        "total_regimenes_evaluados": int(len(df_summary)),
        "regimenes_bifurcados": int(bifurcated.shape[0]),
    }
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(diagnostic, f, indent=2, ensure_ascii=False)

    print("[3/4] Generando visualizaciones en outputs/figures/...")
    _plot_kde_evolution(kde_curves, fig_dir / "01_evolucion_densidad_kde.png")
    _plot_bifurcation_and_ruin(df_summary, fig_dir / "02_indice_tbi_y_riesgo_ruina.png")
    _plot_persistence_diagrams(persistence_snapshots, fig_dir / "03_diagramas_persistencia_h0.png")

    print("[4/4] Pipeline finalizado con éxito.")
    print(f"      - Resumen procesado: {processed_csv.relative_to(base_dir)}")
    print(f"      - Diagnóstico JSON:  {report_json.relative_to(base_dir)}")
    print(f"      - Alpha crítico P-bifurcación detectado: {critical_alpha}")
    return df_summary


def _plot_kde_evolution(kde_curves: dict, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    selected_alphas = [-0.8, -0.2, 0.2, 0.6, 1.0, 1.6]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(selected_alphas)))

    for alpha_val, color in zip(selected_alphas, colors):
        if alpha_val in kde_curves:
            xg, dens = kde_curves[alpha_val]
            ax.plot(xg, dens, label=rf"$\alpha = {alpha_val:.1f}$", color=color, linewidth=2.2)

    ax.axvline(-0.35, color="#b91c1c", linestyle="--", linewidth=1.5, label="Umbral de ruina técnica ($x = -0.35$)")
    ax.set_title("Transición de Densidad Estacionaria (KDE): De Unimodalidad a P-Bifurcación", fontsize=12, fontweight="bold")
    ax.set_xlabel("Capital Normalizado ($X_T$)", fontsize=10)
    ax.set_ylabel("Densidad Estimada $\hat{f}_h(x)$", fontsize=10)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_bifurcation_and_ruin(df_summary: pd.DataFrame, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=150)

    color_tbi = "#1d4ed8"
    ax1.plot(
        df_summary["alpha"],
        df_summary["indice_bifurcacion_tbi"],
        marker="o",
        color=color_tbi,
        linewidth=2.2,
        label="Índice Topológico de Bifurcación (TBI = $p_2 / p_1$)",
    )
    ax1.axhline(0.25, color=color_tbi, linestyle=":", linewidth=1.4, label="Umbral de alerta TBI (0.25)")
    ax1.set_xlabel(r"Parámetro de inestabilidad $\alpha$", fontsize=10)
    ax1.set_ylabel("Índice Topológico de Bifurcación (TBI)", color=color_tbi, fontsize=10)
    ax1.tick_params(axis="y", labelcolor=color_tbi)

    ax2 = ax1.twinx()
    color_ruin = "#b91c1c"
    ax2.plot(
        df_summary["alpha"],
        df_summary["probabilidad_ruina"] * 100.0,
        marker="s",
        linestyle="--",
        color=color_ruin,
        linewidth=2.0,
        label="Probabilidad de Ruina Técnica (%)",
    )
    ax2.set_ylabel("Probabilidad de Ruina (%)", color=color_ruin, fontsize=10)
    ax2.tick_params(axis="y", labelcolor=color_ruin)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=8.5)
    ax1.set_title("Detección Temprana de P-Bifurcación vs. Probabilidad de Ruina Actuarial", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def _plot_persistence_diagrams(persistence_snapshots: dict, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
    target_alphas = [-0.4, 1.4]
    titles = [
        r"Régimen Estable ($\alpha = -0.4$): Un solo pico persistente",
        r"Régimen Bifurcado ($\alpha = 1.4$): Dos picos persistentes en $H_0$",
    ]

    for ax, alpha_val, title in zip(axes, target_alphas, titles):
        feats = persistence_snapshots.get(alpha_val, [])
        births = [f.birth for f in feats]
        deaths = [f.death for f in feats]
        max_val = max(births) * 1.15 if births else 1.0

        ax.plot([0, max_val], [0, max_val], linestyle="--", color="gray", linewidth=1.2, label="Diagonal ($b = d$)")
        ax.scatter(births, deaths, color="#0f766e", s=70, zorder=5, label="Componentes $H_0$ (Supernivel)")
        for idx, f in enumerate(feats[:2]):
            ax.annotate(
                f"Modo {idx+1} (pers={f.persistence:.2f})",
                (f.birth, f.death),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=8,
            )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Nacimiento (Altura del Máximo Local)", fontsize=9)
        ax.set_ylabel("Muerte (Altura del Mínimo de Fusión)", fontsize=9)
        ax.set_xlim(-0.02, max_val)
        ax.set_ylim(-0.05, max_val)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detección de P-bifurcaciones actuariales mediante KDE y TDA.")
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Fuerza la regeneración de las simulaciones de SDE en data/raw/trayectorias_sde_capital.csv",
    )
    args = parser.parse_args()
    run_pipeline(regenerate_data=args.regenerate_data)
