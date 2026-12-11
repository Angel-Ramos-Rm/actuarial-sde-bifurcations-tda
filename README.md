# Detección Topológica de P-Bifurcaciones en Sistemas Estocásticos Actuariales (KDE + TDA)

Pipeline reproducible de **Ciencia de Datos Actuarial** que combina **Ecuaciones Diferenciales Estocásticas (SDEs)**, **Estimación de Densidad Kernel (KDE)** y **Homología Persistente ($H_0$)** para detectar de forma temprana bifurcaciones fenomenológicas (P-bifurcaciones) en la dinámica de capital excedente de una cartera aseguradora y cuantificar su impacto sobre la probabilidad de ruina técnica, el $\text{VaR}_{95\%}$ y el $\text{TVaR}_{95\%}$.

---

## 1. Objetivo y Alcance del Proyecto

En modelos actuariales con retroalimentación no lineal entre rendimiento financiero y siniestralidad, cambios graduales en los parámetros de mercado pueden provocar que la densidad estacionaria del capital pase de ser **unimodal** (un único equilibrio de solvencia) a **bimodal** (aparición de una cuenca de atracción asociada a insolvencia persistente).

Este repositorio implementa de extremo a extremo:
1. **Simulación estocástica reproducible** mediante integración de Euler-Maruyama de una SDE de tipo Ginzburg-Landau con potencial de cuarto orden.
2. **Estimación no paramétrica de densidad** mediante KDE gaussiano con ancho de banda óptimo de Silverman.
3. **Extracción exacta de Homología Persistente en dimensión cero ($H_0$)** sobre filtraciones de supernivel (*superlevel set filtration*) aplicando la Regla del Ancestro Más Antiguo (*Elder Rule*).
4. **Cálculo del Índice Topológico de Bifurcación ($\text{TBI} = p_2 / p_1$)** y su correlación con métricas actuariales de solvencia y riesgo de cola.

---

## 2. Estructura del Repositorio

```text
actuarial-sde-bifurcations-tda/
├── .gitignore
├── README.md
├── requirements.txt
├── docs/
│   └── documento_teorico_y_metodologico.md   # Marco matemático formal (porqué, para qué y cómo)
├── data/
│   ├── raw/
│   │   └── trayectorias_sde_capital.csv      # Dataset de 6,500 trayectorias estacionarias simuladas
│   └── processed/
│       └── resumen_kde_tda_solvencia.csv     # Métricas topológicas y actuariales consolidadas por régimen
├── src/
│   ├── __init__.py
│   ├── sde_simulator.py                      # Integrador Euler-Maruyama y generador de regímenes
│   ├── kde_tda.py                            # KDE 1D y algoritmo de persistencia H_0 en supernivel
│   ├── actuarial_metrics.py                  # Probabilidad de ruina, VaR y TVaR de cola inferior
│   └── main.py                               # Orquestador principal del pipeline y generación de gráficas
├── outputs/
│   ├── figures/
│   │   ├── 01_evolucion_densidad_kde.png
│   │   ├── 02_indice_tbi_y_riesgo_ruina.png
│   │   └── 03_diagramas_persistencia_h0.png
│   └── reports/
│       └── diagnostico_bifurcacion.json      # Resumen ejecutivo del umbral crítico detectado
└── tests/
    └── test_pipeline.py                      # Pruebas unitarias de validación matemática y topológica
```

---

## 3. Requisitos del Entorno

- **Lenguaje:** Python `3.10` o superior (probado en Python `3.11` / `3.12`).
- **Gestor de paquetes:** `pip` y módulo estándar `venv`.
- **Dependencias principales** (fijadas en `requirements.txt`):
  - `numpy==1.26.4`
  - `scipy==1.13.1`
  - `pandas==2.2.2`
  - `matplotlib==3.9.0`
  - `scikit-learn==1.5.0`
  - `pytest==8.2.2`

El proyecto utiliza exclusivamente **rutas relativas** construidas dinámicamente mediante `pathlib.Path`, garantizando portabilidad total entre sistemas operativos sin modificar ningún archivo.

---

## 4. Guía de Instalación y Ejecución Paso a Paso

### Opción A: Linux y macOS (`bash` / `zsh`)

1. **Descomprimir o clonar el repositorio y entrar al directorio raíz:**
   ```bash
   cd actuarial-sde-bifurcations-tda
   ```

2. **Crear y activar un entorno virtual aislado:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Actualizar `pip` e instalar las dependencias exactas:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Ejecutar la suite de pruebas unitarias para verificar el entorno:**
   ```bash
   pytest -v
   ```

5. **Ejecutar el pipeline completo utilizando el dataset incluido en `data/raw/`:**
   ```bash
   python -m src.main
   ```

6. *(Opcional)* **Regenerar desde cero las simulaciones de SDE y recalcular todo el análisis:**
   ```bash
   python -m src.main --regenerate-data
   ```

---

### Opción B: Windows (`PowerShell` o `CMD`)

1. **Descomprimir o clonar el repositorio y abrir una terminal en la carpeta raíz:**
   ```powershell
   cd actuarial-sde-bifurcations-tda
   ```

2. **Crear y activar el entorno virtual:**
   - **En PowerShell:**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
     *(Nota: Si PowerShell bloquea la ejecución de scripts locales, habilite la política para la sesión actual con `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` y vuelva a ejecutar `.\.venv\Scripts\Activate.ps1`).*
   - **En Símbolo del Sistema (CMD):**
     ```cmd
     python -m venv .venv
     .venv\Scriptsctivate.bat
     ```

3. **Actualizar `pip` e instalar las dependencias:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Ejecutar las pruebas unitarias:**
   ```powershell
   pytest -v
   ```

5. **Ejecutar el pipeline completo:**
   ```powershell
   python -m src.main
   ```

6. *(Opcional)* **Regenerar desde cero las simulaciones de SDE:**
   ```powershell
   python -m src.main --regenerate-data
   ```

---

## 5. Resultados y Salidas Generadas

Al ejecutar `python -m src.main`, el sistema produce automáticamente los siguientes artefactos:

1. **`data/processed/resumen_kde_tda_solvencia.csv`:** Tabla con las 13 configuraciones del parámetro de inestabilidad $\alpha \in [-0.8, 1.6]$, ancho de banda KDE, número de modos significativos en $H_0$, persistencias $p_1$ y $p_2$, Índice Topológico de Bifurcación ($\text{TBI}$), bandera booleana de alerta, media, volatilidad, probabilidad de ruina técnica, $\text{VaR}_{95\%}$ y $\text{TVaR}_{95\%}$.
2. **`outputs/reports/diagnostico_bifurcacion.json`:** Reporte estructurado en formato JSON que identifica el parámetro crítico $\alpha_{\text{crítico}}$ donde el sistema cruza el umbral $\text{TBI} \ge 0.25$.
3. **`outputs/figures/01_evolucion_densidad_kde.png`:** Comparativa de densidades estimadas $\hat{f}_h(x)$ mostrando la escisión del pico único en dos modas separadas respecto al umbral de ruina técnica ($x = -0.35$).
4. **`outputs/figures/02_indice_tbi_y_riesgo_ruina.png`:** Gráfico de doble eje que evidencia cómo el incremento del $\text{TBI}$ anticipa y acompaña el aumento no lineal de la probabilidad de ruina.
5. **`outputs/figures/03_diagramas_persistencia_h0.png`:** Diagramas de persistencia $(b, d)$ en $H_0$ comparando un régimen unimodal estable ($\alpha = -0.4$) frente a un régimen bifurcado ($\alpha = 1.4$).

---

## 6. Documentación Teórica

El desarrollo matemático completo —incluyendo la formulación de Itô, la ecuación de Fokker-Planck, el discriminante de bifurcación cúbica, el estimador de Parzen-Rosenblatt, la filtración por supernivel y las definiciones actuariales de solvencia— se encuentra detallado en:

- [`docs/documento_teorico_y_metodologico.md`](docs/documento_teorico_y_metodologico.md)
