# Documento Teórico y Metodológico: Detección Topológica de Bifurcaciones Estocásticas en Reservas Actuariales

## 1. Justificación del Problema (El Porqué)

En la modelación actuarial clásica de solvencia y teoría del riesgo (como el modelo colectivo de Cramér-Lundberg y sus aproximaciones por difusión), se asume habitualmente que el capital excedente (*surplus*) de una entidad aseguradora fluctúa alrededor de un único estado estacionario estable o presenta una deriva lineal constante. Sin embargo, en entornos financieros reales caracterizados por retroalimentación no lineal entre rendimientos de inversión, suscripción cíclica y choques de siniestralidad extrema, la dinámica del capital exhibe fenómenos de **multiestabilidad**.

Cuando un sistema dinámico estocástico (SDE) atraviesa un umbral crítico en sus parámetros estructurales, su densidad de probabilidad estacionaria puede sufrir una **bifurcación fenomenológica (P-bifurcación)**: la distribución transita de una forma unimodal (concentrada alrededor de un nivel de solvencia saludable) hacia una estructura bimodal o multimodal, donde emerge un segundo atractor asociado a regímenes de subcapitalización o ruina técnica persistente.

Las métricas tradicionales basadas únicamente en los primeros momentos estadísticos (media y varianza) o en cuantiles estáticos suelen reaccionar de forma tardía ante este fenómeno, pues la varianza puede crecer gradualmente sin distinguir entre una dispersión simétrica benigna y la escisión topológica de la masa de probabilidad en dos regímenes separados. Por ello, resulta indispensable incorporar herramientas de **estadística no paramétrica** y **Análisis Topológico de Datos (TDA)** capaces de cuantificar directamente el nacimiento y la persistencia de modos en la densidad estacionaria.

---

## 2. Objetivo e Impacto Actuarial (El Para Qué)

El propósito de este proyecto es diseñar, formalizar e implementar un pipeline reproducible en Python que permita detectar de manera temprana y cuantitativa la aparición de P-bifurcaciones en un modelo estocástico de capital actuarial.

### Objetivos Específicos
1. **Modelación Estocástica No Lineal:** Simular la evolución temporal del capital normalizado mediante una ecuación diferencial estocástica de tipo Ginzburg-Landau con potencial de cuarto orden, capturando tanto la deriva de primas netas como la fricción regulatoria y la volatilidad de siniestros.
2. **Reconstrucción No Paramétrica de Densidades:** Estimar la función de densidad estacionaria $\hat{f}_h(x)$ mediante Estimación de Densidad Kernel (KDE) con selección automática de ancho de banda, evitando supuestos paramétricos restrictivos como la normalidad.
3. **Cuantificación Topológica de Modalidad:** Construir la filtración por conjuntos de supernivel sobre $\hat{f}_h(x)$ y calcular su diagrama de persistencia en dimensión cero ($H_0$), sintetizando la estructura modal en un **Índice Topológico de Bifurcación (TBI)**.
4. **Vinculación con Métricas de Solvencia:** Correlacionar el indicador topológico con medidas actuariales estándar de riesgo de cola: Probabilidad de Ruina Técnica, Valor en Riesgo ($\text{VaR}_{95\%}$) y Valor en Riesgo de Cola ($\text{TVaR}_{95\%}$).

### Impacto Profesional
Este enfoque proporciona a las áreas de gestión de riesgos (ERM) y actuaría financiera un sistema de alerta temprana estructuralmente robusto frente al ruido muestral, permitiendo activar mecanismos de cobertura o recargos de capital antes de que la probabilidad de ruina alcance niveles críticos.

---

## 3. Marco Teórico y Formulación Matemática (El Cómo)

### 3.1 Ecuación Diferencial Estocástica del Capital Excedente

Sea $X_t \in \mathbb{R}$ el capital excedente normalizado de una cartera en el instante $t \ge 0$. Su evolución se modela mediante la ecuación diferencial estocástica de Itô:

$$dX_t = -V'(X_t; \mu, \alpha, \beta)\,dt + \sigma\,dW_t$$

donde $W_t$ denota un movimiento browniano estándar unidimensional definido sobre un espacio de probabilidad filtrado $(\Omega, \mathcal{F}, (\mathcal{F}_t)_{t \ge 0}, \mathbb{P})$, $\sigma > 0$ representa la intensidad de difusión (volatilidad agregada de siniestralidad y mercado), y $V(x)$ es una función potencial de cuarto orden dada por:

$$V(x; \mu, \alpha, \beta) = -\mu x - \frac{\alpha}{2}x^2 + \frac{\beta}{4}x^4, \qquad \beta > 0$$

Al derivar respecto a $x$, la ecuación de evolución explícita resulta:

$$dX_t = \left(\mu + \alpha X_t - \beta X_t^3\right)dt + \sigma\,dW_t$$

Aquí:
- $\mu$: tasa neta constante de ingreso por primas menos siniestros esperados.
- $\alpha$: parámetro de bifurcación que controla la retroalimentación lineal del capital.
- $\beta > 0$: coeficiente de disipación no lineal que garantiza la existencia de una medida invariante (evitando explosiones en tiempo finito).

### 3.2 Ecuación de Fokker-Planck y P-Bifurcación

La densidad de transición $p(x, t)$ del proceso satisface la ecuación de Fokker-Planck:

$$\frac{\partial p(x,t)}{\partial t} = -\frac{\partial}{\partial x}\Big[(\mu + \alpha x - \beta x^3)p(x,t)\Big] + \frac{\sigma^2}{2}\frac{\partial^2 p(x,t)}{\partial x^2}$$

Dado que $\sigma > 0$ es constante (ruido aditivo), la densidad estacionaria invariante $p_{\text{st}}(x)$ admite la solución analítica de Boltzmann-Gibbs:

$$p_{\text{st}}(x) = Z^{-1} \exp\left(-\frac{2 V(x; \mu, \alpha, \beta)}{\sigma^2}\right), \qquad Z = \int_{-\infty}^{\infty} \exp\left(-\frac{2 V(u; \mu, \alpha, \beta)}{\sigma^2}\right)du$$

Los extremos locales de $p_{\text{st}}(x)$ coinciden con los puntos críticos del potencial $V'(x) = 0$, es decir, las raíces reales del polinomio cúbico $\beta x^3 - \alpha x - \mu = 0$. El discriminante de esta cúbica es:

$$\Delta = 4\alpha^3 - 27\beta\mu^2$$

Cuando $\Delta < 0$, $p_{\text{st}}(x)$ posee un único máximo global (régimen unimodal estable). Al incrementarse $\alpha$ y cruzar el umbral $\Delta > 0$, emergen dos máximos locales separados por un mínimo local (pozo doble), configurando una **P-bifurcación**.

### 3.3 Estimación de Densidad Kernel (KDE)

A partir de una muestra estacionaria $\{X_{T,1}, \dots, X_{T,N}\}$ obtenida en un horizonte $T$ suficientemente grande, la densidad estacionaria se estima de forma no paramétrica mediante el estimador de Parzen-Rosenblatt:

$$\hat{f}_h(x) = \frac{1}{N h} \sum_{i=1}^{N} K\left(\frac{x - X_{T,i}}{h}\right)$$

donde $K(u) = \frac{1}{\sqrt{2\pi}} e^{-u^2/2}$ es el núcleo gaussiano y $h > 0$ es el ancho de banda seleccionado mediante la regla óptima de Silverman:

$$h = 0.9 \cdot \min\left(\hat{s}, \frac{\text{IQR}}{1.34}\right) N^{-1/5}$$

siendo $\hat{s}$ la desviación estándar muestral e $\text{IQR}$ el rango intercuartílico.

### 3.4 Homología Persistente en Filtraciones de Supernivel

Para distinguir modos genuinos de fluctuaciones espúreas inducidas por varianza muestral finita, se define la filtración decreciente por conjuntos de supernivel de $\hat{f}_h$:

$$\mathcal{L}_c^+ = \left\{ x \in \mathbb{R} : \hat{f}_h(x) \ge c \right\}, \qquad c \in [0, \max_x \hat{f}_h(x)]$$

Conforme el umbral $c$ desciende desde el máximo global hacia $0$:
1. Cada máximo local $x_{\max}$ de $\hat{f}_h$ da origen a una nueva componente conexa en el grupo de homología cero $H_0(\mathcal{L}_c^+)$ en el nivel de nacimiento $b = \hat{f}_h(x_{\max})$.
2. Cada mínimo local $x_{\min}$ fusiona dos componentes conexas adyacentes en el nivel de muerte $d = \hat{f}_h(x_{\min})$. De acuerdo con la **Regla del Ancestro Más Antiguo (*Elder Rule*)**, sobrevive la componente con mayor altura de nacimiento y muere la componente más joven, registrándose el par de persistencia $(b, d)$ con persistencia $p = b - d$.
3. La componente asociada al máximo global persiste hasta $c = 0$, generando el par $(b_{\text{global}}, 0)$.

Ordenando las persistencias obtenidas de mayor a menor ($p_1 \ge p_2 \ge \dots \ge p_k$), se define el **Índice Topológico de Bifurcación (TBI)**:

$$\text{TBI} = \frac{p_2}{p_1} \in [0, 1]$$

- Si $\text{TBI} \approx 0$, la densidad es esencialmente unimodal (el segundo pico, si existe, es ruido topológico de baja persistencia).
- Si $\text{TBI} \ge 0.25$, existe una segunda cuenca de atracción estructuralmente significativa, confirmando la transición hacia un régimen bimodal bifurcado.

### 3.5 Métricas Actuariales de Solvencia

Para cada régimen evaluado, se cuantifica el impacto financiero mediante tres indicadores sobre la distribución estacionaria:
1. **Probabilidad de Ruina Técnica:**
   $$\psi(u_0) = \mathbb{P}(X_T < u_0) \approx \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(X_{T,i} < u_0)$$
   con umbral regulatorio fijado en $u_0 = -0.35$.
2. **Valor en Riesgo ($\text{VaR}_{0.95}$) de Cola Inferior:**
   $$\text{VaR}_{0.95} = \inf \{ x \in \mathbb{R} : F_{X_T}(x) \ge 0.05 \}$$
3. **Valor en Riesgo de Cola ($\text{TVaR}_{0.95}$ / *Expected Shortfall*):**
   $$\text{TVaR}_{0.95} = \mathbb{E}\left[ X_T \mid X_T \le \text{VaR}_{0.95} \right]$$

---

## 4. Metodología Paso a Paso del Pipeline

1. **Integración Numérica de Trayectorias (`src/sde_simulator.py`):**
   Se discretiza el intervalo $[0, T]$ con paso $\Delta t = 0.005$ durante $16\,000$ pasos ($T = 80$) utilizando el esquema de Euler-Maruyama:
   $$X_{n+1} = X_n + (\mu + \alpha X_n - \beta X_n^3)\Delta t + \sigma\sqrt{\Delta t}\,\xi_n, \qquad \xi_n \sim \mathcal{N}(0, 1)$$
   Se simulan $N = 500$ trayectorias independientes por cada valor de $\alpha \in \{-0.8, -0.6, \dots, 1.6\}$ con semilla fija (`seed=42`) para garantizar reproducibilidad determinista.
2. **Estimación No Paramétrica y Barrido Topológico (`src/kde_tda.py`):**
   Sobre una malla uniforme de $512$ puntos se evalúa $\hat{f}_h(x)$ y se ejecuta el algoritmo de barrido de supernivel para extraer los pares $(b_i, d_i)$ de $H_0$ y calcular $\text{TBI}$.
3. **Cálculo de Indicadores Actuariales (`src/actuarial_metrics.py`):**
   Se computan la media, volatilidad, asimetría, probabilidad de ruina técnica, $\text{VaR}_{95\%}$ y $\text{TVaR}_{95\%}$ para cada parámetro $\alpha$.
4. **Síntesis de Resultados y Visualización (`src/main.py`):**
   Se consolidan las métricas en `data/processed/resumen_kde_tda_solvencia.csv`, se emite el diagnóstico estructurado en `outputs/reports/diagnostico_bifurcacion.json` y se generan tres gráficas analíticas en `outputs/figures/`.
5. **Verificación Automatizada (`tests/test_pipeline.py`):**
   Se ejecutan pruebas unitarias con `pytest` para validar que distribuciones unimodales producen $\text{TBI} < 0.15$, distribuciones bimodales producen $\text{TBI} > 0.60$, y que se cumple la desigualdad de coherencia $\text{TVaR}_{95\%} \le \text{VaR}_{95\%}$.
