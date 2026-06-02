"""
================================================================================
  SCIPY — Estadística, Optimización y Procesamiento Científico
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, optimize, signal, linalg, spatial, interpolate

# ── DISTRIBUCIONES DE PROBABILIDAD ───────────────────────────────────────────
# Patrón: dist = stats.<nombre>  →  dist.pdf, cdf, ppf, rvs, fit

# Distribución Normal
mu, sigma = 5, 2
norm = stats.norm(loc=mu, scale=sigma)

norm.pdf(4)          # densidad en x=4
norm.cdf(6)          # P(X <= 6)
norm.sf(6)           # 1 - CDF = P(X > 6)
norm.ppf(0.95)       # cuantil: x tal que P(X <= x) = 0.95  ← valor crítico
norm.isf(0.05)       # survival function inversa = ppf(1 - p)
norm.rvs(size=1000)  # muestras aleatorias

# Otras distribuciones comunes
stats.t(df=10)                         # t de Student (df = grados de libertad)
stats.chi2(df=5)                       # chi-cuadrado
stats.f(dfn=3, dfd=20)                 # F de Fisher
stats.binom(n=10, p=0.3)               # binomial
stats.poisson(mu=3)                    # Poisson
stats.expon(scale=2)                   # exponencial
stats.uniform(loc=0, scale=1)          # uniforme
stats.beta(a=2, b=5)                   # beta
stats.gamma(a=2, scale=1)              # gamma
stats.lognorm(s=0.5, scale=np.exp(1))  # log-normal

# Ajustar distribución a datos (MLE)
data = np.random.exponential(scale=3, size=500)
loc, scale = stats.expon.fit(data)      # (loc, scale) MLE

# Distribución normal: ajustar media y sigma
mu_fit, sigma_fit = stats.norm.fit(data)

# ── PRUEBAS DE NORMALIDAD ─────────────────────────────────────────────────────

data = np.random.randn(100)

# Shapiro-Wilk (n < 5000)
stat, p = stats.shapiro(data)
print(f"Shapiro-Wilk: stat={stat:.3f}, p={p:.3f}  {'Normal' if p > 0.05 else 'No normal'}")

# Kolmogorov-Smirnov (contra distribución conocida)
stat, p = stats.kstest(data, "norm", args=(data.mean(), data.std()))

# D'Agostino-Pearson (n > 20)
stat, p = stats.normaltest(data)

# Anderson-Darling
result = stats.anderson(data, dist="norm")
result.statistic; result.critical_values; result.significance_level

# Q-Q plot manual
fig, ax = plt.subplots(figsize=(5, 5))
stats.probplot(data, dist="norm", plot=ax)
ax.set_title("Q-Q Plot")

# ── PRUEBAS DE HIPÓTESIS ──────────────────────────────────────────────────────

group1 = np.random.normal(5, 1.5, 50)
group2 = np.random.normal(5.5, 1.5, 50)

# --- Pruebas paramétricas ---

# t-test de una muestra (vs valor hipotético)
stat, p = stats.ttest_1samp(group1, popmean=5)

# t-test de dos muestras independientes
stat, p = stats.ttest_ind(group1, group2, equal_var=True)   # Pooled
stat, p = stats.ttest_ind(group1, group2, equal_var=False)  # Welch (recomendado)

# t-test pareado (misma muestra, dos mediciones)
stat, p = stats.ttest_rel(group1, group2)

# ANOVA de una vía (>2 grupos)
g3 = np.random.normal(6, 1.5, 50)
stat, p = stats.f_oneway(group1, group2, g3)

# Correlación Pearson
r, p = stats.pearsonr(group1, group2)

# --- Pruebas no paramétricas ---

# Mann-Whitney U (equivalente no paramétrico del t-test independiente)
stat, p = stats.mannwhitneyu(group1, group2, alternative="two-sided")

# Wilcoxon signed-rank (equivalente no paramétrico del t-test pareado)
stat, p = stats.wilcoxon(group1, group2)

# Kruskal-Wallis (equivalente no paramétrico del ANOVA)
stat, p = stats.kruskal(group1, group2, g3)

# Correlación Spearman (rangs)
r, p = stats.spearmanr(group1, group2)

# Correlación Kendall
tau, p = stats.kendalltau(group1, group2)

# Prueba de chi-cuadrado de independencia
table = np.array([[10, 20, 30], [6, 9, 17]])
chi2, p, dof, expected = stats.chi2_contingency(table)

# Prueba de chi-cuadrado de bondad de ajuste
observed = np.array([30, 40, 30])
expected_f = np.array([33.3, 33.3, 33.3])
stat, p = stats.chisquare(observed, f_exp=expected_f)

# ── INTERVALOS DE CONFIANZA ───────────────────────────────────────────────────

data = np.random.normal(5, 2, 100)
n = len(data)
mean = data.mean()
se = stats.sem(data)    # error estándar

# IC 95% usando t-distribution
ci = stats.t.interval(0.95, df=n-1, loc=mean, scale=se)

# Bootstrap CI (no paramétrico)
def bootstrap_ci(data, stat_func=np.mean, n_boot=10000, ci=0.95):
    boot_stats = [stat_func(np.random.choice(data, size=len(data), replace=True))
                  for _ in range(n_boot)]
    alpha = (1 - ci) / 2
    return np.percentile(boot_stats, [alpha * 100, (1 - alpha) * 100])

lower, upper = bootstrap_ci(data)

# ── ESTADÍSTICAS DESCRIPTIVAS ─────────────────────────────────────────────────

data = np.random.randn(1000)
stats.describe(data)                 # resumen completo
#   nobs, minmax, mean, variance, skewness, kurtosis

stats.skew(data)                     # asimetría (0 = simétrico)
stats.kurtosis(data)                 # curtosis (0 = normal, >0 = colas pesadas)
stats.variation(data)                # coeficiente de variación
stats.sem(data)                      # error estándar de la media
stats.iqr(data)                      # rango intercuartílico

stats.zscore(data)                   # z-scores
stats.zscore(data, axis=0)           # por columna (para 2D)

stats.percentileofscore(data, 0.5)   # percentil de un valor
stats.scoreatpercentile(data, 75)    # valor en el percentil 75

# ── CORRELACIÓN Y REGRESIÓN ────────────────────────────────────────────────────

x = np.random.randn(100)
y = 2 * x + np.random.randn(100) * 0.5

# Regresión lineal simple
slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
y_pred = slope * x + intercept
print(f"R²={r_value**2:.3f}  slope={slope:.3f}  p={p_value:.4f}")

# Regresión lineal con estadísticas detalladas (statsmodels mejor para esto)
# ver 08-statsmodels.py

# Correlación de Pearson con IC usando Fisher Z
r, p = stats.pearsonr(x, y)
# IC 95% para r:
z = np.arctanh(r)   # Fisher Z
n = len(x)
se_z = 1 / np.sqrt(n - 3)
z_ci = stats.norm.interval(0.95, loc=z, scale=se_z)
r_ci = np.tanh(z_ci)

# ── OPTIMIZACIÓN ─────────────────────────────────────────────────────────────

# Minimización de función escalar
from scipy.optimize import minimize_scalar, minimize, curve_fit, fsolve

f = lambda x: (x - 3) ** 2 + 2
result = minimize_scalar(f, bounds=(0, 5), method="bounded")
result.x         # x óptimo
result.fun       # f(x óptimo)

# Minimización multivariada
def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

result = minimize(rosenbrock, x0=[0, 0], method="L-BFGS-B",
                  options={"maxiter": 1000})
result.x; result.fun; result.success

# Otros métodos: "Nelder-Mead", "BFGS", "CG", "Newton-CG", "SLSQP", "trust-ncg"

# Ajuste de curvas (no lineal)
def model_func(x, a, b, c):
    return a * np.exp(-b * x) + c

x_data = np.linspace(0, 4, 50)
y_data = model_func(x_data, 2.5, 1.3, 0.5) + np.random.randn(50) * 0.1

popt, pcov = curve_fit(model_func, x_data, y_data, p0=[2, 1, 0.5])
perr = np.sqrt(np.diag(pcov))   # incertidumbre de cada parámetro
print(f"a={popt[0]:.3f}±{perr[0]:.3f}  b={popt[1]:.3f}  c={popt[2]:.3f}")

y_fit = model_func(x_data, *popt)

# Encontrar raíces
from scipy.optimize import fsolve, brentq
f = lambda x: x**3 - 2*x - 5
root = brentq(f, 1, 3)           # entre 1 y 3 (garantizado si hay signo -)
roots = fsolve(f, x0=[2])        # puede encontrar múltiples si das varios x0

# ── INTERPOLACIÓN ────────────────────────────────────────────────────────────

x = np.array([0, 1, 2, 3, 4])
y = np.array([0, 1, 4, 9, 16])

# Interp 1D
from scipy.interpolate import interp1d, CubicSpline, UnivariateSpline

linear   = interp1d(x, y, kind="linear")
cubic    = interp1d(x, y, kind="cubic")
cs       = CubicSpline(x, y)
spline   = UnivariateSpline(x, y, s=0)  # s=smoothing factor (0 = exacto)

x_new = np.linspace(0, 4, 100)
y_linear = linear(x_new)
y_cubic  = cs(x_new)
y_deriv  = cs(x_new, 1)   # primera derivada
y_integ  = cs.integrate(0, 4)  # integral de 0 a 4

# Interp 2D
from scipy.interpolate import RegularGridInterpolator, griddata

# Griddata — puntos irregulares
points = np.random.rand(100, 2)
values = np.sin(points[:, 0]) + np.cos(points[:, 1])
grid_x, grid_y = np.mgrid[0:1:50j, 0:1:50j]
grid_z = griddata(points, values, (grid_x, grid_y), method="cubic")

# ── ÁLGEBRA LINEAL ────────────────────────────────────────────────────────────

A = np.array([[1, 2], [3, 4]])

linalg.det(A)
linalg.inv(A)
linalg.norm(A)

eigenvalues, eigenvectors = linalg.eig(A)
U, s, Vt = linalg.svd(A)       # SVD
L = linalg.cholesky(A.T @ A)   # Cholesky

# Resolver sistema lineal Ax = b
b = np.array([5, 6])
x = linalg.solve(A, b)         # mejor que linalg.inv(A) @ b

# Mínimos cuadrados
x, residuals, rank, sv = linalg.lstsq(A, b)

# ── DISTANCIAS ───────────────────────────────────────────────────────────────

from scipy.spatial.distance import cdist, pdist, squareform

X = np.random.randn(10, 5)
Y = np.random.randn(8, 5)

# Pairwise distances entre dos conjuntos
D = cdist(X, Y, metric="euclidean")  # (10, 8)
D.shape

# "cosine", "manhattan", "chebyshev", "minkowski", "hamming", "jaccard"

# Pairwise distances dentro de un conjunto (condensed)
d_cond = pdist(X, metric="euclidean")  # vector condensado
D_sq   = squareform(d_cond)            # matriz cuadrada (10, 10)

# KD-Tree — búsqueda eficiente de vecinos
from scipy.spatial import KDTree

tree = KDTree(X)
dists, indices = tree.query(Y, k=3)        # 3 vecinos más cercanos
idx_ball = tree.query_ball_point(Y[0], r=1.5)  # todos dentro de radio

# ── SEÑALES ───────────────────────────────────────────────────────────────────

from scipy import signal as sg

t = np.linspace(0, 1, 1000)
x_sig = np.sin(2 * np.pi * 10 * t) + np.sin(2 * np.pi * 50 * t) + np.random.randn(1000) * 0.1

# FFT (Fourier Transform)
from scipy.fft import fft, fftfreq, fftshift

X_fft  = fft(x_sig)
freqs  = fftfreq(len(t), t[1] - t[0])
power  = np.abs(X_fft) ** 2

fig, axes = plt.subplots(2, 1, figsize=(10, 6))
axes[0].plot(t, x_sig)
axes[0].set_title("Señal en tiempo")
axes[1].plot(freqs[:len(freqs)//2], power[:len(freqs)//2])
axes[1].set_title("Espectro de potencia")
plt.tight_layout()

# Filtro Butterworth
sos = sg.butter(5, Wn=[5, 30], btype="bandpass", fs=1000, output="sos")
x_filtered = sg.sosfilt(sos, x_sig)

# Correlación cruzada
corr = sg.correlate(x_sig, x_sig)
lags = sg.correlation_lags(len(x_sig), len(x_sig))
