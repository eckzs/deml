"""
================================================================================
  MATPLOTLIB + SEABORN CHEATSHEET — Visualización
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

# ── MATPLOTLIB: ANATOMÍA DE UNA FIGURA ───────────────────────────────────────
#
#  Figure  →  contenedor principal (todo el canvas)
#    └── Axes  →  área de un gráfico (puede haber varios)
#          ├── Axis  →  los ejes X e Y
#          ├── Title
#          ├── Legend
#          └── Artists (líneas, patches, texto...)

# ── INTERFACE PYPLOT (rápida / estilo MATLAB) ─────────────────────────────────

x = np.linspace(0, 2 * np.pi, 100)

plt.plot(x, np.sin(x))
plt.plot(x, np.cos(x), "r--")  # rojo, discontinuo
plt.title("Seno y Coseno")
plt.xlabel("x")
plt.ylabel("y")
plt.legend(["sin(x)", "cos(x)"])
plt.grid(True)
plt.savefig("fig.png", dpi=150, bbox_inches="tight")
plt.show()

# ── INTERFACE OO (recomendada para código) ────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 4))

ax.plot(x, np.sin(x), label="sin(x)")
ax.plot(x, np.cos(x), "r--", label="cos(x)")
ax.set_title("Seno y Coseno", fontsize=14)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax.grid(alpha=0.3)
ax.set_xlim(0, 2 * np.pi)
ax.set_ylim(-1.2, 1.2)

plt.tight_layout()
plt.show()

# ── SUBPLOTS ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(14, 6))  # 2 filas, 3 columnas

axes[0, 0].plot(x, np.sin(x))
axes[0, 1].scatter(np.random.rand(50), np.random.rand(50))
axes[1, 0].hist(np.random.randn(500), bins=30)
# etc.

plt.suptitle("Título principal", fontsize=16)
plt.tight_layout()

# Subplots con gridspec (control fino)
fig = plt.figure(figsize=(12, 8))
gs  = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
ax1 = fig.add_subplot(gs[0, :])    # fila 0, todas las columnas
ax2 = fig.add_subplot(gs[1, 0])
ax3 = fig.add_subplot(gs[1, 1])

# ── TIPOS DE GRÁFICOS ─────────────────────────────────────────────────────────

# LINE PLOT
fig, ax = plt.subplots()
ax.plot(x, np.sin(x), color="steelblue", linewidth=2,
        linestyle="-", marker="o", markersize=4,
        markevery=10, label="sin")

# SCATTER PLOT
fig, ax = plt.subplots()
n = 200
ax.scatter(np.random.randn(n), np.random.randn(n),
           c=np.random.rand(n),   # color por valor
           s=np.random.rand(n) * 100,  # tamaño variable
           alpha=0.6, cmap="viridis")

# HISTOGRAM
fig, ax = plt.subplots()
ax.hist(np.random.randn(1000), bins=40, density=True,
        color="steelblue", edgecolor="white", alpha=0.8)

# BAR CHART
categorias = ["A", "B", "C", "D"]
valores    = [23, 45, 12, 67]
fig, ax = plt.subplots()
ax.bar(categorias, valores, color="coral", edgecolor="white")
ax.bar_label(ax.containers[0])  # etiquetas encima de las barras

# HORIZONTAL BAR
ax.barh(categorias, valores)

# BOX PLOT
fig, ax = plt.subplots()
data = [np.random.normal(m, 1, 100) for m in [2, 4, 6]]
ax.boxplot(data, labels=["G1", "G2", "G3"], patch_artist=True)

# PIE CHART
fig, ax = plt.subplots()
ax.pie(valores, labels=categorias, autopct="%1.1f%%", startangle=90)
ax.axis("equal")

# HEATMAP (matplotlib puro)
M = np.random.rand(5, 5)
fig, ax = plt.subplots()
im = ax.imshow(M, cmap="hot", interpolation="nearest")
fig.colorbar(im, ax=ax)

# CONTOUR PLOT
x2 = y2 = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(x2, y2)
Z = np.sin(X) * np.cos(Y)
fig, ax = plt.subplots()
cs = ax.contourf(X, Y, Z, levels=20, cmap="RdBu")
ax.contour(X, Y, Z, levels=20, colors="black", linewidths=0.5)
fig.colorbar(cs)

# ── ESTILOS Y COLORES ─────────────────────────────────────────────────────────

plt.style.use("seaborn-v0_8")     # estilo global
plt.style.use("default")

# Colores disponibles
# named: "red", "blue", "steelblue", "coral", "teal"
# hex: "#2ecc71"
# RGB tuple: (0.2, 0.4, 0.6)
# cycle: "C0", "C1", "C2"...

# Paletas de colores (colormaps)
# Secuenciales: viridis, plasma, inferno, magma, cividis
# Divergentes:  RdBu, coolwarm, BrBG
# Cualitativos: tab10, Set1, Set2

# ── PERSONALIZACIÓN ───────────────────────────────────────────────────────────

fig, ax = plt.subplots()
ax.set_xticks([0, np.pi, 2 * np.pi])
ax.set_xticklabels(["0", "π", "2π"])
ax.tick_params(axis="both", labelsize=12)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Anotaciones
ax.annotate("máximo", xy=(np.pi / 2, 1), xytext=(np.pi, 0.8),
            arrowprops=dict(arrowstyle="->"), fontsize=10)
ax.text(0.5, 0.95, "subtítulo", transform=ax.transAxes,
        ha="center", va="top", fontsize=10, color="gray")

# Líneas de referencia
ax.axhline(y=0, color="black", linewidth=0.8)
ax.axvline(x=np.pi, color="gray", linestyle="--")
ax.axhspan(0, 0.5, alpha=0.1, color="green")   # banda horizontal

# ── SEABORN ───────────────────────────────────────────────────────────────────

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
# style: white, dark, whitegrid, darkgrid, ticks
# palette: deep, muted, bright, pastel, dark, colorblind

df = sns.load_dataset("tips")  # dataset de propinas

# DISTRIBUCIONES ──────────────────────────────────────────────────────────────

# Histograma + KDE
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(df["total_bill"], bins=20, kde=True, ax=ax)

# KDE solo
sns.kdeplot(df["total_bill"], fill=True)

# KDE bivariado
sns.kdeplot(data=df, x="total_bill", y="tip", fill=True, cmap="Blues")

# ECDF (distribución acumulada empírica)
sns.ecdfplot(df["total_bill"])

# RELACIONES ──────────────────────────────────────────────────────────────────

# Scatter
sns.scatterplot(data=df, x="total_bill", y="tip",
                hue="sex", size="size", style="smoker")

# Line
sns.lineplot(data=df, x="size", y="tip", hue="sex", errorbar="sd")

# Relplot (figure-level, múltiples facetas)
sns.relplot(data=df, x="total_bill", y="tip",
            col="time", hue="sex", kind="scatter")

# DISTRIBUCIÓN POR CATEGORÍA ──────────────────────────────────────────────────

# Box plot
sns.boxplot(data=df, x="day", y="total_bill", hue="sex")

# Violin (box + KDE)
sns.violinplot(data=df, x="day", y="total_bill", split=True, hue="sex")

# Strip plot (puntos individuales)
sns.stripplot(data=df, x="day", y="total_bill", jitter=True, alpha=0.5)

# Swarm (sin solapamiento)
sns.swarmplot(data=df, x="day", y="total_bill", hue="sex", size=3)

# Bar (media + IC)
sns.barplot(data=df, x="day", y="tip", hue="sex", errorbar="ci")

# Count plot
sns.countplot(data=df, x="day", hue="sex")

# Point plot
sns.pointplot(data=df, x="day", y="tip", hue="sex", dodge=True)

# Catplot (figure-level)
sns.catplot(data=df, x="day", y="tip", col="sex", kind="box")

# MATRICES ────────────────────────────────────────────────────────────────────

# Heatmap
corr = df.select_dtypes("number").corr()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, center=0,
            square=True, linewidths=0.5, ax=ax)

# Clustermap (heatmap + dendrograma)
sns.clustermap(corr, annot=True, cmap="coolwarm", figsize=(7, 7))

# PAIRPLOT ────────────────────────────────────────────────────────────────────

# Matriz de scatter plots entre todas las variables numéricas
sns.pairplot(df, hue="sex", vars=["total_bill", "tip", "size"],
             diag_kind="kde", plot_kws={"alpha": 0.5})

# REGRESIÓN ───────────────────────────────────────────────────────────────────

# Scatter + línea de regresión
sns.regplot(data=df, x="total_bill", y="tip", ci=95)

# Múltiples grupos
sns.lmplot(data=df, x="total_bill", y="tip", hue="sex",
           col="time", height=4)

# Residuals
sns.residplot(data=df, x="total_bill", y="tip", lowess=True)

# FACETGRID (personalización avanzada) ────────────────────────────────────────

g = sns.FacetGrid(df, col="time", row="sex", height=3, aspect=1.2)
g.map_dataframe(sns.histplot, x="total_bill", bins=15)
g.add_legend()
g.set_axis_labels("Cuenta total", "Frecuencia")
g.set_titles(col_template="{col_name}", row_template="{row_name}")

# JOINTPLOT ───────────────────────────────────────────────────────────────────

# Scatter + distribuciones marginales
sns.jointplot(data=df, x="total_bill", y="tip",
              kind="scatter",   # scatter, kde, hex, reg, resid
              marginal_kws={"bins": 20})

# ── COMBINAR MATPLOTLIB + SEABORN ────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.boxplot(data=df, x="day", y="tip", ax=axes[0])
axes[0].set_title("Propinas por día")
axes[0].set_xlabel("Día")
axes[0].set_ylabel("Propina ($)")

sns.histplot(df["total_bill"], kde=True, ax=axes[1])
axes[1].set_title("Distribución total")

plt.tight_layout()
plt.show()

# ── GUARDAR FIGURAS ───────────────────────────────────────────────────────────

fig.savefig("output.png", dpi=300, bbox_inches="tight")
fig.savefig("output.pdf")
fig.savefig("output.svg")

# ── PATRONES PARA EDA ────────────────────────────────────────────────────────

def eda_numerica(df, col, target=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(df[col], kde=True, ax=axes[0])
    axes[0].set_title(f"Distribución: {col}")
    sns.boxplot(y=df[col], ax=axes[1])
    axes[1].set_title(f"Boxplot: {col}")
    if target:
        sns.scatterplot(data=df, x=col, y=target, alpha=0.4, ax=axes[2])
        axes[2].set_title(f"{col} vs {target}")
    plt.tight_layout()
    plt.show()

def eda_categorica(df, col, target=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df[col].value_counts().plot.bar(ax=axes[0], color="steelblue")
    axes[0].set_title(f"Frecuencia: {col}")
    if target:
        sns.barplot(data=df, x=col, y=target, errorbar=None, ax=axes[1])
        axes[1].set_title(f"Media de {target} por {col}")
    plt.tight_layout()
    plt.show()
