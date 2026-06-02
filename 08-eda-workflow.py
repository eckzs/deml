"""
================================================================================
  EDA WORKFLOW — Análisis Exploratorio de Datos (Plantilla)
================================================================================
  Proceso estándar antes de cualquier proyecto de ML:
  1. Carga y visión general
  2. Calidad de datos (nulos, duplicados, tipos)
  3. Distribuciones univariadas
  4. Relaciones bivariadas / multivariadas
  5. Correlaciones
  6. Preparar resumen de hallazgos
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# ── 1. CARGA Y VISIÓN GENERAL ─────────────────────────────────────────────────

df = sns.load_dataset("titanic")

def overview(df):
    print("=" * 60)
    print(f"Shape: {df.shape[0]} filas x {df.shape[1]} columnas")
    print("=" * 60)
    print("\n--- Primeras filas ---")
    print(df.head())
    print("\n--- Tipos y nulos ---")
    info = pd.DataFrame({
        "dtype":  df.dtypes,
        "nulls":  df.isnull().sum(),
        "null_%": (df.isnull().mean() * 100).round(2),
        "unique": df.nunique(),
        "sample": df.iloc[0],
    })
    print(info)
    print("\n--- Estadísticas numéricas ---")
    print(df.describe(include="number").T)
    print("\n--- Estadísticas categóricas ---")
    print(df.describe(include=["object", "category"]).T)

overview(df)

# ── 2. CALIDAD DE DATOS ────────────────────────────────────────────────────────

def data_quality_report(df):
    report = pd.DataFrame({
        "dtype":       df.dtypes,
        "nulls":       df.isnull().sum(),
        "null_%":      (df.isnull().mean() * 100).round(2),
        "unique":      df.nunique(),
        "unique_%":    (df.nunique() / len(df) * 100).round(2),
        "zeros":       (df == 0).sum(),
        "neg":         (df.select_dtypes("number") < 0).sum(),
    })
    return report.sort_values("null_%", ascending=False)

print(data_quality_report(df))

# Duplicados
print(f"\nDuplicados: {df.duplicated().sum()}")
print(f"Duplicados exactos:\n{df[df.duplicated(keep=False)].head()}")

# Valores únicos de categóricas
for col in df.select_dtypes(["object", "category"]).columns:
    vc = df[col].value_counts()
    print(f"\n{col} ({df[col].nunique()} únicos):")
    print(vc.head(10))

# ── 3. DISTRIBUCIONES UNIVARIADAS ─────────────────────────────────────────────

def plot_numeric_distributions(df, cols=None, bins=30):
    if cols is None:
        cols = df.select_dtypes("number").columns.tolist()
    n = len(cols)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)
    for i, col in enumerate(cols):
        data = df[col].dropna()
        # Histograma + KDE
        sns.histplot(data, bins=bins, kde=True, ax=axes[i, 0])
        axes[i, 0].set_title(f"{col} — Hist")
        # Boxplot
        axes[i, 1].boxplot(data, vert=True, patch_artist=True)
        axes[i, 1].set_title(f"{col} — Box")
        # Q-Q Plot
        stats.probplot(data, plot=axes[i, 2])
        axes[i, 2].set_title(f"{col} — Q-Q")
        # Estadísticas en el título
        axes[i, 0].set_xlabel(
            f"mean={data.mean():.2f}  median={data.median():.2f}  "
            f"std={data.std():.2f}  skew={data.skew():.2f}"
        )
    plt.tight_layout()
    plt.show()

def plot_categorical_distributions(df, cols=None, top_n=15):
    if cols is None:
        cols = df.select_dtypes(["object", "category", "bool"]).columns.tolist()
    n = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        vc = df[col].value_counts().head(top_n)
        vc.plot.bar(ax=ax, color="steelblue")
        ax.set_title(f"{col}\n({df[col].nunique()} únicos)")
        ax.tick_params(axis="x", rotation=45)
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2., p.get_height()),
                        ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.show()

# ── 4. OUTLIERS ────────────────────────────────────────────────────────────────

def detect_outliers(df, cols=None, method="iqr"):
    if cols is None:
        cols = df.select_dtypes("number").columns.tolist()
    results = {}
    for col in cols:
        data = df[col].dropna()
        if method == "iqr":
            Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
            outliers = data[(data < lower) | (data > upper)]
        elif method == "zscore":
            z = np.abs(stats.zscore(data))
            outliers = data[z > 3]
        results[col] = {
            "n_outliers": len(outliers),
            "pct": f"{len(outliers)/len(data)*100:.2f}%",
            "min": data.min(), "max": data.max(),
        }
    return pd.DataFrame(results).T

print(detect_outliers(df))

# ── 5. RELACIONES BIVARIADAS ──────────────────────────────────────────────────

def bivariate_num_vs_target(df, num_cols, target, task="regression"):
    n = len(num_cols)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, num_cols):
        if task == "regression":
            ax.scatter(df[col], df[target], alpha=0.3, s=10)
            m, b, r, p, _ = stats.linregress(df[[col, target]].dropna()[col],
                                               df[[col, target]].dropna()[target])
            ax.plot(df[col].dropna().sort_values(),
                    m * df[col].dropna().sort_values() + b, "r-", linewidth=2)
            ax.set_title(f"{col}\nr={r:.2f}  p={p:.3f}")
        else:
            sns.boxplot(data=df, x=target, y=col, ax=ax)
            ax.set_title(col)
    plt.tight_layout()
    plt.show()

def bivariate_cat_vs_target(df, cat_cols, target, task="classification"):
    n = len(cat_cols)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, cat_cols):
        if task == "classification":
            pd.crosstab(df[col], df[target], normalize="index").plot.bar(
                ax=ax, stacked=True, colormap="Set2"
            )
            ax.set_title(f"{col} vs {target}")
            ax.legend(title=target, bbox_to_anchor=(1, 1))
        else:
            sns.barplot(data=df, x=col, y=target, errorbar="ci", ax=ax)
            ax.set_title(f"{col} vs {target}")
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()

# ── 6. CORRELACIONES ─────────────────────────────────────────────────────────

def correlation_analysis(df, method="pearson", threshold=0.3):
    num_df = df.select_dtypes("number")
    corr = num_df.corr(method=method)

    # Heatmap
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(max(6, len(corr) * 0.8), max(5, len(corr) * 0.7)))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, center=0, linewidths=0.5, ax=ax)
    ax.set_title(f"Correlaciones ({method.title()})")
    plt.tight_layout()
    plt.show()

    # Pares de alta correlación
    pairs = (
        corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool))
        .stack()
        .reset_index()
        .rename(columns={"level_0": "var1", "level_1": "var2", 0: "corr"})
        .assign(abs_corr=lambda x: x["corr"].abs())
        .sort_values("abs_corr", ascending=False)
    )
    high_corr = pairs[pairs["abs_corr"] >= threshold]
    print(f"\nPares con |corr| >= {threshold}:")
    print(high_corr.to_string(index=False))
    return corr

# ── 7. PAIRPLOT RÁPIDO ────────────────────────────────────────────────────────

def quick_pairplot(df, target=None, max_cols=6):
    num_cols = df.select_dtypes("number").columns[:max_cols].tolist()
    plot_df  = df[num_cols + ([target] if target and target not in num_cols else [])]
    sns.pairplot(plot_df, hue=target, diag_kind="kde",
                 plot_kws={"alpha": 0.4, "s": 15}, height=2)
    plt.suptitle("Pairplot", y=1.02)
    plt.show()

# ── 8. ANÁLISIS DE TARGET ────────────────────────────────────────────────────

def analyze_target(df, target, task="classification"):
    print(f"\n=== TARGET: {target} ===")
    if task == "classification":
        vc = df[target].value_counts()
        print(vc)
        print(f"\nProporción:\n{df[target].value_counts(normalize=True).round(3)}")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        vc.plot.bar(ax=axes[0], color="steelblue")
        axes[0].set_title("Conteo por clase")
        vc.plot.pie(ax=axes[1], autopct="%1.1f%%")
        axes[1].set_title("Proporción")
        plt.tight_layout()
        plt.show()
        # Clases desbalanceadas
        ratio = vc.max() / vc.min()
        if ratio > 5:
            print(f"\n⚠ DESBALANCEO ALTO: ratio={ratio:.1f}. Considerar oversampling/undersampling.")
    else:
        sns.histplot(df[target].dropna(), kde=True)
        plt.title(f"Distribución de {target}")
        plt.show()
        s = df[target].describe()
        skew = df[target].skew()
        print(s)
        print(f"Skewness: {skew:.3f}")
        if abs(skew) > 1:
            print(f"⚠ Distribución sesgada ({skew:.2f}). Considerar transformación log/sqrt.")

# ── 9. RESUMEN EDA AUTOMÁTICO ────────────────────────────────────────────────

def full_eda(df, target=None, task="classification"):
    print("\n" + "=" * 60)
    print("1. OVERVIEW")
    overview(df)

    print("\n" + "=" * 60)
    print("2. CALIDAD DE DATOS")
    print(data_quality_report(df))

    print("\n" + "=" * 60)
    print("3. OUTLIERS")
    print(detect_outliers(df))

    num_cols = df.select_dtypes("number").columns.tolist()
    cat_cols = df.select_dtypes(["object", "category"]).columns.tolist()
    if target in num_cols: num_cols.remove(target)
    if target in cat_cols: cat_cols.remove(target)

    print("\n" + "=" * 60)
    print("4. DISTRIBUCIONES NUMÉRICAS")
    if num_cols:
        plot_numeric_distributions(df, num_cols[:6])

    print("\n" + "=" * 60)
    print("5. DISTRIBUCIONES CATEGÓRICAS")
    if cat_cols:
        plot_categorical_distributions(df, cat_cols[:4])

    print("\n" + "=" * 60)
    print("6. CORRELACIONES")
    if len(num_cols) > 1:
        correlation_analysis(df)

    if target:
        print("\n" + "=" * 60)
        print("7. ANÁLISIS DEL TARGET")
        analyze_target(df, target, task)


# Ejemplo de uso:
full_eda(df, target="survived", task="classification")
