"""
================================================================================
  FEATURE ENGINEERING — Técnicas para Crear y Transformar Features
================================================================================
  "Features > Algoritmos": un buen dataset supera a un algoritmo complejo.
================================================================================
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split

np.random.seed(42)
n = 1000
df = pd.DataFrame({
    "edad":     np.random.randint(18, 70, n),
    "salario":  np.random.exponential(50000, n),
    "score":    np.random.normal(70, 15, n).clip(0, 100),
    "ciudad":   np.random.choice(["Lima", "Bogotá", "CDMX", "BA"], n),
    "genero":   np.random.choice(["M", "F"], n),
    "fecha_reg":pd.date_range("2020-01-01", periods=n, freq="6h"),
    "compras":  np.random.poisson(5, n),
    "target":   np.random.randint(0, 2, n),
})

# ── FEATURES NUMÉRICAS ────────────────────────────────────────────────────────

# Transformaciones de distribución
df["log_salario"]   = np.log1p(df["salario"])           # sesgo positivo → más normal
df["sqrt_compras"]  = np.sqrt(df["compras"])            # conteos
df["cbrt_compras"]  = np.cbrt(df["compras"])            # cúbica (menos agresiva)
df["box_cox_score"] = df["score"] ** 0.5                # potencia manual

# Binning (discretización)
df["edad_grupo"] = pd.cut(df["edad"], bins=[0, 25, 35, 50, 100],
                           labels=["joven", "adulto", "maduro", "mayor"])
df["score_q"]    = pd.qcut(df["score"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])

# Interacciones numéricas
df["ratio_score_edad"]   = df["score"] / (df["edad"] + 1)
df["diff_score_salario"] = df["score"] - df["salario"].rank(pct=True) * 100
df["producto"]           = df["score"] * df["compras"]

# Ranking y percentiles
df["score_rank"]    = df["score"].rank()
df["score_pct"]     = df["score"].rank(pct=True)           # percentil 0-1
df["score_pct100"]  = df["score"].rank(pct=True) * 100     # percentil 0-100

# Winsorizing (recortar outliers)
q_low  = df["salario"].quantile(0.01)
q_high = df["salario"].quantile(0.99)
df["salario_w"] = df["salario"].clip(lower=q_low, upper=q_high)

# Features de distancia
df["edad_dist_media"] = np.abs(df["edad"] - df["edad"].mean())
df["salario_zscore"]  = (df["salario"] - df["salario"].mean()) / df["salario"].std()

# Indicadores booleanos
df["tiene_muchas_compras"] = (df["compras"] > df["compras"].quantile(0.75)).astype(int)
df["score_alto"]           = (df["score"] >= 80).astype(int)
df["es_nulo_score"]        = df["score"].isna().astype(int)  # indicador de nulo

# ── FEATURES CATEGÓRICAS ──────────────────────────────────────────────────────

# One-Hot Encoding
dummies = pd.get_dummies(df["ciudad"], prefix="ciudad", drop_first=True)
df = pd.concat([df, dummies], axis=1)

# Frequency Encoding — reemplaza categoría por su frecuencia
freq_map = df["ciudad"].value_counts(normalize=True)
df["ciudad_freq"] = df["ciudad"].map(freq_map)

# Target Encoding — reemplaza por la media del target
# CUIDADO: solo fit en train, riesgo de leakage
def target_encode(train_df, val_df, col, target, smoothing=10):
    global_mean = train_df[target].mean()
    stats_enc = train_df.groupby(col)[target].agg(["mean", "count"])
    stats_enc["smooth"] = (
        (stats_enc["mean"] * stats_enc["count"] + global_mean * smoothing)
        / (stats_enc["count"] + smoothing)
    )
    train_encoded = train_df[col].map(stats_enc["smooth"])
    val_encoded   = val_df[col].map(stats_enc["smooth"]).fillna(global_mean)
    return train_encoded, val_encoded

train_df = df.sample(frac=0.8, random_state=42)
val_df   = df.drop(train_df.index)
train_df["ciudad_te"], val_df["ciudad_te"] = target_encode(
    train_df, val_df, "ciudad", "target"
)

# Count Encoding — cuenta ocurrencias
df["ciudad_count"] = df["ciudad"].map(df["ciudad"].value_counts())

# Ordinal Encoding manual
orden_talla = {"joven": 0, "adulto": 1, "maduro": 2, "mayor": 3}
df["edad_grupo_enc"] = df["edad_grupo"].map(orden_talla)

# Hash Encoding — para alta cardinalidad (muchas categorías)
from sklearn.feature_extraction import FeatureHasher
fh = FeatureHasher(n_features=8, input_type="string")
ciudad_hash = fh.transform(df["ciudad"].apply(lambda x: [x]))
ciudad_hash_df = pd.DataFrame(ciudad_hash.toarray(), columns=[f"hash_{i}" for i in range(8)])

# ── FEATURES TEMPORALES ───────────────────────────────────────────────────────

df["year"]          = df["fecha_reg"].dt.year
df["month"]         = df["fecha_reg"].dt.month
df["day"]           = df["fecha_reg"].dt.day
df["hour"]          = df["fecha_reg"].dt.hour
df["dayofweek"]     = df["fecha_reg"].dt.dayofweek   # 0=lunes
df["dayofyear"]     = df["fecha_reg"].dt.dayofyear
df["quarter"]       = df["fecha_reg"].dt.quarter
df["is_weekend"]    = (df["fecha_reg"].dt.dayofweek >= 5).astype(int)
df["is_month_end"]  = df["fecha_reg"].dt.is_month_end.astype(int)
df["week"]          = df["fecha_reg"].dt.isocalendar().week.astype(int)

# Codificación cíclica (mejor que lineal para features periódicas)
# Problema: el modelo no sabe que mes 12 está cerca de mes 1
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
df["dow_sin"]   = np.sin(2 * np.pi * df["dayofweek"] / 7)
df["dow_cos"]   = np.cos(2 * np.pi * df["dayofweek"] / 7)

# Días desde un evento de referencia
reference = pd.Timestamp("2020-01-01")
df["dias_desde_inicio"] = (df["fecha_reg"] - reference).dt.days

# Diferencias temporales (para series de tiempo)
df_sorted = df.sort_values("fecha_reg")
df_sorted["lag_1"]  = df_sorted["compras"].shift(1)   # valor anterior
df_sorted["lag_7"]  = df_sorted["compras"].shift(7)   # 7 periodos atrás
df_sorted["diff_1"] = df_sorted["compras"].diff(1)    # diferencia vs anterior

# ── FEATURES DE TEXTO ────────────────────────────────────────────────────────

# TF-IDF (ver 11-nlp-basics.py para detalle)
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

corpus = ["el gato come", "el perro corre", "el gato corre"]
tfidf = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(corpus)
# Features básicas de texto
texts = pd.Series(["hola mundo", "python es genial", "data science"])
text_df = pd.DataFrame({
    "char_count":   texts.str.len(),
    "word_count":   texts.str.split().str.len(),
    "unique_words": texts.str.split().apply(lambda x: len(set(x))),
    "avg_word_len": texts.str.split().apply(lambda x: np.mean([len(w) for w in x])),
    "has_number":   texts.str.contains(r"\d").astype(int),
    "upper_ratio":  texts.apply(lambda x: sum(c.isupper() for c in x) / len(x) if len(x) > 0 else 0),
})

# ── POLYNOMIAL FEATURES ───────────────────────────────────────────────────────

# Crea interacciones y potencias automáticamente
# CUIDADO: explota en dimensionalidad  →  usar con pocas features seleccionadas
X_small = df[["edad", "score", "compras"]].fillna(0)
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
X_poly = poly.fit_transform(X_small)
poly.get_feature_names_out(["edad", "score", "compras"])
# ['edad', 'score', 'compras', 'edad^2', 'edad score', 'edad compras',
#  'score^2', 'score compras', 'compras^2']

# Solo interacciones (sin potencias)
poly_int = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_int = poly_int.fit_transform(X_small)

# ── AGGREGATION FEATURES (por grupo) ─────────────────────────────────────────
# Patrón muy común en competencias de Kaggle

agg_stats = df.groupby("ciudad")["score"].agg(
    score_mean="mean",
    score_std="std",
    score_max="max",
    score_min="min",
    score_count="count"
).reset_index()

df = df.merge(agg_stats, on="ciudad", how="left")
df["score_diff_from_city_mean"] = df["score"] - df["score_mean"]
df["score_pct_in_city"] = df["score"].rank() / len(df)

# ── FEATURE SELECTION ─────────────────────────────────────────────────────────

from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, mutual_info_classif,
    SelectFromModel, RFE
)
from sklearn.ensemble import RandomForestClassifier

X_model = df.select_dtypes("number").drop("target", axis=1).fillna(0)
y = df["target"]

# Eliminar constantes
vt = VarianceThreshold(threshold=0.01)
X_vt = vt.fit_transform(X_model)
removed_constant = X_model.columns[~vt.get_support()]
print(f"Features eliminadas (poca varianza): {list(removed_constant)}")

# Selección por correlación con target
X_for_corr = pd.concat([X_model, y], axis=1)
corr_with_target = X_for_corr.corr()["target"].abs().sort_values(ascending=False)
top_features = corr_with_target[1:].head(10).index.tolist()

# Selección por información mutua (detecta no-linealidades)
mi = mutual_info_classif(X_model.fillna(0), y, random_state=42)
mi_df = pd.Series(mi, index=X_model.columns).sort_values(ascending=False)
print("\nTop 10 por Mutual Info:")
print(mi_df.head(10))

# SelectFromModel (importancia del árbol)
sf = SelectFromModel(RandomForestClassifier(n_estimators=50, random_state=42),
                     threshold="median")
sf.fit(X_model, y)
selected = X_model.columns[sf.get_support()].tolist()
print(f"\nFeatures seleccionadas por RF: {selected}")

# ── FEATURE CREATION DESDE DOMINIO ────────────────────────────────────────────
"""
PRINCIPIOS PARA CREAR FEATURES ÚTILES:
1. Ratios entre features correlacionadas (A/B normaliza la escala)
2. Diferencias vs promedios grupales (cuán diferente es del grupo)
3. Interacciones entre features que combinan factores
4. Transformaciones de distribución (log, sqrt, Box-Cox)
5. Features temporales cíclicas (sin/cos para periodicidad)
6. Indicadores de nulos (el hecho de ser nulo puede ser informativo)
7. Conteos y agregaciones por grupos (estadísticas de alto nivel)
8. Features de texto: longitud, densidad, características léxicas

ERRORES COMUNES:
- Crear features en train+test juntos (leakage)
- No escalar features numéricas para modelos sensibles a escala
- Too many features sin selección (curse of dimensionality)
- Encoding sin holdout set (target encoding muy sensible a esto)
"""

# ── PIPELINE DE FEATURE ENGINEERING ──────────────────────────────────────────

from sklearn.base import BaseEstimator, TransformerMixin

class CustomFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformer personalizado que se integra en sklearn Pipelines."""

    def fit(self, X, y=None):
        # Aprender estadísticas del train
        if isinstance(X, pd.DataFrame):
            self.col_means_ = X.select_dtypes("number").mean()
        return self

    def transform(self, X, y=None):
        X = X.copy()
        if isinstance(X, pd.DataFrame):
            num_cols = X.select_dtypes("number").columns
            for col in num_cols:
                X[f"{col}_log"] = np.log1p(X[col].clip(lower=0))
        return X

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

pipe = Pipeline([
    ("fe",  CustomFeatureEngineer()),
    ("scl", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=50, random_state=42)),
])
