"""
================================================================================
  SCIKIT-LEARN CHEATSHEET — Preprocesamiento de Datos
================================================================================
"""
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import (
    SelectKBest, f_classif, f_regression,
    RFE, SelectFromModel, VarianceThreshold
)
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    LabelEncoder, OrdinalEncoder, OneHotEncoder,
    PolynomialFeatures, FunctionTransformer, Binarizer,
    PowerTransformer, QuantileTransformer, Normalizer,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.model_selection import train_test_split, cross_val_score, KFold

# ── TRAIN / TEST SPLIT ────────────────────────────────────────────────────────

X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, 1000)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% test
    random_state=42,
    stratify=y            # mantiene proporción de clases (clasificación)
)

# ── ESCALADO (SCALING) ────────────────────────────────────────────────────────
# SIEMPRE: fit en train, transform en train y test

# StandardScaler: (x - mean) / std  →  media=0, std=1
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # fit + transform
X_test_s  = scaler.transform(X_test)         # solo transform
scaler.mean_; scaler.scale_                  # atributos aprendidos

# MinMaxScaler: (x - min) / (max - min)  →  rango [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
X_train_m = scaler.fit_transform(X_train)
scaler.data_min_; scaler.data_max_

# RobustScaler: usa IQR  →  resistente a outliers
scaler = RobustScaler()
X_train_r = scaler.fit_transform(X_train)

# Normalizer: normaliza cada fila (muestra) a norma unitaria
norm = Normalizer(norm="l2")   # "l1", "l2", "max"
X_norm = norm.fit_transform(X_train)

# PowerTransformer: hace la distribución más gaussiana
pt = PowerTransformer(method="yeo-johnson")  # "box-cox" solo para positivos
X_pt = pt.fit_transform(X_train)

# QuantileTransformer: mapea a distribución uniforme o normal
qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000)
X_qt = qt.fit_transform(X_train)

# Invertir transformación
X_original = scaler.inverse_transform(X_train_s)

# ── IMPUTACIÓN DE NULOS ───────────────────────────────────────────────────────

X_missing = X_train.copy()
X_missing[np.random.rand(*X_missing.shape) < 0.1] = np.nan

# SimpleImputer
imp = SimpleImputer(strategy="mean")      # "mean", "median", "most_frequent", "constant"
imp = SimpleImputer(strategy="constant", fill_value=0)
X_imp = imp.fit_transform(X_missing)

# KNN Imputer — usa los k vecinos más cercanos
knn_imp = KNNImputer(n_neighbors=5)
X_knn   = knn_imp.fit_transform(X_missing)

# ── ENCODING DE VARIABLES CATEGÓRICAS ────────────────────────────────────────

df = pd.DataFrame({
    "color":   ["rojo", "azul", "verde", "rojo"],
    "talla":   ["S", "M", "L", "XL"],
    "target":  [0, 1, 1, 0],
})

# LabelEncoder — solo para la variable target (y), NO para features
le = LabelEncoder()
le.fit_transform(["gato", "perro", "pez", "gato"])  # [0 2 1 0]
le.classes_   # ['gato' 'perro' 'pez']

# OrdinalEncoder — para features ordinales (preserva orden)
oe = OrdinalEncoder(categories=[["S", "M", "L", "XL"]])
oe.fit_transform(df[["talla"]])   # [[0.] [1.] [2.] [3.]]

# OneHotEncoder — para features nominales (sin orden)
ohe = OneHotEncoder(drop="first",  # evita multicolinealidad
                    sparse_output=False,
                    handle_unknown="ignore")
ohe.fit_transform(df[["color"]])
ohe.categories_
ohe.get_feature_names_out()

# Pandas get_dummies (alternativa rápida)
pd.get_dummies(df["color"], drop_first=True)

# ── FEATURE ENGINEERING ──────────────────────────────────────────────────────

# Polynomial features — crea interacciones y potencias
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
X_poly = poly.fit_transform(X_train[:, :3])  # solo 3 columnas (explota en dimensión)
poly.get_feature_names_out(["x1", "x2", "x3"])

# Custom transformations
log_t = FunctionTransformer(np.log1p, inverse_func=np.expm1)
X_log = log_t.fit_transform(np.abs(X_train) + 1)

# Binarizer
bin_t = Binarizer(threshold=0.0)
X_bin = bin_t.transform(X_train)

# ── SELECCIÓN DE FEATURES ─────────────────────────────────────────────────────

# Eliminar features con varianza baja (constantes)
vt = VarianceThreshold(threshold=0.01)
X_var = vt.fit_transform(X_train)
vt.get_feature_names_out()

# Univariate — selecciona K mejores según test estadístico
#   Clasificación: f_classif (ANOVA F), chi2 (solo positivos), mutual_info_classif
#   Regresión: f_regression, mutual_info_regression
skb = SelectKBest(score_func=f_classif, k=5)
X_best = skb.fit_transform(X_train, y_train)
skb.scores_        # score de cada feature
skb.pvalues_       # p-valores
skb.get_feature_names_out()

# Recursive Feature Elimination (RFE)
from sklearn.linear_model import LogisticRegression
rfe = RFE(estimator=LogisticRegression(), n_features_to_select=5, step=1)
rfe.fit(X_train, y_train)
rfe.support_    # máscara de features seleccionadas
rfe.ranking_    # ranking

# SelectFromModel — basado en importancia del modelo
from sklearn.ensemble import RandomForestClassifier
sfm = SelectFromModel(RandomForestClassifier(n_estimators=50), threshold="median")
sfm.fit(X_train, y_train)
X_sfm = sfm.transform(X_train)

# ── PCA — REDUCCIÓN DE DIMENSIONALIDAD ────────────────────────────────────────

pca = PCA(n_components=2)           # número fijo de componentes
pca = PCA(n_components=0.95)        # varianza explicada deseada
pca = PCA(n_components="mle")       # estimación automática

pca.fit(X_train)
X_pca_train = pca.transform(X_train)
X_pca_test  = pca.transform(X_test)
# o equivalente:
X_pca = pca.fit_transform(X_train)

pca.explained_variance_ratio_       # varianza por componente
pca.explained_variance_ratio_.cumsum()  # varianza acumulada
pca.components_                     # vectores propios
pca.n_components_                   # componentes elegidos

# Scree plot
import matplotlib.pyplot as plt
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Número de componentes"); plt.ylabel("Varianza explicada acumulada")

# Reconstruir
X_reconstructed = pca.inverse_transform(X_pca)

# TruncatedSVD — PCA para matrices sparse (NLP/recomendación)
svd = TruncatedSVD(n_components=50)
X_svd = svd.fit_transform(X_train)

# ── COLUMN TRANSFORMER ────────────────────────────────────────────────────────
# Aplica distintas transformaciones a distintas columnas

df_raw = pd.DataFrame({
    "edad":     [25, np.nan, 35, 28],
    "salario":  [50000, 60000, np.nan, 45000],
    "genero":   ["M", "F", "M", "F"],
    "nivel":    ["medio", "alto", "bajo", "alto"],
    "target":   [0, 1, 0, 1],
})

X = df_raw.drop("target", axis=1)
y = df_raw["target"]

num_features  = ["edad", "salario"]
cat_features  = ["genero"]
ord_features  = ["nivel"]

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

ord_transformer = Pipeline([
    ("ordinal", OrdinalEncoder(categories=[["bajo", "medio", "alto"]])),
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features),
    ("ord", ord_transformer, ord_features),
], remainder="drop")   # "passthrough" para pasar columnas sin transformar

X_processed = preprocessor.fit_transform(X)
# obtener nombres de columnas:
preprocessor.get_feature_names_out()

# ── PIPELINE COMPLETO ────────────────────────────────────────────────────────

from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier",   LogisticRegression()),
])

pipeline.fit(X, y)
pipeline.predict(X)
pipeline.predict_proba(X)

# Acceder a un paso
pipeline["preprocessor"]
pipeline.named_steps["classifier"]

# make_pipeline — sin nombres explícitos
pipe = make_pipeline(StandardScaler(), PCA(n_components=5), LogisticRegression())
pipe.fit(X_train, y_train)

# ── CROSS VALIDATION ─────────────────────────────────────────────────────────

from sklearn.model_selection import (
    cross_val_score, cross_validate,
    KFold, StratifiedKFold, LeaveOneOut,
    ShuffleSplit, GroupKFold
)

# Básico
scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
scores.mean(); scores.std()

# Múltiples métricas
cv_results = cross_validate(pipeline, X, y, cv=5,
                             scoring=["accuracy", "roc_auc"],
                             return_train_score=True)

# Estrategias de CV
kf  = KFold(n_splits=5, shuffle=True, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # mantiene proporción
loo = LeaveOneOut()
ss  = ShuffleSplit(n_splits=10, test_size=0.2, random_state=42)

for train_idx, val_idx in skf.split(X_train, y_train):
    X_fold_train = X_train[train_idx]
    X_fold_val   = X_train[val_idx]

# ── BÚSQUEDA DE HIPERPARÁMETROS ───────────────────────────────────────────────

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import uniform, randint

# Grid Search — exhaustivo
param_grid = {
    "classifier__C":        [0.001, 0.01, 0.1, 1, 10, 100],
    "classifier__penalty":  ["l1", "l2"],
    "classifier__solver":   ["liblinear"],
}

gs = GridSearchCV(pipeline, param_grid, cv=5, scoring="roc_auc",
                  n_jobs=-1, verbose=1, refit=True)
gs.fit(X_train, y_train)
gs.best_params_
gs.best_score_
gs.best_estimator_
pd.DataFrame(gs.cv_results_).sort_values("mean_test_score", ascending=False)

# Random Search — más eficiente en espacios grandes
param_dist = {
    "classifier__C":       uniform(loc=0, scale=100),  # distribución continua
    "classifier__penalty": ["l1", "l2"],
}

rs = RandomizedSearchCV(pipeline, param_dist, n_iter=50,
                        cv=5, scoring="roc_auc", n_jobs=-1, random_state=42)
rs.fit(X_train, y_train)
rs.best_params_
