"""
================================================================================
  SCIKIT-LEARN CHEATSHEET — Modelos Supervisados
================================================================================
  CLASIFICACIÓN: predice una clase (categoría)
  REGRESIÓN:     predice un valor continuo

  API unificada:
    model.fit(X_train, y_train)     ← entrenar
    model.predict(X)                ← predicción
    model.predict_proba(X)          ← probabilidades (clasificación)
    model.score(X, y)               ← métrica por defecto
    model.get_params()              ← hiperparámetros
================================================================================
"""
import numpy as np
import pandas as pd
from sklearn.datasets import (
    make_classification, make_regression,
    make_moons, make_circles, load_breast_cancer, load_diabetes
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Datasets de práctica
X_cls, y_cls = make_classification(n_samples=1000, n_features=20,
                                    n_informative=10, n_redundant=5,
                                    random_state=42)
X_reg, y_reg = make_regression(n_samples=1000, n_features=20,
                                n_informative=10, noise=0.5, random_state=42)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_cs = scaler.fit_transform(X_train_c)
X_test_cs  = scaler.transform(X_test_c)

# ── REGRESIÓN LINEAL ──────────────────────────────────────────────────────────

from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    LogisticRegression, SGDClassifier, SGDRegressor,
    BayesianRidge, HuberRegressor
)

# Linear Regression (OLS)
lr = LinearRegression(fit_intercept=True)
lr.fit(X_train_r, y_train_r)
lr.coef_          # pesos de cada feature
lr.intercept_     # sesgo

# Ridge (L2 regularización — encoge coeficientes, nunca a 0)
ridge = Ridge(alpha=1.0)          # alpha: fuerza de regularización
ridge.fit(X_train_r, y_train_r)

# Lasso (L1 regularización — hace coeficientes exactamente 0 = selección features)
lasso = Lasso(alpha=0.01, max_iter=5000)
lasso.fit(X_train_r, y_train_r)
np.sum(lasso.coef_ != 0)   # features seleccionadas

# ElasticNet (mezcla L1 + L2)
en = ElasticNet(alpha=0.01, l1_ratio=0.5)  # l1_ratio: mezcla L1/L2
en.fit(X_train_r, y_train_r)

# HuberRegressor — robusto a outliers
hub = HuberRegressor(epsilon=1.35)
hub.fit(X_train_r, y_train_r)

# ── REGRESIÓN LOGÍSTICA (CLASIFICACIÓN) ───────────────────────────────────────

log_reg = LogisticRegression(
    C=1.0,                  # inverso de regularización (mayor C = menos regularización)
    penalty="l2",           # "l1", "l2", "elasticnet", None
    solver="lbfgs",         # "liblinear" (l1), "saga" (todas), "lbfgs" (l2)
    max_iter=1000,
    multi_class="auto",     # "ovr" (uno vs resto), "multinomial"
    class_weight="balanced" # útil para clases desbalanceadas
)
log_reg.fit(X_train_cs, y_train_c)
log_reg.predict(X_test_cs)
log_reg.predict_proba(X_test_cs)  # probabilidad por clase
log_reg.coef_; log_reg.intercept_

# ── SUPPORT VECTOR MACHINES (SVM) ─────────────────────────────────────────────

from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR

# SVC — clasificación
svc = SVC(
    C=1.0,              # margen
    kernel="rbf",       # "linear", "poly", "rbf", "sigmoid"
    gamma="scale",      # "scale", "auto" o float  (rbf)
    degree=3,           # solo para "poly"
    probability=True,   # habilita predict_proba (más lento)
    class_weight="balanced"
)
svc.fit(X_train_cs, y_train_c)
svc.support_vectors_    # vectores de soporte
svc.n_support_          # cantidad por clase

# SVR — regresión
svr = SVR(kernel="rbf", C=1.0, epsilon=0.1)
svr.fit(X_train_cs, y_train_r)

# LinearSVC — más rápido para datasets grandes
lsvc = LinearSVC(C=1.0, max_iter=5000)

# ── K-NEAREST NEIGHBORS ───────────────────────────────────────────────────────

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

knn = KNeighborsClassifier(
    n_neighbors=5,
    metric="minkowski",   # "euclidean", "manhattan", "cosine"
    weights="uniform",    # "distance" pesa por distancia
    algorithm="auto"      # "ball_tree", "kd_tree", "brute"
)
knn.fit(X_train_cs, y_train_c)
knn.kneighbors(X_test_cs[:1])   # distancias e índices de vecinos

knn_reg = KNeighborsRegressor(n_neighbors=5)

# ── ÁRBOLES DE DECISIÓN ───────────────────────────────────────────────────────

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree

dt = DecisionTreeClassifier(
    max_depth=5,              # profundidad máxima (None = sin límite)
    min_samples_split=20,     # mínimo de muestras para dividir
    min_samples_leaf=10,      # mínimo de muestras en hoja
    max_features=None,        # "sqrt", "log2", int, float
    criterion="gini",         # "gini", "entropy"
    class_weight="balanced",
    random_state=42
)
dt.fit(X_train_c, y_train_c)
dt.feature_importances_        # importancia de cada feature
dt.max_depth                   # profundidad real
dt.tree_.node_count            # número de nodos

# Visualizar
print(export_text(dt, feature_names=[f"f{i}" for i in range(X_train_c.shape[1])]))
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(20, 8))
plot_tree(dt, filled=True, max_depth=3, ax=ax, feature_names=[f"f{i}" for i in range(20)])

# ── RANDOM FOREST ────────────────────────────────────────────────────────────

from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, ExtraTreesClassifier,
    BaggingClassifier, VotingClassifier, StackingClassifier
)

rf = RandomForestClassifier(
    n_estimators=100,       # número de árboles
    max_depth=None,
    max_features="sqrt",    # features por árbol ("sqrt" recomendado clasificación)
    min_samples_leaf=1,
    bootstrap=True,         # sampling con reemplazo
    oob_score=True,         # out-of-bag score (estimación del error)
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train_c, y_train_c)
rf.feature_importances_
rf.oob_score_               # accuracy sin usar el test set

# Feature importance plot
import matplotlib.pyplot as plt
idx = np.argsort(rf.feature_importances_)[::-1]
plt.bar(range(20), rf.feature_importances_[idx])
plt.xticks(range(20), [f"f{i}" for i in idx], rotation=90)

rf_reg = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)

# Extra Trees — más aleatorio, más rápido
et = ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=42)

# ── GRADIENT BOOSTING ────────────────────────────────────────────────────────

gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,   # shrinkage
    max_depth=3,         # shallow trees recomendado
    subsample=0.8,       # fracción de muestras por árbol (stochastic GB)
    max_features="sqrt",
    random_state=42
)
gb.fit(X_train_c, y_train_c)
gb.train_score_          # pérdida en entrenamiento por iteración

# HistGradientBoosting — mucho más rápido (como LightGBM)
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

hgb = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.1,
    max_depth=None,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=0.0,
    early_stopping=True,
    n_iter_no_change=10,
    random_state=42
)
hgb.fit(X_train_c, y_train_c)
# Maneja nulos nativamente, no necesita StandardScaler

# AdaBoost
ada = AdaBoostClassifier(
    n_estimators=50,
    learning_rate=1.0,
    random_state=42
)

# ── XGBOOST (externo, muy usado en ML) ────────────────────────────────────────
# pip install xgboost

try:
    import xgboost as xgb

    xgb_clf = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0,          # L1
        reg_lambda=1,         # L2
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    xgb_clf.fit(X_train_c, y_train_c,
                eval_set=[(X_test_c, y_test_c)],
                early_stopping_rounds=10,
                verbose=False)
    xgb_clf.feature_importances_

    xgb_reg = xgb.XGBRegressor(n_estimators=200, learning_rate=0.1)
except ImportError:
    print("pip install xgboost")

# ── LIGHTGBM (externo, muy rápido) ────────────────────────────────────────────
# pip install lightgbm

try:
    import lightgbm as lgb

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.1,
        num_leaves=31,        # complejidad del árbol (vs max_depth)
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0,
        reg_lambda=0,
        n_jobs=-1,
        random_state=42
    )
    lgb_clf.fit(X_train_c, y_train_c,
                eval_set=[(X_test_c, y_test_c)],
                callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)])
except ImportError:
    print("pip install lightgbm")

# ── NAIVE BAYES ───────────────────────────────────────────────────────────────

from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB

gnb = GaussianNB()                  # features continuas (distribución normal)
gnb.fit(X_train_c, y_train_c)
gnb.var_; gnb.theta_                # varianza y media por clase

mnb = MultinomialNB(alpha=1.0)      # conteos (texto, frecuencias) — debe ser >= 0
bnb = BernoulliNB(alpha=1.0)        # features binarias

# ── ENSEMBLES: VOTING & STACKING ─────────────────────────────────────────────

from sklearn.linear_model import LogisticRegression

# Voting Classifier
vot = VotingClassifier([
    ("lr",  LogisticRegression()),
    ("rf",  RandomForestClassifier(n_estimators=50)),
    ("svc", SVC(probability=True)),
], voting="soft")   # "hard" = mayoría de votos, "soft" = probabilidades promedio

# Stacking
from sklearn.ensemble import StackingClassifier
stack = StackingClassifier(
    estimators=[
        ("rf",  RandomForestClassifier(n_estimators=50)),
        ("gb",  GradientBoostingClassifier(n_estimators=50)),
    ],
    final_estimator=LogisticRegression(),
    cv=5,
    stack_method="predict_proba"
)

# ── REGRESIÓN: MODELOS EXTRA ──────────────────────────────────────────────────

# Polinomial + Linear Regression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
poly_lr = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
poly_lr.fit(X_train_r[:, :3], y_train_r)

# ── MULTICLASE ───────────────────────────────────────────────────────────────

X_mc, y_mc = make_classification(n_classes=3, n_clusters_per_class=1,
                                  n_samples=500, n_features=10,
                                  n_informative=5, random_state=42)
X_tr_mc, X_te_mc, y_tr_mc, y_te_mc = train_test_split(X_mc, y_mc, test_size=0.2)

from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier

# OneVsRest — entrena N clasificadores binarios
ovr = OneVsRestClassifier(SVC())
ovr.fit(X_tr_mc, y_tr_mc)

# OneVsOne — entrena N*(N-1)/2 clasificadores
ovo = OneVsOneClassifier(SVC())

# Nativo en la mayoría de modelos:
lg_mc = LogisticRegression(multi_class="multinomial", solver="lbfgs")
rf_mc = RandomForestClassifier()   # maneja multiclase nativamente

# ── MULTILABEL ───────────────────────────────────────────────────────────────

from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier

X_ml, y_ml = make_multilabel_classification(n_samples=500, n_labels=3)
mo = MultiOutputClassifier(RandomForestClassifier())
mo.fit(X_ml, y_ml)
mo.predict(X_ml)

# ── TABLA RESUMEN ─────────────────────────────────────────────────────────────
"""
MODELO              | TIPO          | CUÁNDO USARLO
--------------------|---------------|--------------------------------------------
LinearRegression    | Regresión     | Baseline, relaciones lineales
Ridge/Lasso         | Regresión     | Con multicolinealidad o muchas features
LogisticRegression  | Clasificación | Baseline, probabilidades calibradas
KNN                 | Ambos         | Pequeños datasets, no requiere entrenamiento
DecisionTree        | Ambos         | Interpretable, reglas simples
RandomForest        | Ambos         | Robusto, importancia de features, poco tuning
GradientBoosting    | Ambos         | Alta precisión, requiere más tuning
HistGradientBoosting| Ambos         | GB rápido (reemplaza XGBoost/LightGBM)
XGBoost             | Ambos         | Competiciones, datasets medianos/grandes
LightGBM            | Ambos         | Muy rápido, datasets grandes
SVM                 | Ambos         | Alta dimensión, datasets medianos
NaiveBayes          | Clasificación | NLP, texto, muy rápido
"""
