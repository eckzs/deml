"""
================================================================================
  ML WORKFLOW — Pipeline Completo de Machine Learning
================================================================================
  Plantilla profesional reutilizable para proyectos de clasificación/regresión.
  Incluye: preprocesamiento → CV → tuning → evaluación → interpretabilidad
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    cross_validate, GridSearchCV, RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# ── PASO 1: CARGAR Y DIVIDIR DATOS ───────────────────────────────────────────

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print(f"Shape: {X.shape}")
print(f"Clases: {np.unique(y, return_counts=True)}")

# Reservar test set — NO tocar hasta el final
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── PASO 2: PREPROCESAMIENTO ──────────────────────────────────────────────────

# Identificar tipos de columnas
num_cols = X.select_dtypes("number").columns.tolist()
cat_cols = X.select_dtypes(["object", "category"]).columns.tolist()

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    # ("cat", cat_transformer, cat_cols),   # descomenta si hay categóricas
], remainder="drop")

# ── PASO 3: BASELINE RÁPIDO ───────────────────────────────────────────────────
# Siempre establecer un baseline antes de modelos complejos

from sklearn.dummy import DummyClassifier, DummyRegressor

dummy = DummyClassifier(strategy="stratified", random_state=42)
baseline_scores = cross_validate(
    dummy, X_train, y_train, cv=5,
    scoring=["accuracy", "roc_auc"],
    return_train_score=False
)
print(f"\nBaseline Accuracy: {baseline_scores['test_accuracy'].mean():.3f}")
print(f"Baseline ROC AUC:  {baseline_scores['test_roc_auc'].mean():.3f}")

# ── PASO 4: COMPARACIÓN DE MODELOS ───────────────────────────────────────────

models = {
    "Logistic Regression": Pipeline([
        ("prep", preprocessor),
        ("clf",  LogisticRegression(max_iter=1000, C=1.0)),
    ]),
    "Random Forest": Pipeline([
        ("prep", preprocessor),
        ("clf",  RandomForestClassifier(n_estimators=100, random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("prep", preprocessor),
        ("clf",  GradientBoostingClassifier(n_estimators=100, random_state=42)),
    ]),
    "SVM": Pipeline([
        ("prep", preprocessor),
        ("clf",  SVC(kernel="rbf", probability=True, random_state=42)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}
for name, pipeline in models.items():
    cv_res = cross_validate(pipeline, X_train, y_train, cv=cv,
                            scoring=["roc_auc", "f1", "accuracy"],
                            return_train_score=True, n_jobs=-1)
    results[name] = {
        "train_roc_auc": cv_res["train_roc_auc"].mean(),
        "val_roc_auc":   cv_res["test_roc_auc"].mean(),
        "val_roc_std":   cv_res["test_roc_auc"].std(),
        "val_f1":        cv_res["test_f1"].mean(),
        "val_acc":       cv_res["test_accuracy"].mean(),
    }

results_df = pd.DataFrame(results).T.sort_values("val_roc_auc", ascending=False)
print("\n=== COMPARACIÓN DE MODELOS ===")
print(results_df.round(4))

# Visualizar comparación
fig, ax = plt.subplots(figsize=(8, 5))
results_df["val_roc_auc"].plot.bar(ax=ax, yerr=results_df["val_roc_std"],
                                    color="steelblue", capsize=5)
ax.axhline(baseline_scores["test_roc_auc"].mean(), color="red", linestyle="--",
           label=f"Baseline={baseline_scores['test_roc_auc'].mean():.3f}")
ax.set_ylim(0, 1.05)
ax.set_title("ROC AUC por modelo (CV 5-fold)")
ax.set_xlabel("Modelo"); ax.set_ylabel("ROC AUC")
ax.legend(); plt.xticks(rotation=45); plt.tight_layout()

# ── PASO 5: TUNING DEL MEJOR MODELO ──────────────────────────────────────────

# Elegir el mejor (aquí Random Forest)
best_pipeline = models["Random Forest"]

param_grid = {
    "clf__n_estimators":  [50, 100, 200],
    "clf__max_depth":     [None, 10, 20],
    "clf__min_samples_leaf": [1, 5, 10],
    "clf__max_features":  ["sqrt", "log2"],
}

gs = GridSearchCV(
    best_pipeline,
    param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=0,
    refit=True
)
gs.fit(X_train, y_train)

print(f"\n=== BEST PARAMS ===")
print(gs.best_params_)
print(f"Best CV ROC AUC: {gs.best_score_:.4f}")

# Explorar resultados del grid search
cv_df = pd.DataFrame(gs.cv_results_)
cv_df[["params", "mean_test_score", "std_test_score", "rank_test_score"]].sort_values(
    "rank_test_score"
).head(10)

# ── PASO 6: EVALUACIÓN FINAL (TEST SET) ───────────────────────────────────────
# Solo se hace una vez con el modelo final

final_model = gs.best_estimator_
y_pred  = final_model.predict(X_test)
y_proba = final_model.predict_proba(X_test)[:, 1]

print("\n=== EVALUACIÓN FINAL (TEST SET) ===")
print(classification_report(y_test, y_pred,
                              target_names=data.target_names))
print(f"ROC AUC: {roc_auc_score(y_test, y_proba):.4f}")

# Confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred),
    display_labels=data.target_names
).plot(ax=ax, colorbar=False)
ax.set_title("Matriz de Confusión — Test Set")

# Curva ROC
from sklearn.metrics import RocCurveDisplay
RocCurveDisplay.from_estimator(final_model, X_test, y_test,
                                name="Random Forest Tuneado")
plt.title("Curva ROC — Test Set")

# ── PASO 7: INTERPRETABILIDAD ────────────────────────────────────────────────

# Feature Importance del Random Forest
rf_clf = final_model.named_steps["clf"]
importances = rf_clf.feature_importances_
feat_names  = num_cols  # ajustar si hay cat cols

feat_imp_df = pd.DataFrame({
    "feature": feat_names,
    "importance": importances
}).sort_values("importance", ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(data=feat_imp_df.head(15), y="feature", x="importance", ax=ax)
ax.set_title("Top 15 Features — Importancia del modelo")
plt.tight_layout()

# Permutation Importance (más confiable)
X_test_prep = final_model.named_steps["prep"].transform(X_test)
perm_res    = permutation_importance(
    rf_clf, X_test_prep, y_test,
    n_repeats=30, scoring="roc_auc", random_state=42, n_jobs=-1
)

perm_df = pd.DataFrame({
    "feature":    feat_names,
    "importance": perm_res.importances_mean,
    "std":        perm_res.importances_std
}).sort_values("importance", ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(perm_df.head(15)["feature"][::-1],
        perm_df.head(15)["importance"][::-1],
        xerr=perm_df.head(15)["std"][::-1])
ax.set_title("Permutation Importance (Test Set)")
plt.tight_layout()

# SHAP (si está instalado) — pip install shap
try:
    import shap

    explainer = shap.TreeExplainer(rf_clf)
    shap_values = explainer.shap_values(X_test_prep)

    # Summary plot
    shap.summary_plot(shap_values[1], X_test_prep,
                      feature_names=feat_names, show=True)

    # Dependence plot para la feature más importante
    shap.dependence_plot(feat_imp_df["feature"].iloc[0],
                         shap_values[1], X_test_prep,
                         feature_names=feat_names)
except ImportError:
    print("pip install shap para análisis SHAP")

# ── PASO 8: GUARDAR MODELO ────────────────────────────────────────────────────

import joblib

# Guardar
joblib.dump(final_model, "model.pkl")

# Cargar
model_loaded = joblib.load("model.pkl")
model_loaded.predict(X_test[:5])

# Con pickle (alternativa)
import pickle
with open("model.pkl", "wb") as f:
    pickle.dump(final_model, f)

with open("model.pkl", "rb") as f:
    model_pkl = pickle.load(f)

# ── CHECKLIST ML ─────────────────────────────────────────────────────────────
"""
CHECKLIST ANTES DE DEPLOYAR
============================
[ ] EDA completo (outliers, nulos, distribuciones, correlaciones)
[ ] Train/val/test split hecho antes de cualquier transformación
[ ] Leakage verificado: transformaciones fitted SOLO en train
[ ] Baseline establecido (DummyClassifier)
[ ] Múltiples modelos comparados con CV
[ ] Hiperparámetros tuneados con CV (no en test)
[ ] Evaluación final UNA SOLA VEZ en test set
[ ] Métricas apropiadas al problema (no solo accuracy)
[ ] Clases desbalanceadas manejadas (class_weight, oversampling)
[ ] Interpretabilidad analizada (feature importance, SHAP)
[ ] Modelo serializado correctamente
[ ] Documentado: qué datos, qué modelo, qué métricas

SEÑALES DE LEAKAGE
==================
- Accuracy demasiado alta (>99%) sin razón aparente
- Gran gap train/val en CV pero perfecto en test
- Features que "conocen el futuro" (precio futuro, diagnóstico final)
- Transformadores fitted en train+test juntos
"""

# ── MANEJO DE CLASES DESBALANCEADAS ──────────────────────────────────────────

# Opción 1: class_weight
clf_balanced = RandomForestClassifier(
    class_weight="balanced",   # o dict {0: 1, 1: 10}
    n_estimators=100, random_state=42
)

# Opción 2: imbalanced-learn (pip install imbalanced-learn)
try:
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline as ImbPipeline

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"\nAntes SMOTE: {y_train.value_counts().to_dict()}")
    print(f"Después SMOTE: {pd.Series(y_res).value_counts().to_dict()}")

    # Pipeline con SMOTE
    pipe_smote = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("clf",   RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
except ImportError:
    print("pip install imbalanced-learn")

# Opción 3: threshold tuning (ver 06-sklearn-evaluation.py)
