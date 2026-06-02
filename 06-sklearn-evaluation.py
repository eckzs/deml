"""
================================================================================
  SCIKIT-LEARN CHEATSHEET — Evaluación de Modelos
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler

# Datos de práctica
X_c, y_c = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
X_mc, y_mc = make_classification(n_samples=1000, n_features=20, n_classes=3,
                                   n_clusters_per_class=1, n_informative=10, random_state=42)
X_r, y_r = make_regression(n_samples=1000, n_features=20, noise=10, random_state=42)

X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X_c, y_c, test_size=0.2, random_state=42, stratify=y_c)
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X_r, y_r, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr_c, y_tr_c)
reg = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_tr_r, y_tr_r)

y_pred_c     = clf.predict(X_te_c)
y_prob_c     = clf.predict_proba(X_te_c)   # proba por clase
y_pred_r     = reg.predict(X_te_r)

# ── MÉTRICAS DE CLASIFICACIÓN BINARIA ─────────────────────────────────────────

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
    log_loss, brier_score_loss,
    matthews_corrcoef, cohen_kappa_score
)

# Accuracy — no usar con clases desbalanceadas
accuracy_score(y_te_c, y_pred_c)

# Balanced accuracy — media del recall por clase
balanced_accuracy_score(y_te_c, y_pred_c)

# Precision — de los que predije positivos, ¿cuántos lo eran?
precision_score(y_te_c, y_pred_c, zero_division=0)

# Recall (Sensitivity) — de los positivos reales, ¿cuántos detecté?
recall_score(y_te_c, y_pred_c)

# F1 — media armónica de precision y recall
f1_score(y_te_c, y_pred_c)

# F-beta — beta > 1 favorece recall, beta < 1 favorece precision
fbeta_score(y_te_c, y_pred_c, beta=2)   # beta=2: recall 2x más importante

# ROC AUC — área bajo curva ROC (discriminación)
roc_auc_score(y_te_c, y_prob_c[:, 1])

# PR AUC — mejor que ROC para clases desbalanceadas
average_precision_score(y_te_c, y_prob_c[:, 1])

# Log Loss — penaliza predicciones incorrectas con alta confianza
log_loss(y_te_c, y_prob_c)

# Brier Score — MSE de probabilidades
brier_score_loss(y_te_c, y_prob_c[:, 1])  # menor = mejor, [0, 1]

# MCC — buena métrica para clases desbalanceadas [-1, 1]
matthews_corrcoef(y_te_c, y_pred_c)

# Kappa de Cohen
cohen_kappa_score(y_te_c, y_pred_c)

# Reporte completo
print(classification_report(y_te_c, y_pred_c, target_names=["neg", "pos"]))

# ── MATRIZ DE CONFUSIÓN ───────────────────────────────────────────────────────

cm = confusion_matrix(y_te_c, y_pred_c)
#             Predicho
#           neg    pos
# Real neg  [TN    FP]
# Real pos  [FN    TP]

# TN, FP, FN, TP
tn, fp, fn, tp = cm.ravel()
print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

# Visualizar
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["neg", "pos"]).plot(ax=ax)

# Normalizada (proporción)
cm_norm = confusion_matrix(y_te_c, y_pred_c, normalize="true")
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=ax)

# ── CURVA ROC ────────────────────────────────────────────────────────────────

from sklearn.metrics import roc_curve, auc, precision_recall_curve

fpr, tpr, thresholds = roc_curve(y_te_c, y_prob_c[:, 1])
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax.plot([0, 1], [0, 1], "k--", label="Random")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("Curva ROC")
ax.legend()

# Con display helper
RocCurveDisplay.from_estimator(clf, X_te_c, y_te_c)

# Curva Precision-Recall
precision, recall, pr_thresholds = precision_recall_curve(y_te_c, y_prob_c[:, 1])
pr_auc = auc(recall, precision)

fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(recall, precision, label=f"PR AUC = {pr_auc:.3f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Curva PR")
ax.legend()

PrecisionRecallDisplay.from_estimator(clf, X_te_c, y_te_c)

# ── ELEGIR UMBRAL (THRESHOLD) ─────────────────────────────────────────────────

# Por defecto predict usa 0.5, pero podemos ajustarlo
thres = 0.3   # más recall, menos precision
y_pred_thres = (y_prob_c[:, 1] >= thres).astype(int)

# Encontrar umbral que maximiza F1
f1_scores = [f1_score(y_te_c, y_prob_c[:, 1] >= t) for t in pr_thresholds]
best_thres = pr_thresholds[np.argmax(f1_scores)]

# Encontrar umbral con recall >= 0.9
valid = pr_thresholds[recall[:-1] >= 0.9]
min_thres_for_recall = valid.min() if len(valid) > 0 else 0.5

# ── MÉTRICAS MULTICLASE ───────────────────────────────────────────────────────

X_tr_mc, X_te_mc, y_tr_mc, y_te_mc = train_test_split(X_mc, y_mc, test_size=0.2, stratify=y_mc)
clf_mc = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr_mc, y_tr_mc)
y_pred_mc = clf_mc.predict(X_te_mc)
y_prob_mc = clf_mc.predict_proba(X_te_mc)

print(classification_report(y_te_mc, y_pred_mc))

# averaging:
# "micro"   : suma TP/FP/FN de todas las clases (global)
# "macro"   : promedio sin ponderar por clase
# "weighted": promedio ponderado por soporte (n_samples de cada clase)
f1_score(y_te_mc, y_pred_mc, average="macro")
f1_score(y_te_mc, y_pred_mc, average="weighted")

# ROC AUC multiclase
roc_auc_score(y_te_mc, y_prob_mc, multi_class="ovr", average="macro")
roc_auc_score(y_te_mc, y_prob_mc, multi_class="ovo", average="macro")

# Matriz de confusión multiclase
cm_mc = confusion_matrix(y_te_mc, y_pred_mc)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm_mc, display_labels=["C0", "C1", "C2"]).plot(ax=ax)

# ── MÉTRICAS DE REGRESIÓN ─────────────────────────────────────────────────────

from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    mean_absolute_percentage_error, r2_score,
    median_absolute_error, explained_variance_score,
    max_error, mean_squared_log_error
)

mse   = mean_squared_error(y_te_r, y_pred_r)
rmse  = np.sqrt(mse)
mae   = mean_absolute_error(y_te_r, y_pred_r)
mape  = mean_absolute_percentage_error(y_te_r, y_pred_r)  # % error
r2    = r2_score(y_te_r, y_pred_r)     # coeficiente de determinación [−∞, 1]
medae = median_absolute_error(y_te_r, y_pred_r)
maxe  = max_error(y_te_r, y_pred_r)    # peor error
evs   = explained_variance_score(y_te_r, y_pred_r)

# R² ajustado (penaliza más features)
n, p = len(y_te_r), X_te_r.shape[1]
r2_adj = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print(f"RMSE: {rmse:.2f}  MAE: {mae:.2f}  R²: {r2:.3f}  R²adj: {r2_adj:.3f}")

# Residual plot
residuals = y_te_r - y_pred_r
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(y_pred_r, residuals, alpha=0.3)
axes[0].axhline(0, color="r", linewidth=1)
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Residual")
axes[0].set_title("Residuals vs Predicted")

axes[1].hist(residuals, bins=30)
axes[1].set_title("Distribución de Residuales")

axes[2].scatter(y_te_r, y_pred_r, alpha=0.3)
mn, mx = y_te_r.min(), y_te_r.max()
axes[2].plot([mn, mx], [mn, mx], "r--")
axes[2].set_xlabel("Real"); axes[2].set_ylabel("Predicho")
axes[2].set_title("Real vs Predicho")

plt.tight_layout()

# ── CURVAS DE APRENDIZAJE ─────────────────────────────────────────────────────

from sklearn.model_selection import learning_curve, validation_curve

# Learning curve — diagnóstica bias vs variance
train_sizes, train_scores, val_scores = learning_curve(
    clf, X_c, y_c,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train")
ax.fill_between(train_sizes,
                train_scores.mean(1) - train_scores.std(1),
                train_scores.mean(1) + train_scores.std(1), alpha=0.2)
ax.plot(train_sizes, val_scores.mean(axis=1), "s-", label="Validation")
ax.fill_between(train_sizes,
                val_scores.mean(1) - val_scores.std(1),
                val_scores.mean(1) + val_scores.std(1), alpha=0.2)
ax.set_xlabel("Training Size"); ax.set_ylabel("Score"); ax.legend()
ax.set_title("Learning Curve")

# Validation curve — evalúa un hiperparámetro
param_range = [1, 5, 10, 20, 50, 100]
train_sc, val_sc = validation_curve(
    RandomForestClassifier(random_state=42), X_c, y_c,
    param_name="n_estimators",
    param_range=param_range,
    cv=5, scoring="roc_auc", n_jobs=-1
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(param_range, train_sc.mean(1), "o-", label="Train")
ax.plot(param_range, val_sc.mean(1), "s-", label="Validation")
ax.set_xlabel("n_estimators"); ax.set_ylabel("ROC AUC"); ax.legend()
ax.set_title("Validation Curve")

# ── DIAGNÓSTICO: BIAS vs VARIANCE ────────────────────────────────────────────
"""
SÍNTOMA              | CAUSA           | SOLUCIÓN
---------------------|-----------------|----------------------------------------
Train ↑  Val ↓ (gap) | Alta varianza   | + datos, regularización, modelo más simple
Train ↓  Val ↓       | Alto bias       | modelo más complejo, más features, -reg
Train ≈  Val (bajo)  | Ambos altos     | revisar features, datos, arquitectura
Train ≈  Val (alto)  | Buen ajuste     | ✓
"""

# ── PERMUTATION IMPORTANCE ────────────────────────────────────────────────────

from sklearn.inspection import permutation_importance

result = permutation_importance(clf, X_te_c, y_te_c,
                                n_repeats=30, random_state=42, n_jobs=-1)

perm_imp = pd.Series(result.importances_mean, name="importance")
perm_std = pd.Series(result.importances_std, name="std")
perm_df  = pd.concat([perm_imp, perm_std], axis=1).sort_values("importance", ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
perm_df.head(15)["importance"].plot.barh(ax=ax, xerr=perm_df.head(15)["std"])
ax.set_title("Permutation Importance (Top 15)")

# ── PARTIAL DEPENDENCE PLOTS ─────────────────────────────────────────────────

from sklearn.inspection import PartialDependenceDisplay

fig, ax = plt.subplots(figsize=(10, 4))
PartialDependenceDisplay.from_estimator(
    clf, X_te_c, features=[0, 1, (0, 1)],
    ax=ax, grid_resolution=20
)
plt.tight_layout()

# ── CALIBRACIÓN DE PROBABILIDADES ─────────────────────────────────────────────

from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.naive_bayes import GaussianNB

# Un modelo mal calibrado puede tener buena accuracy pero malas probabilidades
nb = GaussianNB().fit(X_tr_c, y_tr_c)

# Calibrar con sigmoid (Platt scaling) o isotonic
cal_nb = CalibratedClassifierCV(nb, method="isotonic", cv=5)
cal_nb.fit(X_tr_c, y_tr_c)

fig, ax = plt.subplots(figsize=(6, 6))
CalibrationDisplay.from_estimator(nb, X_te_c, y_te_c, ax=ax, label="GNB")
CalibrationDisplay.from_estimator(cal_nb, X_te_c, y_te_c, ax=ax, label="GNB calibrado")
ax.set_title("Calibración de Probabilidades")
plt.legend()

# ── TABLA DE MÉTRICAS RECOMENDADAS ────────────────────────────────────────────
"""
PROBLEMA                    | MÉTRICA PRINCIPAL         | SECUNDARIA
----------------------------|---------------------------|--------------------
Binaria balanceada          | ROC AUC                  | Accuracy, F1
Binaria desbalanceada       | PR AUC, F1               | ROC AUC, MCC
Multiclase balanceada       | Accuracy, F1 macro        | Classification report
Multiclase desbalanceada    | F1 weighted / macro       | Balanced accuracy
Regresión (interpretable)   | MAE (en unidades reales) | RMSE, R²
Regresión (outliers)        | MAE, Median AE            | R²
Regresión (% error)         | MAPE                      | RMSE
Probabilidades calibradas   | Log Loss, Brier Score     | ROC AUC
"""
