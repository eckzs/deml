# Python Data & ML — Cheatsheets

Colección de cheatsheets con sintaxis lista para usar en proyectos de Data Science y Machine Learning.

## Archivos

| Archivo | Tema |
|---------|------|
| `00-numpy.py` | Arrays, operaciones matemáticas, álgebra lineal, indexing |
| `01-pandas.py` | DataFrames, I/O, filtrado, groupby, merge, fechas, encoding |
| `02-matplotlib-seaborn.py` | Visualización: líneas, scatter, histogramas, heatmaps, pairplot |
| `03-sklearn-preprocessing.py` | Escalado, imputación, encoding, PCA, pipelines, CV, GridSearch |
| `04-sklearn-supervised.py` | Regresión lineal, logística, SVM, KNN, árboles, Random Forest, XGBoost |
| `05-sklearn-unsupervised.py` | KMeans, DBSCAN, GMM, PCA/t-SNE/UMAP, detección de anomalías |
| `06-sklearn-evaluation.py` | Métricas clasificación/regresión, ROC, PR, curvas de aprendizaje |
| `07-scipy-stats.py` | Distribuciones, pruebas de hipótesis, optimización, interpolación |
| `08-eda-workflow.py` | Plantilla EDA completa: calidad, distribuciones, correlaciones |
| `09-ml-workflow.py` | Pipeline ML completo: preprocesamiento → CV → tuning → evaluación |
| `10-feature-engineering.py` | Creación de features numéricas, categóricas, temporales, texto |
| `11-time-series.py` | Pandas TS, ARIMA, Prophet, forecasting con ML, detección anomalías |
| `12-python-data-essentials.py` | Comprensiones, generators, decorators, pathlib, itertools, parallelismo |

## Stack principal

```
numpy          → cálculo numérico, arrays
pandas         → manipulación de datos
matplotlib     → visualización base
seaborn        → visualización estadística
scikit-learn   → ML: preprocesamiento, modelos, evaluación
scipy          → estadística, optimización
statsmodels    → modelos estadísticos, ARIMA
xgboost        → gradient boosting eficiente
lightgbm       → gradient boosting muy rápido
prophet        → forecasting temporal
joblib         → serialización y paralelismo
```

## Instalación

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy statsmodels
pip install xgboost lightgbm prophet pmdarima imbalanced-learn shap joblib
```
