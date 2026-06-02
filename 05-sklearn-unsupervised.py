"""
================================================================================
  SCIKIT-LEARN CHEATSHEET — Modelos No Supervisados
================================================================================
  Sin etiquetas (y). El modelo descubre estructura en los datos.
  Casos de uso: clustering, reducción de dimensionalidad, detección de anomalías
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs, make_moons, load_digits, load_iris
from sklearn.preprocessing import StandardScaler

X, y_true = make_blobs(n_samples=500, centers=4, cluster_std=0.8, random_state=42)
scaler = StandardScaler()
X_s = scaler.fit_transform(X)

# ── CLUSTERING ────────────────────────────────────────────────────────────────

# K-Means
from sklearn.cluster import (
    KMeans, MiniBatchKMeans, DBSCAN, AgglomerativeClustering,
    MeanShift, SpectralClustering, OPTICS, Birch
)

km = KMeans(
    n_clusters=4,
    init="k-means++",    # "random" o "k-means++" (mejor inicialización)
    n_init=10,           # inicializaciones distintas
    max_iter=300,
    random_state=42
)
km.fit(X_s)
labels    = km.labels_            # etiqueta de cada muestra
centers   = km.cluster_centers_  # centroides
inertia   = km.inertia_           # suma de distancias intra-cluster (WCSS)
score     = km.score(X_s)         # -inertia

# Predecir cluster para nuevos puntos
km.predict(X_s[:5])
km.transform(X_s[:5])   # distancia a cada centroide

# Elegir K — Elbow method + Silhouette
from sklearn.metrics import silhouette_score, davies_bouldin_score

inertias, silhouettes = [], []
for k in range(2, 10):
    km_k = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_s)
    inertias.append(km_k.inertia_)
    silhouettes.append(silhouette_score(X_s, km_k.labels_))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(range(2, 10), inertias, "bo-")
axes[0].set_title("Elbow Method"); axes[0].set_xlabel("K")
axes[1].plot(range(2, 10), silhouettes, "rs-")
axes[1].set_title("Silhouette Score"); axes[1].set_xlabel("K")
plt.tight_layout()

# MiniBatch KMeans — más rápido en datasets grandes
mb_km = MiniBatchKMeans(n_clusters=4, batch_size=100, n_init=3, random_state=42)
mb_km.fit(X_s)

# DBSCAN — no requiere K, detecta outliers
X_moon, _ = make_moons(n_samples=300, noise=0.05, random_state=42)
db = DBSCAN(
    eps=0.2,            # radio del vecindario
    min_samples=5,      # mínimo de puntos para ser core point
    metric="euclidean"
)
db.fit(X_moon)
db.labels_                        # -1 = outlier
np.unique(db.labels_)
np.sum(db.labels_ == -1)          # número de outliers
db.core_sample_indices_           # índices de core points

# OPTICS — como DBSCAN pero elige epsilon automáticamente
op = OPTICS(min_samples=5, xi=0.05)
op.fit(X_moon)

# Agglomerative (Hierarchical) Clustering
agg = AgglomerativeClustering(
    n_clusters=4,
    linkage="ward",     # "ward", "complete", "average", "single"
    metric="euclidean"  # ignorado con "ward"
)
agg.fit(X_s)
agg.labels_

# Dendrograma
from scipy.cluster.hierarchy import dendrogram, linkage as sp_linkage
Z = sp_linkage(X_s[:50], method="ward")
dendrogram(Z)
plt.title("Dendrograma")

# Mean Shift — estima bandwidth automáticamente
from sklearn.cluster import estimate_bandwidth
bw = estimate_bandwidth(X_s, quantile=0.2)
ms = MeanShift(bandwidth=bw, bin_seeding=True)
ms.fit(X_s)
ms.cluster_centers_

# Spectral Clustering — útil para clusters no convexos
sc = SpectralClustering(n_clusters=4, affinity="rbf", random_state=42)
sc.fit(X_s)

# Gaussian Mixture Models (GMM)
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture

gmm = GaussianMixture(
    n_components=4,
    covariance_type="full",  # "full", "tied", "diag", "spherical"
    n_init=5,
    random_state=42
)
gmm.fit(X_s)
gmm.predict(X_s)              # asignación de cluster (hard)
gmm.predict_proba(X_s)        # probabilidad por componente (soft)
gmm.means_                    # medias de los componentes
gmm.covariances_              # matrices de covarianza
gmm.weights_                  # pesos de los componentes
gmm.bic(X_s)                  # BIC (menor = mejor)
gmm.aic(X_s)                  # AIC
gmm.sample(100)               # generar nuevas muestras

# Elegir N componentes con BIC
bics = [GaussianMixture(n, random_state=42).fit(X_s).bic(X_s) for n in range(1, 8)]
best_n = np.argmin(bics) + 1

# ── REDUCCIÓN DE DIMENSIONALIDAD ─────────────────────────────────────────────

from sklearn.decomposition import PCA, NMF, FastICA, LatentDirichletAllocation
from sklearn.manifold import TSNE, MDS, Isomap, LocallyLinearEmbedding

# PCA (visto en preprocessing, aquí el enfoque es visualización)
X_dig, y_dig = load_digits(return_X_y=True)  # 8x8 imágenes de dígitos
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_dig)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_dig, cmap="tab10", alpha=0.5, s=10)
plt.colorbar(scatter); plt.title("PCA — Dígitos")

# t-SNE — excelente visualización, no usar para features nuevas
tsne = TSNE(
    n_components=2,
    perplexity=30,       # ~ número de vecinos (5–50)
    learning_rate="auto",
    n_iter=1000,
    random_state=42
)
X_tsne = tsne.fit_transform(X_dig)  # solo fit_transform, no transform

plt.figure(figsize=(8, 6))
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_dig, cmap="tab10", alpha=0.5, s=10)
plt.title("t-SNE — Dígitos")

# UMAP — más rápido que t-SNE, preserva estructura global
# pip install umap-learn
try:
    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
    X_umap = reducer.fit_transform(X_dig)
    # UMAP SÍ tiene .transform() para nuevos datos
except ImportError:
    print("pip install umap-learn")

# MDS — preserva distancias entre puntos
mds = MDS(n_components=2, random_state=42, n_jobs=-1)
X_mds = mds.fit_transform(X_dig[:500])

# Isomap — MDS con distancias geodésicas (bueno para manifolds)
iso = Isomap(n_neighbors=5, n_components=2)
X_iso = iso.fit_transform(X_dig[:500])

# LLE — Local Linear Embedding
lle = LocallyLinearEmbedding(n_neighbors=5, n_components=2, method="standard")
X_lle = lle.fit_transform(X_dig[:500])

# NMF — Non-negative Matrix Factorization (solo datos >= 0, e.g. textos, imágenes)
nmf = NMF(n_components=20, max_iter=200, random_state=42)
W = nmf.fit_transform(X_dig)   # matriz de coeficientes (n_samples, n_components)
H = nmf.components_             # matriz de features (n_components, n_features)
X_reconstructed = W @ H         # reconstrucción

# ICA — Independent Component Analysis (separación de señales)
ica = FastICA(n_components=10, random_state=42)
X_ica = ica.fit_transform(X_dig)

# LDA (topic modeling, no clasificación) — para documentos
# requires non-negative integer data
lda = LatentDirichletAllocation(n_components=10, random_state=42)
# lda.fit_transform(doc_term_matrix)

# ── DETECCIÓN DE ANOMALÍAS ────────────────────────────────────────────────────

from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.neighbors import LocalOutlierFactor

X_normal = np.random.randn(300, 2)
X_outliers = np.random.uniform(-4, 4, (20, 2))
X_all = np.vstack([X_normal, X_outliers])

# Isolation Forest
iso_f = IsolationForest(
    n_estimators=100,
    contamination=0.05,  # proporción esperada de outliers
    random_state=42
)
pred = iso_f.fit_predict(X_all)   # 1 = normal, -1 = anomalía
scores = iso_f.score_samples(X_all)  # más negativo = más anómalo

# LOF — Local Outlier Factor
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.05,
    novelty=False   # True: fit + predict por separado, False: solo fit_predict
)
pred_lof = lof.fit_predict(X_all)
lof.negative_outlier_factor_   # puntuación

# Novelty detection con LOF
lof_nov = LocalOutlierFactor(n_neighbors=20, novelty=True)
lof_nov.fit(X_normal)
lof_nov.predict(X_outliers)  # ahora sí puede predecir nuevos puntos

# One-Class SVM
oc_svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)  # nu ≈ fracción de outliers
oc_svm.fit(X_normal)
oc_svm.predict(X_all)  # 1 = normal, -1 = anómalo

# Elliptic Envelope — asume distribución gaussiana
ee = EllipticEnvelope(contamination=0.05, support_fraction=None)
ee.fit(X_normal)
ee.predict(X_all)
ee.mahalanobis(X_all)  # distancia de Mahalanobis

# ── MÉTRICAS DE CLUSTERING ────────────────────────────────────────────────────

from sklearn.metrics import (
    silhouette_score, silhouette_samples,
    davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, adjusted_mutual_info_score,
    normalized_mutual_info_score, fowlkes_mallows_score
)

labels_pred = km.labels_

# Sin etiquetas verdaderas (intrínsecos)
silhouette_score(X_s, labels_pred)     # [-1, 1], mayor es mejor
davies_bouldin_score(X_s, labels_pred) # >= 0, menor es mejor
calinski_harabasz_score(X_s, labels_pred)  # mayor es mejor

# Con etiquetas verdaderas (extrínsecos)
adjusted_rand_score(y_true, labels_pred)         # [-1, 1], 1 = perfecto
adjusted_mutual_info_score(y_true, labels_pred)  # [0, 1]
normalized_mutual_info_score(y_true, labels_pred)# [0, 1]
fowlkes_mallows_score(y_true, labels_pred)       # [0, 1]

# Silhouette por muestra
s_samples = silhouette_samples(X_s, labels_pred)

# ── PIPELINE COMPLETO EDA + CLUSTERING ───────────────────────────────────────

def cluster_pipeline(X, n_clusters_range=range(2, 8)):
    X_scaled = StandardScaler().fit_transform(X)

    # Comparar métodos
    results = {}
    for k in n_clusters_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
        results[k] = {
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X_scaled, km.labels_),
            "davies_bouldin": davies_bouldin_score(X_scaled, km.labels_),
        }

    return pd.DataFrame(results).T

# Visualización clusters 2D
def plot_clusters(X, labels, centers=None, title="Clusters"):
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", alpha=0.6, s=20)
    if centers is not None:
        plt.scatter(centers[:, 0], centers[:, 1], c="red",
                    marker="x", s=200, linewidths=3, label="Centroides")
    plt.colorbar(scatter); plt.title(title); plt.legend()
    plt.show()

# Tabla resumen de métodos de clustering
"""
MÉTODO              | PARÁMETROS         | FORMA       | OUTLIERS | CUÁNDO USARLO
--------------------|--------------------|-----------  |----------|------------------
KMeans              | k                 | esférica    | sensible | Inicio, clusters esféricos
DBSCAN              | eps, min_samples  | arbitraria  | detecta  | Formas irregulares
Agglomerative       | k, linkage        | arbitraria  | sensible | Jerarquía, dendrograma
GMM                 | n_components      | elíptica    | suave    | Soft assignments
MeanShift           | bandwidth         | arbitraria  | suave    | No necesita K
OPTICS              | min_samples       | arbitraria  | detecta  | Variable eps
Spectral            | k, affinity       | arbitraria  | no       | Grafos, manifolds
"""
