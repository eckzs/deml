"""
================================================================================
  NUMPY CHEATSHEET — Arrays, Math & Linear Algebra
================================================================================
"""
import numpy as np

# ── CREACIÓN DE ARRAYS ────────────────────────────────────────────────────────

a = np.array([1, 2, 3])                  # 1D array
b = np.array([[1, 2], [3, 4]])           # 2D array (matriz)
c = np.array([1.0, 2, 3], dtype=float)  # dtype explícito

np.zeros((3, 4))          # matriz de ceros 3x4
np.ones((2, 3))           # matriz de unos
np.eye(4)                 # identidad 4x4
np.full((2, 2), 7)        # llena con el valor 7
np.empty((3, 3))          # sin inicializar (basura de memoria)

np.arange(0, 10, 2)       # [0 2 4 6 8]  — como range()
np.linspace(0, 1, 5)      # [0. 0.25 0.5 0.75 1.]  — N puntos equidistantes
np.logspace(1, 3, 3)      # [10. 100. 1000.]  — escala logarítmica

np.random.seed(42)
np.random.rand(3, 3)      # uniforme [0, 1)
np.random.randn(3, 3)     # distribución normal estándar
np.random.randint(0, 10, (3, 3))   # enteros aleatorios
np.random.choice([1, 2, 3], size=5, replace=True)  # muestreo

# ── ATRIBUTOS DEL ARRAY ───────────────────────────────────────────────────────

a = np.array([[1, 2, 3], [4, 5, 6]])
a.shape       # (2, 3)
a.ndim        # 2  — número de dimensiones
a.size        # 6  — total de elementos
a.dtype       # dtype('int64')
a.itemsize    # bytes por elemento
a.nbytes      # bytes totales

# ── INDEXING & SLICING ────────────────────────────────────────────────────────

a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

a[0]           # primera fila → [1 2 3]
a[1, 2]        # fila 1, col 2 → 6
a[:, 1]        # toda la columna 1 → [2 5 8]
a[0:2, 1:3]    # submatriz filas 0-1, cols 1-2
a[-1]          # última fila
a[::2]         # filas con paso 2

# Boolean indexing
a[a > 5]              # elementos > 5
a[(a > 2) & (a < 7)]  # combinando condiciones
np.where(a > 5, a, 0) # reemplaza con 0 donde no cumple

# Fancy indexing
idx = [0, 2]
a[idx]         # filas 0 y 2
a[[0, 1], [1, 2]]  # elementos (0,1) y (1,2)

# ── RESHAPE & MANIPULACIÓN ────────────────────────────────────────────────────

a = np.arange(12)
a.reshape(3, 4)      # sin modificar el original
a.reshape(3, -1)     # -1 calcula automáticamente
a.reshape(2, 2, 3)   # 3D

a.flatten()          # copia 1D
a.ravel()            # vista 1D (sin copia si es posible)

a = np.array([[1, 2], [3, 4]])
a.T                  # transpuesta
np.transpose(a)      # igual
a.T.copy()           # transpuesta como copia

np.expand_dims(a, axis=0)   # agrega dimensión en eje 0
np.squeeze(a)               # elimina dimensiones de tamaño 1

# Concatenar / apilar
x = np.array([1, 2, 3])
y = np.array([4, 5, 6])
np.concatenate([x, y])           # [1 2 3 4 5 6]
np.vstack([x, y])                # apila verticalmente (eje 0)
np.hstack([x, y])                # apila horizontalmente (eje 1)
np.stack([x, y], axis=0)         # nueva dimensión

# Dividir
np.split(x, 3)         # divide en 3 partes iguales
np.array_split(x, 2)   # divide en 2 (permite tamaños desiguales)
np.vsplit(a, 2)
np.hsplit(a, 2)

# ── OPERACIONES MATEMÁTICAS ───────────────────────────────────────────────────

a = np.array([1.0, 4.0, 9.0])
b = np.array([2.0, 2.0, 3.0])

# Elemento a elemento (broadcasting implícito)
a + b; a - b; a * b; a / b; a ** 2; a % 3
np.add(a, b); np.subtract(a, b); np.multiply(a, b); np.divide(a, b)

# Funciones universales (ufuncs)
np.sqrt(a)
np.exp(a)
np.log(a)        # natural
np.log2(a)
np.log10(a)
np.abs(a)
np.ceil(a)
np.floor(a)
np.round(a, 2)
np.clip(a, 2, 8)  # recorta entre 2 y 8

# Trigonometría
np.sin(a); np.cos(a); np.tan(a)
np.arcsin(a); np.degrees(a); np.radians(a)

# ── ESTADÍSTICAS ──────────────────────────────────────────────────────────────

a = np.array([[1, 2, 3], [4, 5, 6]])

np.sum(a)             # suma total
np.sum(a, axis=0)     # suma por columna
np.sum(a, axis=1)     # suma por fila
np.cumsum(a)          # suma acumulada

np.mean(a)            # media
np.median(a)
np.std(a)             # desviación estándar
np.var(a)             # varianza

np.min(a); np.max(a)
np.argmin(a); np.argmax(a)          # índice del min/max
np.argmin(a, axis=0)                # índice por eje

np.percentile(a, 75)                # percentil 75
np.quantile(a, 0.25)                # cuartil 1
np.unique(a)                        # valores únicos
np.unique(a, return_counts=True)    # valores únicos + frecuencia

np.histogram(a.flatten(), bins=5)   # histograma

# ── ÁLGEBRA LINEAL ────────────────────────────────────────────────────────────

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

A @ B                     # multiplicación matricial
np.dot(A, B)              # igual
np.matmul(A, B)           # igual

np.linalg.det(A)          # determinante
np.linalg.inv(A)          # inversa
np.linalg.norm(A)         # norma Frobenius
np.linalg.norm(A, axis=1) # norma por fila
np.trace(A)               # traza (diagonal)

eigenvalues, eigenvectors = np.linalg.eig(A)   # eigendescomposición
U, S, Vt = np.linalg.svd(A)                    # SVD

np.linalg.solve(A, np.array([1, 2]))            # resuelve Ax = b
np.linalg.matrix_rank(A)                        # rango

# ── BROADCASTING ─────────────────────────────────────────────────────────────
# Permite operar arrays de distintas formas alineando dimensiones desde la derecha

a = np.array([[1], [2], [3]])   # shape (3, 1)
b = np.array([10, 20, 30])      # shape (3,)  → (1, 3)
a + b                           # resultado (3, 3)

# Normalización de filas (patrón muy común en ML)
X = np.random.randn(100, 5)
X_norm = (X - X.mean(axis=0)) / X.std(axis=0)  # z-score por columna

# ── SORTING & BÚSQUEDA ────────────────────────────────────────────────────────

a = np.array([3, 1, 4, 1, 5, 9])
np.sort(a)              # copia ordenada
a.sort()                # in-place
np.argsort(a)           # índices que ordenarían
np.argsort(a)[-3:]      # índices de los 3 mayores

np.searchsorted(np.sort(a), 4)  # dónde insertar el valor 4
np.where(a > 3)                 # índices que cumplen condición
np.nonzero(a)                   # índices de elementos != 0

# ── CONJUNTOS ─────────────────────────────────────────────────────────────────

a = np.array([1, 2, 3, 4])
b = np.array([3, 4, 5, 6])
np.intersect1d(a, b)    # [3 4]
np.union1d(a, b)        # [1 2 3 4 5 6]
np.setdiff1d(a, b)      # [1 2]  — en a pero no en b
np.isin(a, b)           # [F F T T]

# ── I/O ───────────────────────────────────────────────────────────────────────

np.save("array.npy", a)            # guarda un array
arr = np.load("array.npy")         # carga

np.savez("arrays.npz", x=a, y=b)  # guarda múltiples
data = np.load("arrays.npz")
data["x"]

np.savetxt("data.csv", a, delimiter=",", fmt="%.4f")
arr = np.loadtxt("data.csv", delimiter=",")

# ── PATRONES COMUNES EN DATA/ML ───────────────────────────────────────────────

# One-hot encoding manual
labels = np.array([0, 1, 2, 1, 0])
n_classes = labels.max() + 1
one_hot = np.eye(n_classes)[labels]

# Normalización min-max
X = np.random.randn(100, 4)
X_minmax = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

# Distancia euclidiana entre vectores
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
np.linalg.norm(v1 - v2)

# Producto punto (similitud coseno)
cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# Crear train/test split manual
np.random.seed(42)
n = 1000
idx = np.random.permutation(n)
train_idx, test_idx = idx[:800], idx[800:]

# ── TIPOS DE DATOS ────────────────────────────────────────────────────────────
# int8, int16, int32, int64
# uint8, uint16, uint32, uint64
# float16, float32, float64
# complex64, complex128
# bool, object, str_

a = np.array([1, 2, 3], dtype=np.float32)   # importante en deep learning (memoria)
a.astype(np.int64)                            # conversión de tipo
