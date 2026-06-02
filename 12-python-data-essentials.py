"""
================================================================================
  PYTHON PARA DATA — Fundamentos que se usan todos los días en DS/ML
================================================================================
"""
import os
import sys
import time
import itertools
import functools
import collections
from pathlib import Path

# ── COMPRENSIONES ────────────────────────────────────────────────────────────

# List comprehension
cuadrados    = [x**2 for x in range(10)]
pares        = [x for x in range(20) if x % 2 == 0]
flat         = [y for fila in [[1,2],[3,4]] for y in fila]

# Dict comprehension
cuadros_dict = {x: x**2 for x in range(5)}
invertir     = {v: k for k, v in {"a": 1, "b": 2}.items()}

# Set comprehension
unicos       = {x % 5 for x in range(20)}

# Generator expression — lazy (no ocupa memoria hasta que se itera)
gen          = (x**2 for x in range(1_000_000))  # no crea la lista
next(gen)
sum(x**2 for x in range(100))   # más eficiente en memoria

# ── FUNCIONES ────────────────────────────────────────────────────────────────

# Lambda
f = lambda x, y=1: x * y

# *args y **kwargs
def func(*args, **kwargs):
    for a in args:        print(a)
    for k, v in kwargs.items(): print(k, "=", v)

# Unpacking
a, *resto, ultimo = [1, 2, 3, 4, 5]   # a=1, resto=[2,3,4], ultimo=5
x, y = (3, 4)
datos = {"nombre": "Ana", "edad": 25}
print(**datos)  # equivale a print(nombre="Ana", edad=25)

# Decorators
def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} tomó {time.time() - t0:.4f}s")
        return result
    return wrapper

@timer
def lento(n):
    return sum(range(n))

# Decorador con parámetros
def repeat(n):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for _ in range(n):
                result = func(*args, **kwargs)
            return result
        return wrapper
    return decorator

@repeat(3)
def hola():
    print("hola")

# ── GENERATORS ────────────────────────────────────────────────────────────────

def fibonacci():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b

gen_fib = fibonacci()
[next(gen_fib) for _ in range(10)]

# yield from
def cadena(*iterables):
    for it in iterables:
        yield from it

list(cadena([1,2], [3,4], [5]))   # [1, 2, 3, 4, 5]

# Generators para procesar grandes archivos (línea por línea)
def read_chunks(filepath, chunk_size=1000):
    with open(filepath) as f:
        chunk = []
        for line in f:
            chunk.append(line)
            if len(chunk) == chunk_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

# ── CLASES ────────────────────────────────────────────────────────────────────

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple, Any

# Dataclass — alternativa moderna a __init__ manual
@dataclass
class ModelMetrics:
    model_name: str
    accuracy:   float
    roc_auc:    float
    f1:         float = 0.0
    notes:      List[str] = field(default_factory=list)

    def is_good(self, threshold: float = 0.9) -> bool:
        return self.roc_auc >= threshold

    def __repr__(self):
        return f"ModelMetrics({self.model_name}: AUC={self.roc_auc:.3f})"

m = ModelMetrics("RF", accuracy=0.95, roc_auc=0.97)
m.notes.append("con tuning")

# Protocol (duck typing moderno)
from typing import Protocol, runtime_checkable

@runtime_checkable
class Predictor(Protocol):
    def fit(self, X, y): ...
    def predict(self, X): ...

# ── CONTEXTO & RECURSOS ───────────────────────────────────────────────────────

# Context manager custom
class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start
        print(f"Tiempo: {self.elapsed:.3f}s")

with Timer() as t:
    result = sum(range(1_000_000))

# @contextmanager (más simple)
from contextlib import contextmanager, suppress

@contextmanager
def cambiar_dir(nuevo_dir):
    original = os.getcwd()
    os.chdir(nuevo_dir)
    try:
        yield
    finally:
        os.chdir(original)

with suppress(FileNotFoundError):
    os.remove("archivo_que_no_existe.txt")

# ── PATHLIB ───────────────────────────────────────────────────────────────────

p = Path("data") / "raw" / "archivo.csv"
p.parent          # directorio padre
p.name            # "archivo.csv"
p.stem            # "archivo"
p.suffix          # ".csv"
p.exists()
p.is_file()
p.is_dir()

p.mkdir(parents=True, exist_ok=True)  # crear directorio
p.touch()                              # crear archivo vacío
p.unlink()                             # eliminar archivo

# Listar archivos
list(Path("data").glob("*.csv"))
list(Path("data").rglob("**/*.py"))   # recursivo

# Leer / escribir
texto = p.read_text(encoding="utf-8")
p.write_text("contenido", encoding="utf-8")
bytes_data = p.read_bytes()

# ── COLLECTIONS ──────────────────────────────────────────────────────────────

# Counter
from collections import Counter, defaultdict, OrderedDict, namedtuple, deque

words = ["hola", "mundo", "hola", "python", "hola"]
c = Counter(words)
c.most_common(2)   # [("hola", 3), ("mundo", 1)]
c["hola"]          # 3
c["no_existe"]     # 0 (no KeyError)
c.update(["hola"])
c.subtract(["python"])

# defaultdict
dd = defaultdict(list)
for k, v in [("a", 1), ("b", 2), ("a", 3)]:
    dd[k].append(v)   # no necesita verificar si la clave existe

dd2 = defaultdict(int)
for w in words:
    dd2[w] += 1

# namedtuple
Point = namedtuple("Point", ["x", "y"])
p = Point(3, 4)
p.x; p.y; p._asdict()

# Moderno: dataclass (ver arriba) o typing.NamedTuple
from typing import NamedTuple
class Vector(NamedTuple):
    x: float
    y: float
    def mag(self): return (self.x**2 + self.y**2)**0.5

# deque — lista con O(1) al principio y al final
dq = deque([1, 2, 3], maxlen=5)
dq.appendleft(0)
dq.popleft()
dq.rotate(1)

# ── ITERTOOLS ────────────────────────────────────────────────────────────────

import itertools as it

list(it.chain([1,2], [3,4], [5]))     # flatten
list(it.chain.from_iterable([[1,2],[3,4]]))

list(it.combinations([1,2,3], 2))    # C(n,k) sin repetición
list(it.permutations([1,2,3], 2))    # permutaciones
list(it.product([0,1], repeat=3))    # producto cartesiano
list(it.combinations_with_replacement([1,2,3], 2))

list(it.islice(range(1000), 5, 15))  # slice lazy
list(it.compress([1,2,3,4], [1,0,1,0]))  # filtrar por máscara

it.groupby(sorted([1,1,2,2,3]), key=lambda x: x)  # agrupar (requiere ordenado)

it.accumulate([1,2,3,4], lambda a,b: a+b)   # cumulative sum

it.starmap(pow, [(2,3), (3,2), (4,1)])  # map con args unpacked

# ── FUNCTOOLS ────────────────────────────────────────────────────────────────

import functools as ft

# partial — fijar argumentos
from functools import partial
log10 = partial(ft.reduce, lambda a, b: a * b)   # ejemplo conceptual
double = partial(pow, exponent=2)  # pow(base, exponent=2)

# lru_cache — memoización
@ft.lru_cache(maxsize=None)
def fib(n):
    if n < 2: return n
    return fib(n-1) + fib(n-2)

fib.cache_info()   # hits, misses, maxsize, currsize

# reduce
ft.reduce(lambda a, b: a + b, [1, 2, 3, 4])  # 10

# ── TYPING ────────────────────────────────────────────────────────────────────

from typing import (
    List, Dict, Tuple, Set, Optional, Union,
    Callable, Iterator, Generator, Any, TypeVar,
    Literal, TypedDict
)
import numpy as np
import numpy.typing as npt

# Anotaciones modernas (Python 3.10+)
# list[int], dict[str, float], tuple[int, str], etc.

def procesar(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.int64],
    n_features: int = 10,
    method: Literal["mean", "median"] = "mean"
) -> tuple[npt.NDArray, list[str]]:
    ...

# TypedDict — dict con tipos conocidos
class ModelConfig(TypedDict):
    name: str
    n_estimators: int
    learning_rate: float
    random_state: Optional[int]

config: ModelConfig = {"name": "RF", "n_estimators": 100,
                       "learning_rate": 0.1, "random_state": 42}

# ── PARALELISMO ───────────────────────────────────────────────────────────────

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing

# Threads (I/O bound: lectura archivos, requests HTTP)
def descargar(url):
    import time; time.sleep(0.1)
    return f"data from {url}"

urls = [f"url_{i}" for i in range(10)]
with ThreadPoolExecutor(max_workers=4) as executor:
    resultados = list(executor.map(descargar, urls))
    # o futuros:
    futures = [executor.submit(descargar, url) for url in urls]
    resultados = [f.result() for f in futures]

# Processes (CPU bound: cálculos pesados)
def calcular(n):
    return sum(range(n))

with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
    resultados = list(executor.map(calcular, [10**6] * 8))

# joblib (usado en sklearn, muy simple)
from joblib import Parallel, delayed

def f_pesada(x):
    return x ** 2

resultados = Parallel(n_jobs=-1)(delayed(f_pesada)(i) for i in range(100))
# n_jobs=-1 usa todos los cores disponibles

# ── LOGGING ───────────────────────────────────────────────────────────────────

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("ml.log"),
    ]
)

logger = logging.getLogger(__name__)
logger.info("Iniciando entrenamiento")
logger.warning("Dataset desbalanceado: ratio=%.1f", 5.3)
logger.error("Error al cargar datos")
logger.debug("X_train shape: %s", (800, 20))

# ── PROFILING ────────────────────────────────────────────────────────────────

# %timeit en Jupyter: %timeit sum(range(10000))
# cProfile desde terminal: python -m cProfile -s cumtime script.py

import cProfile
import pstats

with cProfile.Profile() as prof:
    sum(range(1_000_000))
stats = pstats.Stats(prof).sort_stats("cumulative")
stats.print_stats(10)

# memory_profiler: pip install memory_profiler
# @profile  → decorar función, luego: python -m memory_profiler script.py

# line_profiler: pip install line_profiler
# @profile  → decorar función, luego: kernprof -l -v script.py

# ── ENTORNO Y CONFIGURACIÓN ───────────────────────────────────────────────────

# .env files con python-dotenv: pip install python-dotenv
# from dotenv import load_dotenv
# load_dotenv()
# API_KEY = os.getenv("API_KEY", default="fallback")

# Verificar versiones
import sys
import importlib
def check_env():
    pkgs = ["numpy", "pandas", "sklearn", "matplotlib", "seaborn",
            "scipy", "statsmodels", "xgboost", "lightgbm"]
    print(f"Python: {sys.version}")
    for pkg in pkgs:
        try:
            m = importlib.import_module(pkg)
            print(f"  {pkg}: {m.__version__}")
        except ImportError:
            print(f"  {pkg}: NO INSTALADO")

check_env()
