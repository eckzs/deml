"""
================================================================================
  PANDAS CHEATSHEET — DataFrames & Data Manipulation
================================================================================
"""
import pandas as pd
import numpy as np

# ── CREACIÓN ──────────────────────────────────────────────────────────────────

# Series — array 1D con etiquetas
s = pd.Series([10, 20, 30], index=["a", "b", "c"])
s = pd.Series({"a": 1, "b": 2, "c": 3})

# DataFrame — tabla 2D
df = pd.DataFrame({
    "nombre": ["Ana", "Luis", "Mia"],
    "edad":   [25, 30, 22],
    "score":  [8.5, 7.0, 9.2],
})

# Desde otras estructuras
pd.DataFrame(np.random.randn(5, 3), columns=["A", "B", "C"])
pd.DataFrame([(1, "a"), (2, "b")], columns=["num", "letra"])

# ── I/O ───────────────────────────────────────────────────────────────────────

df = pd.read_csv("data.csv")
df = pd.read_csv("data.csv", sep=";", encoding="utf-8", index_col=0)
df = pd.read_csv("data.csv", usecols=["col1", "col2"], nrows=1000)
df = pd.read_csv("data.csv", parse_dates=["fecha"], na_values=["N/A", "-"])

df.to_csv("output.csv", index=False)
df.to_csv("output.csv", sep=";", float_format="%.2f")

df = pd.read_excel("data.xlsx", sheet_name="Hoja1")
df.to_excel("output.xlsx", sheet_name="resultado", index=False)

df = pd.read_parquet("data.parquet")   # formato columnar eficiente
df.to_parquet("output.parquet")

df = pd.read_json("data.json")
df.to_json("output.json", orient="records")

pd.read_sql("SELECT * FROM tabla", con=engine)  # desde SQL

# ── INSPECCIÓN ───────────────────────────────────────────────────────────────

df.head(5)       # primeras n filas
df.tail(5)       # últimas n filas
df.sample(10)    # n filas aleatorias

df.shape         # (filas, columnas)
df.info()        # tipos de datos, nulls, memoria
df.describe()    # estadísticas descriptivas (numéricas)
df.describe(include="all")  # incluye categóricas

df.dtypes        # tipo de cada columna
df.columns       # lista de columnas
df.index         # índice
df.values        # numpy array subyacente
df.to_numpy()    # igual, más explícito

df.memory_usage(deep=True)  # memoria por columna en bytes

# ── SELECCIÓN ─────────────────────────────────────────────────────────────────

# Por columnas
df["nombre"]              # Series
df[["nombre", "edad"]]    # DataFrame
df.nombre                 # dot notation (evitar en código producción)

# Por filas y columnas — loc (etiquetas) y iloc (posición)
df.loc[0]                         # fila por etiqueta de índice
df.loc[0:2]                       # filas 0 a 2 (incluye el 2)
df.loc[0, "nombre"]               # celda específica
df.loc[0:2, ["nombre", "edad"]]   # filas 0-2, columnas específicas
df.loc[:, "edad":]                # desde columna "edad" en adelante

df.iloc[0]                  # primera fila por posición
df.iloc[0:3]                # filas 0, 1, 2
df.iloc[0, 1]               # fila 0, col 1
df.iloc[:, 1:3]             # todas las filas, cols 1 y 2
df.iloc[[0, 2, 4], [0, 1]]  # filas y cols específicas

# at / iat — acceso escalar (más rápido)
df.at[0, "nombre"]   # por etiqueta
df.iat[0, 0]         # por posición

# ── FILTRADO (BOOLEAN INDEXING) ───────────────────────────────────────────────

df[df["edad"] > 25]
df[df["nombre"] == "Ana"]
df[(df["edad"] > 20) & (df["score"] >= 8.0)]    # AND
df[(df["edad"] < 22) | (df["score"] > 9.0)]     # OR
df[~(df["edad"] == 30)]                          # NOT

df[df["nombre"].isin(["Ana", "Mia"])]
df[~df["nombre"].isin(["Luis"])]
df[df["nombre"].str.startswith("A")]
df[df["nombre"].str.contains("ui", case=False)]

df.query("edad > 25 and score >= 8.0")           # más legible
df.query("nombre in ['Ana', 'Mia']")

# ── NULOS ─────────────────────────────────────────────────────────────────────

df.isnull()              # máscara de nulos
df.isna()                # alias
df.notnull()
df.isnull().sum()        # conteo por columna
df.isnull().sum().sum()  # total de nulos

df.dropna()                        # elimina filas con cualquier nulo
df.dropna(axis=1)                  # elimina columnas
df.dropna(subset=["nombre"])       # solo si esa columna es nula
df.dropna(thresh=2)                # mantiene filas con al menos 2 no-nulos

df.fillna(0)
df.fillna({"edad": 0, "score": df["score"].mean()})
df["score"].fillna(df["score"].median(), inplace=True)
df.fillna(method="ffill")   # forward fill
df.fillna(method="bfill")   # backward fill
df.interpolate()             # interpolación lineal

# ── TRANSFORMACIONES ──────────────────────────────────────────────────────────

# Agregar / modificar columnas
df["nueva"] = df["edad"] * 2
df["categoria"] = np.where(df["score"] >= 8, "alto", "bajo")
df.assign(rango=df["score"].rank())    # sin modificar original

# Eliminar
df.drop("nueva", axis=1)             # columna
df.drop(["nueva", "categoria"], axis=1)
df.drop(0, axis=0)                   # fila por índice
df.drop(index=0)                     # igual

# Renombrar
df.rename(columns={"nombre": "name", "edad": "age"})
df.columns = ["a", "b", "c"]         # reemplaza todos
df.add_prefix("col_")                # prefijo a todas las columnas
df.add_suffix("_v1")

# Tipo de datos
df["edad"] = df["edad"].astype(float)
df["edad"] = pd.to_numeric(df["edad"], errors="coerce")   # NaN si falla
df["fecha"] = pd.to_datetime(df["fecha"])
df["fecha"] = pd.to_datetime(df["fecha"], format="%Y-%m-%d")

# Ordenar
df.sort_values("score", ascending=False)
df.sort_values(["edad", "score"], ascending=[True, False])
df.sort_index()

# Reset / set index
df.reset_index(drop=True)         # resetea el índice
df.set_index("nombre")            # usa una columna como índice

# Duplicados
df.duplicated()                          # máscara
df.duplicated(subset=["nombre"])
df.drop_duplicates()
df.drop_duplicates(subset=["nombre"], keep="first")

# ── APPLY / MAP ───────────────────────────────────────────────────────────────

# apply sobre columna (Series)
df["score"].apply(lambda x: x * 2)
df["nombre"].apply(str.upper)
df["edad"].apply(lambda x: "adulto" if x >= 18 else "menor")

# apply sobre filas
df.apply(lambda row: row["score"] * row["edad"], axis=1)

# map — solo Series, reemplaza valores
df["nombre"].map({"Ana": "A", "Luis": "L", "Mia": "M"})
df["score"].map(lambda x: round(x))

# applymap / map (df) — DataFrame elemento a elemento
df.map(lambda x: x if pd.notna(x) else 0)  # pandas >= 2.1

# vectorized string ops — mucho más rápido que apply
df["nombre"].str.upper()
df["nombre"].str.lower()
df["nombre"].str.strip()
df["nombre"].str.replace("a", "A", regex=False)
df["nombre"].str.contains("a")
df["nombre"].str.split(",", expand=True)  # expande en columnas
df["nombre"].str.len()
df["nombre"].str[0]   # primer carácter

# ── GROUPBY ───────────────────────────────────────────────────────────────────

g = df.groupby("categoria")
g["score"].mean()              # media por grupo
g["score"].agg(["mean", "std", "count"])
g.agg({"score": "mean", "edad": "max"})
g.agg(score_mean=("score", "mean"), edad_max=("edad", "max"))  # named aggregation

g.size()               # cantidad por grupo
g.ngroups              # número de grupos
g.groups               # dict {grupo: índices}

# Transformaciones que mantienen la forma original
df["score_zscore"] = g["score"].transform(lambda x: (x - x.mean()) / x.std())
df["rank_en_grupo"] = g["score"].transform("rank")

# Filtrado por grupo
g.filter(lambda x: x["score"].mean() > 8)

# Iteración
for name, group in g:
    print(name, group.shape)

# Pivot Table
pd.pivot_table(df, values="score", index="categoria", columns="nombre",
               aggfunc="mean", fill_value=0)

# ── MERGE / JOIN ──────────────────────────────────────────────────────────────

df1 = pd.DataFrame({"id": [1, 2, 3], "nombre": ["A", "B", "C"]})
df2 = pd.DataFrame({"id": [2, 3, 4], "score":  [8, 9, 7]})

pd.merge(df1, df2, on="id")                    # inner join (default)
pd.merge(df1, df2, on="id", how="left")        # left join
pd.merge(df1, df2, on="id", how="right")       # right join
pd.merge(df1, df2, on="id", how="outer")       # outer join
pd.merge(df1, df2, left_on="id", right_on="id")  # columnas con distinto nombre
pd.merge(df1, df2, on="id", suffixes=("_x", "_y"))  # sufijos para columnas duplicadas

df1.join(df2.set_index("id"), on="id")         # join por índice

pd.concat([df1, df2])               # apilar verticalmente
pd.concat([df1, df2], ignore_index=True)  # resetea índice
pd.concat([df1, df2], axis=1)       # apilar horizontalmente

# ── FECHAS / TIEMPO ───────────────────────────────────────────────────────────

df["fecha"] = pd.to_datetime(df["fecha"])
df["fecha"].dt.year
df["fecha"].dt.month
df["fecha"].dt.day
df["fecha"].dt.hour
df["fecha"].dt.dayofweek      # 0=lunes, 6=domingo
df["fecha"].dt.is_month_end
df["fecha"].dt.quarter

# Aritmética de fechas
df["fecha"] + pd.Timedelta(days=7)
df["fecha2"] - df["fecha1"]    # duración
(df["fecha2"] - df["fecha1"]).dt.days  # días como int

# Rango de fechas
pd.date_range("2024-01-01", "2024-12-31", freq="D")   # diario
pd.date_range("2024-01-01", periods=12, freq="ME")     # mensual fin de mes
pd.date_range("2024-01-01", periods=52, freq="W")      # semanal

# Resample (similar a groupby pero para fechas)
df.set_index("fecha").resample("ME")["valor"].sum()     # suma mensual
df.set_index("fecha").resample("QE")["valor"].mean()    # media trimestral

# ── RESHAPE ───────────────────────────────────────────────────────────────────

# Pivot (wide ↔ long)
df_wide = df.pivot(index="nombre", columns="variable", values="valor")
df_long  = df_wide.reset_index().melt(id_vars="nombre",
                                       var_name="variable",
                                       value_name="valor")

# Stack / Unstack
df.stack()     # columnas → filas (long)
df.unstack()   # filas → columnas (wide)

# ── WINDOW / ROLLING ─────────────────────────────────────────────────────────

df["rol_mean"]  = df["score"].rolling(window=3).mean()
df["rol_std"]   = df["score"].rolling(window=3, min_periods=1).std()
df["rol_max"]   = df["score"].rolling(3).max()
df["cum_sum"]   = df["score"].cumsum()
df["cum_mean"]  = df["score"].expanding().mean()
df["ewm_mean"]  = df["score"].ewm(span=3).mean()  # media ponderada exponencial

# ── CATEGORICALS ─────────────────────────────────────────────────────────────

df["cat"] = df["categoria"].astype("category")
df["cat"].cat.codes          # etiquetas numéricas
df["cat"].cat.categories     # categorías únicas
df["cat"].cat.add_categories(["nuevo"])
df["cat"].cat.rename_categories({"alto": "high"})

# Ordenar categorías (e.g. tallas)
from pandas.api.types import CategoricalDtype
orden = CategoricalDtype(categories=["bajo", "medio", "alto"], ordered=True)
df["cat"] = df["categoria"].astype(orden)
df[df["cat"] > "bajo"]   # comparación ordinal

# ── OPTIMIZACIÓN DE MEMORIA ───────────────────────────────────────────────────

# Convertir int64 → tipo más pequeño
df["edad"] = pd.to_numeric(df["edad"], downcast="integer")
df["score"] = pd.to_numeric(df["score"], downcast="float")

# Convertir strings a categorías (cuando hay pocos valores únicos)
for col in df.select_dtypes("object").columns:
    if df[col].nunique() / len(df) < 0.5:
        df[col] = df[col].astype("category")

# ── PATRONES COMUNES EN DATA/ML ───────────────────────────────────────────────

# Seleccionar columnas numéricas / categóricas
num_cols = df.select_dtypes(include=["number"]).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

# Correlación
df.corr(numeric_only=True)
df.corr()["target"].sort_values(ascending=False)  # correlación con target

# Value counts
df["categoria"].value_counts()
df["categoria"].value_counts(normalize=True)  # proporciones

# Cross-tabulation
pd.crosstab(df["genero"], df["categoria"])
pd.crosstab(df["genero"], df["categoria"], normalize="index")  # % por fila

# Clip outliers
df["score"] = df["score"].clip(lower=0, upper=100)

# Binning
pd.cut(df["edad"], bins=[0, 18, 35, 60, 100], labels=["niño", "joven", "adulto", "mayor"])
pd.qcut(df["score"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])  # por cuartiles

# Encoding dummy
pd.get_dummies(df, columns=["categoria"])
pd.get_dummies(df, columns=["categoria"], drop_first=True)  # evita multicolinealidad

# Chaining fluido (readable pipeline)
resultado = (
    df
    .dropna(subset=["score"])
    .query("edad >= 18")
    .assign(score_norm=lambda x: (x.score - x.score.mean()) / x.score.std())
    .sort_values("score_norm", ascending=False)
    .reset_index(drop=True)
)
