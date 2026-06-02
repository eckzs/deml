"""
================================================================================
  TIME SERIES — Series de Tiempo con Pandas, Statsmodels y Sklearn
================================================================================
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings("ignore")

# ── CREACIÓN Y CARGA ──────────────────────────────────────────────────────────

# Rango de fechas
idx = pd.date_range("2020-01-01", periods=365 * 3, freq="D")

# Serie sintética: tendencia + estacionalidad + ruido
t = np.arange(len(idx))
trend      = 0.05 * t
seasonal   = 10 * np.sin(2 * np.pi * t / 365) + 3 * np.sin(2 * np.pi * t / 7)
noise      = np.random.randn(len(idx)) * 2
ts = pd.Series(trend + seasonal + noise + 50, index=idx, name="valor")

# Leer serie desde CSV
# ts = pd.read_csv("data.csv", parse_dates=["fecha"], index_col="fecha")["valor"]
# ts = ts.sort_index().asfreq("D")   # asignar frecuencia explícita

# ── INSPECCIÓN ───────────────────────────────────────────────────────────────

ts.head(); ts.tail()
ts.describe()
ts.index.freq         # frecuencia del índice (D, H, ME, ...)
ts.shape
ts.dtype

# ── OPERACIONES BÁSICAS ───────────────────────────────────────────────────────

# Slicing temporal
ts["2021"]                          # todo el año 2021
ts["2021-03"]                       # marzo 2021
ts["2021-01":"2021-06"]             # rango
ts[ts.index >= "2022-01-01"]

# Resample (downsampling / upsampling)
ts_monthly = ts.resample("ME").mean()     # media mensual
ts_weekly  = ts.resample("W").sum()       # suma semanal
ts_hourly  = ts.resample("H").interpolate()  # upsample interpolando

# Frecuencias comunes: "D"=día, "W"=semana, "ME"=fin mes, "MS"=inicio mes
# "QE"=fin trimestre, "YE"=fin año, "H"=hora, "T"/"min"=minuto, "S"=segundo

# Shift y diff
ts.shift(1)          # lags (retraso)
ts.shift(-1)         # leads (adelanto)
ts.diff(1)           # diferencia respecto al periodo anterior
ts.diff(365)         # diferencia YoY (año contra año)
ts.pct_change(1)     # variación porcentual

# Rolling windows
ts.rolling(7).mean()                        # media móvil 7 días
ts.rolling(30, min_periods=7).std()         # std 30 días
ts.rolling(7).agg(["mean", "std", "min", "max"])

# Expanding
ts.expanding().mean()    # media acumulada
ts.expanding().max()

# EWM (media ponderada exponencial)
ts.ewm(span=7).mean()        # span: número de periodos
ts.ewm(alpha=0.3).mean()     # alpha: factor de suavizado (0-1)
ts.ewm(halflife=7).mean()    # halflife en días

# ── VISUALIZACIÓN ─────────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# Serie original + suavizado
axes[0].plot(ts, alpha=0.5, label="Original")
axes[0].plot(ts.rolling(30).mean(), label="Media móvil 30d", linewidth=2)
axes[0].set_title("Serie temporal"); axes[0].legend()

# Diferencias
axes[1].plot(ts.diff(1), alpha=0.7)
axes[1].axhline(0, color="red", linewidth=0.8)
axes[1].set_title("Diferencias (d=1)")

# Resample mensual
axes[2].plot(ts.resample("ME").mean(), "o-")
axes[2].set_title("Media mensual")

plt.tight_layout()
plt.show()

# ── DESCOMPOSICIÓN ────────────────────────────────────────────────────────────

from statsmodels.tsa.seasonal import seasonal_decompose, STL

# Descomposición clásica
decomp = seasonal_decompose(ts, model="additive", period=365)
# model: "additive" (tendencia + estacionalidad + residuo)
#        "multiplicative" (tendencia * estacionalidad * residuo)
decomp.trend; decomp.seasonal; decomp.resid; decomp.observed

fig = decomp.plot()
fig.suptitle("Descomposición Clásica", y=1.02)
plt.tight_layout()
plt.show()

# STL — más robusto a outliers y estacionalidad cambiante
stl = STL(ts, period=365, robust=True)
stl_fit = stl.fit()
stl_fit.trend; stl_fit.seasonal; stl_fit.resid

stl_fit.plot()
plt.tight_layout()

# ── ESTACIONARIEDAD ───────────────────────────────────────────────────────────

from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf

# ADF: H0 = no estacionaria (tiene raíz unitaria)
# p < 0.05  →  rechazar H0 → ES estacionaria
result = adfuller(ts, autolag="AIC")
print(f"ADF stat: {result[0]:.3f}  p-value: {result[1]:.4f}")
print(f"Estacionaria: {result[1] < 0.05}")

# KPSS: H0 = estacionaria
# p < 0.05  →  rechazar H0 → NO ES estacionaria
result_kpss = kpss(ts, regression="c")
print(f"\nKPSS stat: {result_kpss[0]:.3f}  p-value: {result_kpss[1]:.4f}")

# Hacer estacionaria
ts_diff1 = ts.diff(1).dropna()         # diferencia de orden 1
ts_diff_s = ts.diff(365).dropna()      # diferencia estacional
ts_log = np.log(ts)                    # log (si valores > 0)
ts_log_diff = ts_log.diff(1).dropna()  # log + diff (muy común)

# ── ACF y PACF ────────────────────────────────────────────────────────────────

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(ts, lags=50, ax=axes[0])    # autocorrelación
plot_pacf(ts, lags=50, ax=axes[1])   # autocorrelación parcial
plt.tight_layout()

# Interpretación:
# ACF:  decae lentamente → no estacionaria
#       corte en lag k   → MA(k)
# PACF: corte en lag p   → AR(p)

# ── MODELOS ARIMA / SARIMA ────────────────────────────────────────────────────

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

train = ts[:"2021"]
test  = ts["2022":]

# ARIMA(p, d, q): AR + Integrado + MA
# p = AR order, d = diferenciación, q = MA order
model_arima = ARIMA(train, order=(1, 1, 1))
res_arima   = model_arima.fit()
print(res_arima.summary())

# Pronóstico
forecast_arima = res_arima.forecast(steps=len(test))
pred_ci        = res_arima.get_forecast(len(test)).conf_int()

# SARIMA(p,d,q)(P,D,Q)[s]: ARIMA + componente estacional
# s = periodo estacional (365 para diario, 12 para mensual)
model_sarima = SARIMAX(train,
                       order=(1, 1, 1),
                       seasonal_order=(1, 1, 1, 12),  # mensual
                       enforce_stationarity=False,
                       enforce_invertibility=False)
res_sarima = model_sarima.fit(disp=False)

# Diagnóstico de residuales
res_arima.plot_diagnostics(figsize=(12, 8))
plt.tight_layout()

# ── AUTO ARIMA ────────────────────────────────────────────────────────────────
# pip install pmdarima

try:
    import pmdarima as pm
    auto = pm.auto_arima(train,
                         seasonal=True, m=12,
                         information_criterion="aic",
                         stepwise=True,
                         trace=True)
    auto.summary()
    auto.predict(n_periods=len(test))
except ImportError:
    print("pip install pmdarima")

# ── PROPHET ───────────────────────────────────────────────────────────────────
# pip install prophet

try:
    from prophet import Prophet

    df_prophet = pd.DataFrame({"ds": ts.index, "y": ts.values})

    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="additive",    # "additive" o "multiplicative"
        changepoint_prior_scale=0.05,   # flexibilidad de la tendencia
        seasonality_prior_scale=10.0,
        interval_width=0.95,
    )
    # Agregar holidays / feriados
    # m.add_country_holidays(country_name="PE")

    m.fit(df_prophet)

    future = m.make_future_dataframe(periods=365)
    forecast = m.predict(future)
    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail()

    fig1 = m.plot(forecast)
    fig2 = m.plot_components(forecast)
    plt.show()

except ImportError:
    print("pip install prophet")

# ── ML PARA TIME SERIES ───────────────────────────────────────────────────────
# Convertir el problema de forecast en regresión supervisada

def create_lag_features(series, lags=7, rolling_windows=[7, 30]):
    df_feat = pd.DataFrame({"y": series})
    # Lag features
    for lag in range(1, lags + 1):
        df_feat[f"lag_{lag}"] = series.shift(lag)
    # Rolling features
    for w in rolling_windows:
        df_feat[f"roll_mean_{w}"] = series.shift(1).rolling(w).mean()
        df_feat[f"roll_std_{w}"]  = series.shift(1).rolling(w).std()
        df_feat[f"roll_max_{w}"]  = series.shift(1).rolling(w).max()
    # Calendar features
    df_feat["dayofweek"]  = series.index.dayofweek
    df_feat["month"]      = series.index.month
    df_feat["quarter"]    = series.index.quarter
    df_feat["is_weekend"] = (series.index.dayofweek >= 5).astype(int)
    df_feat["day"]        = series.index.day
    df_feat["year"]       = series.index.year
    return df_feat.dropna()

df_ml = create_lag_features(ts, lags=14, rolling_windows=[7, 14, 30])
X_ml  = df_ml.drop("y", axis=1)
y_ml  = df_ml["y"]

# Time series split (NO usar random split — future leakage!)
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5, test_size=30)
for train_idx, test_idx in tscv.split(X_ml):
    X_tr = X_ml.iloc[train_idx]
    X_te = X_ml.iloc[test_idx]

# Visualizar los splits
fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
for i, (tr_idx, te_idx) in enumerate(tscv.split(X_ml)):
    axes[i].plot(X_ml.index, [1] * len(X_ml), ".", color="lightgray")
    axes[i].plot(X_ml.index[tr_idx], [1] * len(tr_idx), ".", color="blue", label="train")
    axes[i].plot(X_ml.index[te_idx], [1] * len(te_idx), ".", color="red", label="test")
    axes[i].set_yticks([])
    if i == 0: axes[i].legend()
plt.suptitle("TimeSeriesSplit")
plt.tight_layout()

# Entrenar LightGBM para forecast
try:
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    # Último split para evaluación
    for train_idx, test_idx in tscv.split(X_ml):
        pass   # quedarse con el último

    X_tr_ts = X_ml.iloc[train_idx]
    X_te_ts = X_ml.iloc[test_idx]
    y_tr_ts = y_ml.iloc[train_idx]
    y_te_ts = y_ml.iloc[test_idx]

    lgb_ts = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                 num_leaves=31, random_state=42)
    lgb_ts.fit(X_tr_ts, y_tr_ts,
               eval_set=[(X_te_ts, y_te_ts)],
               callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])

    y_hat = lgb_ts.predict(X_te_ts)
    print(f"\nLGBM MAE: {mean_absolute_error(y_te_ts, y_hat):.3f}")
    print(f"LGBM RMSE: {np.sqrt(mean_squared_error(y_te_ts, y_hat)):.3f}")

    # Plot
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y_te_ts.index, y_te_ts, label="Real")
    ax.plot(y_te_ts.index, y_hat, label="Predicho", linestyle="--")
    ax.set_title("Forecast vs Real"); ax.legend()
    plt.tight_layout()
except ImportError:
    print("pip install lightgbm")

# ── MÉTRICAS DE FORECAST ──────────────────────────────────────────────────────

def forecast_metrics(y_true, y_pred):
    mae   = np.mean(np.abs(y_true - y_pred))
    rmse  = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape  = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
    mase  = mae / np.mean(np.abs(np.diff(y_true)))   # vs naive forecast
    return {"MAE": mae, "RMSE": rmse, "MAPE%": mape, "sMAPE%": smape, "MASE": mase}

# ── DETECCIÓN DE ANOMALÍAS EN TS ─────────────────────────────────────────────

# IQR rolling
roll_mean = ts.rolling(30).mean()
roll_std  = ts.rolling(30).std()
z_score   = (ts - roll_mean) / roll_std
anomalies = ts[z_score.abs() > 3]

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(ts, alpha=0.7, label="Serie")
ax.scatter(anomalies.index, anomalies, color="red", zorder=5, label="Anomalías")
ax.legend(); plt.tight_layout()
