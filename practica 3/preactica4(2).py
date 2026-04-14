import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pandas.plotting import autocorrelation_plot
from statsmodels.tsa.arima.model import ARIMA #pip install statsmodels

df = pd.read_csv("VentasP3.csv")
df["Tiempo"] = df["Año"] * 12 + df["Mes"]
print(df.head())
plt.figure(figsize=(10,5))
plt.plot(df["Tiempo"], df["Ventas"], marker="o")
plt.title("Serie de tiempo de ventas")
plt.xlabel("Tiempo")
plt.ylabel("Ventas")
plt.grid()
plt.show()
df["Ventas_lag1"] = df["Ventas"].shift(1)
df["Ventas_lag2"] = df["Ventas"].shift(2)
df = df.dropna()
# Valores cercanos a 1 alta relación
#valores cercanos a 0 baja relacion
print("\nCorrelación:")
print(df[["Ventas", "Ventas_lag1", "Ventas_lag2"]].corr())
plt.figure(figsize=(8,5))
autocorrelation_plot(df["Ventas"])
plt.title("Autocorrelación de ventas")
plt.show()
#MODELO ARIMA
# Usar solo la serie
serie = df["Ventas"]
# Crear modelo ARIMA
modelo_arima = ARIMA(serie, order=(2,1,2))
modelo_arima_fit = modelo_arima.fit()
print(modelo_arima_fit.summary())
#FORESCASTING ( PREDICCION ) CON ARIMA
predicciones = modelo_arima_fit.forecast(steps=3)
print("\nPredicciones futuras:")
print(predicciones)
#GRAFICAR RESULTADOS
plt.figure(figsize=(10,6))
# Datos reales
plt.plot(df["Tiempo"], df["Ventas"], label="Histórico")
# Futuro
tiempo_futuro = [df["Tiempo"].iloc[-1] + i for i in range(1,4)]
plt.plot(tiempo_futuro, predicciones, marker="o", linestyle="dashed",
label="Forecast ARIMA")
plt.title("Forecasting con ARIMA")
plt.xlabel("Tiempo")
plt.ylabel("Ventas")
plt.legend()
plt.grid()
plt.show()