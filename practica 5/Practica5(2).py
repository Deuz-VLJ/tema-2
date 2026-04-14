# --- FORECASTING DEMANDA DE ENERGÍA CON ARIMA ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pandas.plotting import autocorrelation_plot
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# 1. CARGAR DATOS
df = pd.read_csv("Energia.csv")
df["Tiempo"] = df["Año"] * 12 + df["Mes"]
df["Etiqueta"] = df["Año"].astype(str) + "-" + df["Mes"].astype(str).str.zfill(2)
print(df.head())

# 2. GRAFICAR SERIE
plt.figure(figsize=(12,5))
plt.plot(df["Tiempo"], df["Demanda_MW"], marker="o")
plt.title("Serie de tiempo de demanda de energía")
plt.xlabel("Tiempo (Año-Mes)")
plt.ylabel("Demanda (MW)")
plt.grid()
step = max(1, int(len(df) / 12))
plt.xticks(df["Tiempo"][::step], df["Etiqueta"][::step], rotation=45, ha="right")
plt.tight_layout()
plt.show()

# 3. CREAR LAGS
df["Demanda_lag1"] = df["Demanda_MW"].shift(1)
df["Demanda_lag2"] = df["Demanda_MW"].shift(2)
df = df.dropna()


# 5. MODELO ARIMA (univariado)
serie = df["Demanda_MW"]
modelo_arima = ARIMA(serie, order=(2,1,2))
modelo_arima_fit = modelo_arima.fit()
print("\nResumen ARIMA univariado:")
print(modelo_arima_fit.summary())

# 6. MODELO ARIMAX (con exógena Temperatura)
exog = df[["Temperatura"]]
modelo_arimax = SARIMAX(df["Demanda_MW"], order=(2,1,2), exog=exog)
modelo_arimax_fit = modelo_arimax.fit(disp=False)
print("\nResumen ARIMAX (con Temperatura):")
print(modelo_arimax_fit.summary())

# 7. FORECASTING (PREDICCI3N) CON ARIMA Y ARIMAX
pasos_futuro = 3
predicciones_arima = modelo_arima_fit.forecast(steps=pasos_futuro)

# Para ARIMAX, necesitamos valores futuros de Temperatura (usamos el último valor repetido)
last_temp = df["Temperatura"].iloc[-1]
exog_futuro = np.array([last_temp]*pasos_futuro).reshape(-1,1)
predicciones_arimax = modelo_arimax_fit.forecast(steps=pasos_futuro, exog=exog_futuro)

print("\nPredicciones futuras ARIMA:")
print(predicciones_arima)

print("\nPredicciones futuras ARIMAX (con Temperatura):")
print(predicciones_arimax)

# --- ANÁLISIS MULTIVARIADO: TEMPERATURA Y TIEMPO ---
print("\n--- ANÁLISIS MULTIVARIADO: TEMPERATURA Y TIEMPO ---")
# Graficar Temperatura vs Tiempo
plt.figure(figsize=(12,5))
plt.plot(df["Tiempo"], df["Temperatura"], marker="o", color="orange")
plt.title("Serie de tiempo de Temperatura")
plt.xlabel("Tiempo (Año-Mes)")
plt.ylabel("Temperatura")
plt.grid()
plt.xticks(df["Tiempo"][::step], df["Etiqueta"][::step], rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Modelo ARIMAX para predecir Temperatura usando Tiempo como exógena
from statsmodels.tsa.statespace.sarimax import SARIMAX
exog_tiempo = df[["Tiempo"]]
modelo_temp_arimax = SARIMAX(df["Temperatura"], order=(1,1,1), exog=exog_tiempo)
modelo_temp_arimax_fit = modelo_temp_arimax.fit(disp=False)
print("\nResumen ARIMAX para Temperatura ~ Tiempo:")
print(modelo_temp_arimax_fit.summary())

# Forecast de Temperatura a futuro
pasos_futuro_temp = 3
tiempo_futuro_temp = np.array([df["Tiempo"].iloc[-1] + i for i in range(1, pasos_futuro_temp+1)]).reshape(-1,1)
pred_temp_arimax = modelo_temp_arimax_fit.forecast(steps=pasos_futuro_temp, exog=tiempo_futuro_temp)
print("\nPredicción futura de Temperatura (ARIMAX):")
print(pred_temp_arimax)

# Graficar resultado
plt.figure(figsize=(12,5))
plt.plot(df["Tiempo"], df["Temperatura"], label="Histórico", marker="o", color="orange")
plt.plot(tiempo_futuro_temp.flatten(), pred_temp_arimax, marker="s", linestyle="dashed", label="Forecast ARIMAX (Temp~Tiempo)", color="red")
plt.title("Forecasting de Temperatura con ARIMAX (usando Tiempo)")
plt.xlabel("Tiempo (Año-Mes)")
plt.ylabel("Temperatura")
all_tiempos_temp = pd.concat([df["Tiempo"], pd.Series(tiempo_futuro_temp.flatten())])
all_etiquetas_temp = pd.concat([df["Etiqueta"], pd.Series([f"Futuro{i+1}" for i in range(pasos_futuro_temp)])])
step_temp = max(1, int(len(all_tiempos_temp) / 12))
plt.xticks(all_tiempos_temp.iloc[::step_temp], all_etiquetas_temp.iloc[::step_temp], rotation=45, ha="right")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# 8. GRAFICAR RESULTADOS
plt.figure(figsize=(12,6))
plt.plot(df["Tiempo"], df["Demanda_MW"], label="Histórico")
tiempo_futuro = [df["Tiempo"].iloc[-1] + i for i in range(1, pasos_futuro+1)]
plt.plot(tiempo_futuro, predicciones_arima, marker="o", linestyle="dashed", label="Forecast ARIMA")
plt.plot(tiempo_futuro, predicciones_arimax, marker="s", linestyle="dashed", label="Forecast ARIMAX (Temp)")
plt.title("Forecasting de demanda de energía: ARIMA vs ARIMAX (Temperatura)")
plt.xlabel("Tiempo (Año-Mes)")
plt.ylabel("Demanda (MW)")
# Etiquetas del eje x
all_tiempos = pd.concat([df["Tiempo"], pd.Series(tiempo_futuro)])
all_etiquetas = pd.concat([df["Etiqueta"], pd.Series([f"Futuro{i+1}" for i in range(pasos_futuro)])])
step = max(1, int(len(all_tiempos) / 12))
plt.xticks(all_tiempos.iloc[::step], all_etiquetas.iloc[::step], rotation=45, ha="right")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
all_tiempos = pd.concat([df["Tiempo"], pd.Series(tiempo_futuro)])
all_etiquetas = pd.concat([df["Etiqueta"], pd.Series(["Futuro1","Futuro2","Futuro3"][:pasos_futuro])])
step = max(1, int(len(all_tiempos) / 12))
plt.xticks(all_tiempos.iloc[::step], all_etiquetas.iloc[::step], rotation=45, ha="right")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
