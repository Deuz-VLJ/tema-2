# --- FORECASTING DEMANDA DE ENERGÍA ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. CARGAR DATOS
df = pd.read_csv("Energia.csv")
print("Primeras filas:")
print(df.head())
print("\nInformación del dataset:")
print(df.info())

# 2. CREAR VARIABLE TIEMPO Y ETIQUETA
df["Tiempo"] = df["Año"] * 12 + df["Mes"]
df["Etiqueta"] = df["Año"].astype(str) + "-" + df["Mes"].astype(str).str.zfill(2)


# 3. CREAR LAG FEATURES
df["Demanda_lag1"] = df["Demanda_MW"].shift(1)
df["Demanda_lag2"] = df["Demanda_MW"].shift(2)
print("\nDataset con lag features:")
print(df.head(10))

# 4. SEPARAR DATAFRAME PARA MODELOS (sin NaN en lags), PERO NO ELIMINAR FILAS PARA GRAFICAS
df_model = df.dropna().copy()

# 5. GRAFICAR SERIE (mostrar todos los meses)
plt.figure(figsize=(12,5))
plt.plot(df["Tiempo"], df["Demanda_MW"], marker="o")
plt.title("Demanda de Energía en el tiempo")
plt.xlabel("Tiempo (Año-Mes)")
plt.ylabel("Demanda (MW)")
plt.grid()
step = max(1, int(len(df) / 12))
plt.xticks(df["Tiempo"][::step], df["Etiqueta"][::step], rotation=45, ha="right")
plt.tight_layout()
plt.show()

# 6. DEFINIR VARIABLES para el train test (solo datos completos)
X = df_model[[
	"Tiempo",
	"Temperatura",
	"Demanda_lag1",
	"Demanda_lag2"
]]
y = df_model["Demanda_MW"]

# 7. DIVIDIR DATOS
X_train, X_test, y_train, y_test = train_test_split(
	X, y,
	test_size=0.25,
	shuffle=False
)

# 8. MODELO LINEAL
modelo_lineal = LinearRegression()
modelo_lineal.fit(X_train, y_train)
pred_lineal = modelo_lineal.predict(X_test)

# 9. MODELO RANDOM FOREST
modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42)
modelo_rf.fit(X_train, y_train)
pred_rf = modelo_rf.predict(X_test)

# 10. EVALUACIÓN
def evaluar_modelo(y_real, y_pred, nombre):
	print(f"\n--- {nombre} ---")
	print("MSE:", mean_squared_error(y_real, y_pred))
	print("R2:", r2_score(y_real, y_pred))
evaluar_modelo(y_test, pred_lineal, "Regresión Lineal con Lags")
evaluar_modelo(y_test, pred_rf, "Random Forest con Lags")

# 11. PREDICCIÓN FUTURA (EJEMPLO: ENERO 2025)
futuro = pd.DataFrame({
	"Tiempo": [2025*12 + 1],
	"Temperatura": [26],  # Puedes ajustar la temperatura estimada
	"Demanda_lag1": [df["Demanda_MW"].iloc[-1]],
	"Demanda_lag2": [df["Demanda_MW"].iloc[-2]]
})
pred_lineal_fut = modelo_lineal.predict(futuro)
pred_rf_fut = modelo_rf.predict(futuro)
print("\nPredicción futura (Enero 2025):")
print("Regresión Lineal:", pred_lineal_fut[0])
print("Random Forest:", pred_rf_fut[0])

# 12. GRAFICA FINAL (mostrar todos los meses)
plt.figure(figsize=(14,6))
plt.plot(df["Tiempo"], df["Demanda_MW"], label="Histórico", color="black")
plt.plot(X_test["Tiempo"], y_test, label="Real ", marker="o")
plt.plot(X_test["Tiempo"], pred_lineal, label="Predicción Lineal", linestyle="dashed")
plt.plot(X_test["Tiempo"], pred_rf, label="Predicción RandomF", linestyle="dashed")
plt.scatter(futuro["Tiempo"], pred_lineal_fut, label="Futuro Lineal", s=120)
plt.scatter(futuro["Tiempo"], pred_rf_fut, label="Futuro RandomForest", s=120)
plt.title("Demanda real, predicciones y forecasting futuro")
plt.xlabel("Tiempo (Año-Mes)")
plt.ylabel("Demanda (MW)")
all_tiempos = pd.concat([df["Tiempo"], futuro["Tiempo"]])
all_etiquetas = pd.concat([df["Etiqueta"], pd.Series(["2025-01"])])
step = max(1, int(len(all_tiempos) / 12))
plt.xticks(all_tiempos.iloc[::step], all_etiquetas.iloc[::step], rotation=45, ha="right")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
