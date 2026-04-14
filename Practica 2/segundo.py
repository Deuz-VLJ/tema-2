import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


# ===============
# CARGA DE DATOS
# ===============
df = pd.read_csv("Lluvias.csv")

print("PRIMERAS FILAS DEL DATASET")
print(df.head())


# ====================
# ANALISIS ESTADISTICO
# ====================
print("\nESTADISTICA DESCRIPTIVA GENERAL")
print(df.describe())

promedio_lluvia = df["Lluvia_mm"].mean()
minimo_lluvia = df["Lluvia_mm"].min()
maximo_lluvia = df["Lluvia_mm"].max()
variabilidad_lluvia = df["Lluvia_mm"].std()

print(f"\nPromedio de lluvia: {promedio_lluvia:.2f} mm")
print(f"Valor minimo de lluvia: {minimo_lluvia:.2f} mm")
print(f"Valor maximo de lluvia: {maximo_lluvia:.2f} mm")
print(f"Variabilidad (desviacion estandar): {variabilidad_lluvia:.2f} mm")


# =============================
# GRAFICA DE LA SERIE DE TIEMPO
# =============================
df["Fecha"] = pd.to_datetime(dict(year=df["Año"], month=df["Mes"], day=1))

plt.figure(figsize=(12, 5))
plt.plot(df["Fecha"], df["Lluvia_mm"], marker="o", linewidth=1.5)
plt.title("Comportamiento historico de la lluvia mensual")
plt.xlabel("Fecha")
plt.ylabel("Lluvia (mm)")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("lluvia_historica.png")
plt.show()


# ======================
# SELECCION DE VARIABLES
# ======================
df_agosto = df[df["Mes_nombre"] == "Agosto"][["Año", "Lluvia_mm"]].copy()

print("\nDATOS FILTRADOS DEL MES DE AGOSTO")
print(df_agosto)

X = df_agosto[["Año"]]
y = df_agosto["Lluvia_mm"]


# ===========================
# MODELO DE REGRESION LINEAL
# ===========================
modelo_lineal = LinearRegression()
modelo_lineal.fit(X, y)


# ==============================
# MODELO DE REGRESION POLINOMIAL
# ==============================
modelo_polinomial = make_pipeline(
	PolynomialFeatures(degree=2),
	LinearRegression()
)
modelo_polinomial.fit(X, y)


# ==========================
# PREDICCION DE AGOSTO 2025
# ==========================
anio_prediccion = pd.DataFrame({"Año": [2025]})

prediccion_lineal = modelo_lineal.predict(anio_prediccion)[0]
prediccion_polinomial = modelo_polinomial.predict(anio_prediccion)[0]

print(f"\nPrediccion para agosto 2025 con regresion lineal: {prediccion_lineal:.2f} mm")
print(f"Prediccion para agosto 2025 con regresion polinomial: {prediccion_polinomial:.2f} mm")


# ===============================
# GRAFICA DE MODELOS Y PREDICCION
# ===============================
anios_grafica = pd.DataFrame({"Año": np.arange(df_agosto["Año"].min(), 2026)})
linea_lineal = modelo_lineal.predict(anios_grafica)
linea_polinomial = modelo_polinomial.predict(anios_grafica)

plt.figure(figsize=(12, 6))
plt.scatter(df_agosto["Año"], df_agosto["Lluvia_mm"], color="blue", s=70, label="Agosto historico")
plt.plot(anios_grafica["Año"], linea_lineal, color="orange", label="Regresion lineal")
plt.plot(anios_grafica["Año"], linea_polinomial, color="green", label="Regresion polinomial")
plt.scatter(2025, prediccion_lineal, color="red", s=120, label="Prediccion lineal 2025")
plt.scatter(2025, prediccion_polinomial, color="purple", s=120, label="Prediccion polinomial 2025")
plt.title("Prediccion de lluvia para agosto 2025")
plt.xlabel("Año")
plt.ylabel("Lluvia en agosto (mm)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("prediccion_agosto_2025.png")
plt.show()

print("\nSe generaron las graficas: lluvia_historica.png y prediccion_agosto_2025.png")
