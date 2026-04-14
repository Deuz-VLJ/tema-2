import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
df = pd.read_csv("Ventas.csv")
print(df.head())
print("\nEstadistica descriptiva")
print(df.describe())
plt.figure(figsize=(10,5))
plt.plot(df["Mes"], df["Ventas"], marker="o")
plt.title("Ventas mensuales retail")
plt.xlabel("Mes")
plt.ylabel("Ventas")
plt.show()

X = df[["Mes"]]
y = df["Ventas"]
X_train, X_test, y_train, y_test = train_test_split(
 X, y,
 test_size=0.25,
 shuffle=False
)

modelo_lineal = LinearRegression()
modelo_lineal.fit(X_train, y_train)
pred_lineal = modelo_lineal.predict(X_test)


modelo_poli = make_pipeline(
 PolynomialFeatures(degree=3),
 LinearRegression()
)
modelo_poli.fit(X_train, y_train)
pred_poli = modelo_poli.predict(X_test)
print("\nMODELO LINEAL")
print("MSE:", mean_squared_error(y_test, pred_lineal))
print("R2:", r2_score(y_test, pred_lineal))
print("\nMODELO POLINOMIAL")
print("MSE:", mean_squared_error(y_test, pred_poli))
print("R2:", r2_score(y_test, pred_poli))

mes_futuro = np.array([[61]])
pred_lineal_futuro = modelo_lineal.predict(mes_futuro)
pred_poli_futuro = modelo_poli.predict(mes_futuro)
print("\nPrediccion mes 61 (lineal):", pred_lineal_futuro)
print("Prediccion mes 61 (polinomial):", pred_poli_futuro)
plt.figure(figsize=(10,6))
# datos reales
plt.plot(df["Mes"], df["Ventas"], marker="o", label="Datos reales")
# prediccion lineal
plt.plot(X_test, pred_lineal, marker="x", label="Predicción lineal")
# prediccion polinomial
plt.plot(X_test, pred_poli, marker="s", label="Predicción polinomial")
# prediccion futura
plt.scatter(61, pred_poli_futuro, color="green", s=150, label="Predicción mes 61 polinomial")
# prediccion futura
plt.scatter(61, pred_lineal_futuro, color="orange", s=150,
label="Predicción mes 61 lineal")
plt.xlabel("Mes")
plt.ylabel("Ventas")
plt.title("Serie de tiempo con tendencia y estacionalidad")
plt.legend()
plt.show()