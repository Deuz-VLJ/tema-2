import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

df = pd.read_csv("VentasP3.csv")

print("PRIMERAS FILAS DEL DATASET")
print(df.head())

df['Temporada'] = df['Temporada'].map({'Baja': 0, 'Media': 1, 'Alta': 2})
df['Tiempo'] = df['Año'].astype(str) + '-' + df['Mes'].astype(str)
df['Tiempo'] = pd.to_datetime(df['Tiempo'])

plt.plot(df['Tiempo'], df['Ventas'], marker='o')
plt.xlabel('Tiempo')
plt.ylabel('Ventas')
plt.title('Ventas a lo largo del tiempo')
#plt.show()

# Variables para modelos lineal 
X = df[['Temporada']]
Y = df['Ventas']
#========================================================================================================
#modelo de regresion lineal
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42, shuffle=False)

modelo_lineal = LinearRegression()
modelo_lineal.fit(X_train, Y_train)

Y_pred = modelo_lineal.predict(X_test)


temporada_range = np.linspace(df['Temporada'].min(), df['Temporada'].max(), 100).reshape(-1, 1)
plt.figure(figsize=(8, 5))
plt.scatter(X_test, Y_test, label='Datos reales')
plt.plot(temporada_range, modelo_lineal.predict(pd.DataFrame({'Temporada': temporada_range.flatten()})), color='red', label='Regresión lineal')

# Predicción futura para Temporada=Alta (2)
valores_futuros = pd.DataFrame({'Temporada': [2]})
pred_lineal = modelo_lineal.predict(valores_futuros)[0]
plt.scatter([2], [pred_lineal], color='blue', marker='*', s=200, label='Predicción futura')

print('Predicción futura (Lineal) para Temporada=Alta:', pred_lineal)

plt.title('Regresión Lineal')
plt.xlabel('Temporada')
plt.ylabel('Ventas')
plt.legend()
plt.show()

# Métricas
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_scorexwh
mse = mean_squared_error(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)
print('Métricas modelo lineal:')
print('MSE:', mse)
print('MAE:', mae)
print('R2:', r2)
print('Predicción futura (Lineal) para Temporada=Alta:', pred_lineal)





