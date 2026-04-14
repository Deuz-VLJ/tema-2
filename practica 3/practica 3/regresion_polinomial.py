import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

# ===============
# CARGA DE DATOS
# ===============
df = pd.read_csv("VentasP3.csv")
df['Temporada'] = df['Temporada'].map({'Baja': 0, 'Media': 1, 'Alta': 2})


X = df[['Temporada']]
Y = df['Ventas']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42, shuffle=False)

modelo_poly = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
modelo_poly.fit(X_train, Y_train)
Y_pred_poly = modelo_poly.predict(X_test)

# Predicción futura para Temporada=Alta (2)
valores_futuros = pd.DataFrame({'Temporada': [2]})
pred_poli = modelo_poly.predict(valores_futuros)[0]

# Gráfica
temporada_range = np.linspace(df['Temporada'].min(), df['Temporada'].max(), 100).reshape(-1, 1)
plt.scatter(X_test, Y_test, label='Datos reales')
plt.plot(temporada_range, modelo_poly.predict(temporada_range), color='green', label='Polinomial')
plt.scatter([2], [pred_poli], color='blue', marker='*', s=200, label='Predicción futura')

print('Predicción futura (Polinomial) para Temporada=Alta:', pred_poli)
plt.title('Regresión Polinomial')
plt.xlabel('Temporada')
plt.ylabel('Ventas')
plt.legend()
plt.show()

# Métricas
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
mse = mean_squared_error(Y_test, Y_pred_poly)
mae = mean_absolute_error(Y_test, Y_pred_poly)
r2 = r2_score(Y_test, Y_pred_poly)
print('Métricas modelo polinomial:')
print('MSE:', mse)
print('MAE:', mae)
print('R2:', r2)
print('Predicción futura (Polinomial) para Temporada=Alta:', pred_poli)
