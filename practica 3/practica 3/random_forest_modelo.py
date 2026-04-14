"""
Modelo Random Forest para predicción de ventas
Muestra el árbol de decisión de uno de los estimadores
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import plot_tree

# ===============
# CARGA DE DATOS
# ===============
df = pd.read_csv("VentasP3.csv")
df['Temporada'] = df['Temporada'].map({'Baja': 0, 'Media': 1, 'Alta': 2})


X = df[['Precio', 'Publicidad', 'Descuento', 'Clientes', 'Temporada']]
Y = df['Ventas']
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42, shuffle=False)
modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42)
modelo_rf.fit(X_train, Y_train)


plt.figure(figsize=(20, 10))
plot_tree(
	modelo_rf.estimators_[0],
	feature_names=['Precio', 'Publicidad', 'Descuento', 'Clientes', 'Temporada'],
	filled=True, rounded=True, fontsize=10
)
plt.title('Árbol de decisión de un estimador del Random Forest')
plt.show()

# ===============
# PREDICCIÓN FUTURA
# ===============

# Predicción futura: tomar el último registro del DataFrame y predecirlo como ejemplo
valores_futuros = df.iloc[[-1]][['Precio', 'Publicidad', 'Descuento', 'Clientes', 'Temporada']]
prediccion_futura = modelo_rf.predict(valores_futuros)[0]
print('Valores usados para predicción futura:')
print(valores_futuros.to_string(index=False))
print('Predicción futura (Random Forest) para los valores calculados:', prediccion_futura)

# ===============
# MÉTRICAS DEL MODELO
# ===============
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
Y_pred_rf = modelo_rf.predict(X_test)
mse = mean_squared_error(Y_test, Y_pred_rf)
mae = mean_absolute_error(Y_test, Y_pred_rf)
r2 = r2_score(Y_test, Y_pred_rf)
print('Métricas modelo Random Forest:')
print('MSE:', mse)
print('MAE:', mae)
print('R2:', r2)
