# -*- coding: utf-8 -*-
"""Consumo_Combustible_Regresion_Lineal.ipynb

Inicialmente creado en Colab con Jupyter y continuado en Visual Studio Code

# **Regresión Lineal**

## Importar el modelo y demas librerias
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("/content/dataset_consumo_gasolina.csv")
print(df)

sns.scatterplot(data=df, x= "peso_vehiculo_kg", y="consumo_litros_100km")
plt.title("Relación entre peso del vehiculo y cosumo en litros")
plt.xlabel("peso de vehiculo (Kg)")
plt.ylabel("consumo (L/100km)")
plt.show()

"""## División de conjunto de datos"""

X = df[["peso_vehiculo_kg"]] #doble corchete para que se comporte como DataFrame
y = df['consumo_litros_100km']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) #El random_state=42 es como para especificarle que siempre tome los mismos datos aleatorios del primer intento para trabajar con ellos.

print(f"tamaño de entrenamiento: {X_train.shape[0]} muestras")
print(f"tamaño de prueba: {X_test.shape[0]} muestras")

"""## Crear una instancia del modelo"""

modelo = LinearRegression()

"""## Entrenar el modelo con los datos"""

modelo.fit(X_train, y_train)

"""## Realizar predicciones"""

y_pred = modelo.predict(X_test)
print(y_pred)

plt.figure(figsize=(8,5))
sns.scatterplot(x=X_test.squeeze(), y=y_test, label="Datos reales")
sns.lineplot(x=X_test.squeeze(), y=y_pred, color="red", label="linea de regresión")
plt.xlabel("Peso del vehiculo (Kg)")
plt.ylabel("consumo (L/1000)")
plt.title("regresión lineal: peso vs consumo")
plt.legend()
plt.grid(True)
plt.show()

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE (Error Cuadrático Medio): {mse:.2f}")
print(f"MAE (Error Absoluto Medio):{mae:.2f}")
print(f" R2 (Coef. de Determinación){r2:.2f}")

"""## Carga y Eploración Del Dataset


"""

df = pd.read_csv("/content/dataset_consumo_gasolina_multiple.csv")
print(df.head)

"""## División Dataset

"""

X = df.drop(columns=['consumo_litros_100km'])
y = df["consumo_litros_100km"]

print(f"diomensión de X: {X}")
print("----------------------")
print("dimensión de y:", y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Entrenamiento X:{X_train.shape} - y:{y_train.shape}")
print(f"Prueba X: {X_test.shape} - y:{y_test.shape}")

"""## Instancia del modelo

"""

modelo = LinearRegression()

"""## Entrenar el Modelo

"""

modelo.fit(X_train, y_train)

"""## Realizar Predicción"""

y_pred = modelo.predict(X_test)
print(y_pred)

mse = mean_absolute_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE (Error Cuadrático Medio):{mse:.2f}")
print(f"MAE (Error Absoluto Medio): {mae:.2f}")
print(f"R2 (Coeficiente de determinación): {r2:.2f}")

plt.scatter(y, y_pred, color='blue', label='predicciones')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2, label='Línea ideal')
plt.xlabel('Valores reales')
plt.ylabel('Valores predichos')
plt.title('Regresión Múltiple: Reales vs Predichos')
plt.legend()
plt.show()
