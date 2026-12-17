import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split

data = np.genfromtxt('conso_campus_aix.csv', delimiter=',')

valeurs = data[:, 0:8]
conso = data[:, 8]

# normalisation des entrées
for i in range(8):
    valeurs[:, i] = valeurs[:, i] / np.max(valeurs[:, i])

x_train, x_test, y_train, y_test = train_test_split(valeurs, conso, test_size=0.2, random_state=42)

# différents sous-ensembles d'entrées pour voir les compensations et le minimum nécessaire
essais = [
    ("Toutes les entrées", [0, 1, 2, 3, 4, 5, 6, 7]),
    ("Temps uniquement (Jour, Mois, Année, Heure)", [0, 1, 2, 3]),
    ("Météo uniquement (Vent, Temp, Humidité)", [4, 5, 6, 7]),
    ("Mois + Heure + Température", [1, 3, 6]),
    ("Mois + Heure", [1, 3]),
    ("Heure + Température", [3, 6]),
    ("Mois seul", [1]),
]

for nom, cols in essais:
    mlp = MLPRegressor(hidden_layer_sizes=(32, 16), solver='adam', activation='relu', max_iter=500, random_state=42)
    mlp.fit(x_train[:, cols], y_train)
    print(nom, "-> train :", round(mlp.score(x_train[:, cols], y_train), 3), "| test :", round(mlp.score(x_test[:, cols], y_test), 3))
