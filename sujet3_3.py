import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split

data = np.genfromtxt('conso_campus_aix.csv', delimiter=',')

valeurs = data[:, 0:8]
conso = data[:, 8]

# normalisation des entrées
for i in range(8):
    valeurs[:, i] = valeurs[:, i] / np.max(valeurs[:, i])

noms = ["Jour", "Mois", "Année", "Heure", "Vitesse vent", "Orientation vent", "Température", "Humidité"]

x_train, x_test, y_train, y_test = train_test_split(valeurs, conso, test_size=0.2, random_state=42)

mlp = MLPRegressor(hidden_layer_sizes=(32, 16), solver='adam', activation='relu', max_iter=500, random_state=42)
mlp.fit(x_train, y_train)

score_base = mlp.score(x_test, y_test)
print("Score test de base :", round(score_base, 3))
print("---")

# permutation aléatoire de chaque colonne une par une pour mesurer son impact
for i in range(8):
    valeurs_2 = np.copy(x_test)
    valeurs_2[:, i] = np.random.permutation(valeurs_2[:, i])
    score_perm = mlp.score(valeurs_2, y_test)
    print(noms[i], "-> score :", round(score_perm, 3), "| baisse :", round(score_base - score_perm, 3))
