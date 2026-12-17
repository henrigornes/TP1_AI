import numpy as np
from sklearn.neural_network import MLPClassifier

data = np.genfromtxt('glass_data.csv', delimiter=',')

valeurs = data[:, 0:9]  # colonnes 1 à 9
classe = data[:, 9]  # type de verre

# test de plusieurs tailles de couches et solveurs
for taille in [(1,), (10,), (30,), (30, 15)]:
    mlp = MLPClassifier(hidden_layer_sizes=taille, solver='lbfgs', max_iter=10000, random_state=42)
    mlp.fit(valeurs, classe)
    print("lbfgs, taille", taille, "-> Score train :", round(mlp.score(valeurs, classe), 3))

for act in ['relu', 'tanh', 'logistic']:
    mlp = MLPClassifier(hidden_layer_sizes=(30, 15), solver='adam', activation=act, max_iter=10000, random_state=42)
    mlp.fit(valeurs, classe)
    print("adam,", act, "-> Score train :", round(mlp.score(valeurs, classe), 3))
