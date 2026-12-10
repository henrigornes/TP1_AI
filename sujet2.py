import numpy as np
from sklearn.neural_network import MLPClassifier

data = np.genfromtxt('glass_data.csv', delimiter=',')

valeurs = data[:, 0:9]  # colonnes 1 à 8
classe = data[:, 9]  # type de verre

mlp = MLPClassifier(hidden_layer_sizes=(1,), solver='lbfgs', max_iter=10000)
mlp.fit(valeurs, classe)  # apprentissage

# score sur l'apprentissage
print("Score train :", mlp.score(valeurs, classe))
