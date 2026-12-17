import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# chargement des données
data = np.genfromtxt('data.csv', delimiter=',')
valeurs = data[:, 0:2]
classe = data[:, 2]

x_train, x_test, y_train, y_test = train_test_split(valeurs, classe, test_size=0.2, random_state=42)

# création et apprentissage du réseau
mlp = MLPClassifier(hidden_layer_sizes=(20, 20), solver='adam', activation='relu', max_iter=10000, random_state=42)
mlp.fit(x_train, y_train)

print("Score train :", mlp.score(x_train, y_train))
print("Score test :", mlp.score(x_test, y_test))

# prédiction sur le jeu de test
pred_test = mlp.predict(x_test)

# affichage des vraies classes du jeu de test
plt.figure()
plt.scatter(x_test[:, 0], x_test[:, 1], c=y_test, cmap=plt.cm.bwr, edgecolors='black')
plt.gca().set_aspect('equal', adjustable='box')
plt.title("Jeu de test : vraies classes")

# affichage des classes prédites
plt.figure()
plt.scatter(x_test[:, 0], x_test[:, 1], c=pred_test, cmap=plt.cm.bwr, edgecolors='black')
plt.gca().set_aspect('equal', adjustable='box')
plt.title("Jeu de test : classes prédites")
plt.show()
