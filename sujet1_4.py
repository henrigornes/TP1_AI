import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# chargement des données
data = np.genfromtxt('data.csv', delimiter=',')
valeurs = data[:, 0:2]
classe = data[:, 2]

x_train, x_test, y_train, y_test = train_test_split(valeurs, classe, test_size=0.2, random_state=42)

# apprentissage
mlp = MLPClassifier(hidden_layer_sizes=(20, 20), solver='adam', activation='relu', max_iter=10000, random_state=42)
mlp.fit(x_train, y_train)

print("Score train :", mlp.score(x_train, y_train))
print("Score test :", mlp.score(x_test, y_test))

# carte de contours
range_xy = np.arange(-0.1, 1.1, 0.05)  # bornes min/max en x et y du graphique

image = []  # échantillonnage de la couleur de fond
for x in range_xy:
    for y in range_xy:
        image.append([x, y])

# utilisation du réseau entrainé sur chaque coordonnée de l'image de fond
out = mlp.predict_proba(np.asarray(image))
Z = out[:, 1]  # on récupère les valeurs pour construire l'image de fond
Z = Z.reshape((len(range_xy), len(range_xy))).T  # mise en forme des valeurs du fond

plt.figure()
plt.contourf(range_xy, range_xy, Z, cmap=plt.cm.bwr, alpha=.6)
plt.scatter(valeurs[:, 0], valeurs[:, 1], c=classe, cmap=plt.cm.bwr, edgecolors='black')
plt.gca().set_aspect('equal', adjustable='box')
plt.show()
