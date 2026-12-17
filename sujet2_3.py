import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

data = np.genfromtxt('glass_data.csv', delimiter=',')

valeurs = data[:, 0:9]
classe = data[:, 9]

# séparation jeu d'apprentissage et jeu de test
valeurs_train, valeurs_test, classe_train, classe_test = train_test_split(valeurs, classe, test_size=0.33, random_state=42)

# essai avec (30, 15) : on observe l'écart entre train et test (sur-apprentissage)
mlp = MLPClassifier(hidden_layer_sizes=(30, 15), solver='lbfgs', max_iter=10000, random_state=42)
mlp.fit(valeurs_train, classe_train)

print("Avec (30, 15), lbfgs :")
print("Score train :", mlp.score(valeurs_train, classe_train))
print("Score test :", mlp.score(valeurs_test, classe_test))

# réajustement des hyperparamètres (normalisation + couche adaptée) pour améliorer le score test
valeurs_norm = np.copy(valeurs)
for i in range(9):
    valeurs_norm[:, i] = valeurs_norm[:, i] / np.max(valeurs_norm[:, i])

valeurs_train, valeurs_test, classe_train, classe_test = train_test_split(valeurs_norm, classe, test_size=0.33, random_state=42)

mlp = MLPClassifier(hidden_layer_sizes=(20, 10), solver='lbfgs', alpha=0.5, max_iter=10000, random_state=42)
mlp.fit(valeurs_train, classe_train)

print("\nAprès normalisation et alpha=0.5 :")
print("Score train :", mlp.score(valeurs_train, classe_train))
print("Score test :", mlp.score(valeurs_test, classe_test))

# matrice de confusion sur le jeu de test
pred = mlp.predict(valeurs_test)
cm = confusion_matrix(classe_test, pred)
cm_display = ConfusionMatrixDisplay(cm)
cm_display.plot(cmap=plt.cm.Blues)
plt.show()
