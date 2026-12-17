import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

data = np.genfromtxt('glass_data.csv', delimiter=',')

valeurs = data[:, 0:9]
classe = data[:, 9]

# normalisation simple entre 0 et 1
for i in range(9):
    valeurs[:, i] = valeurs[:, i] / np.max(valeurs[:, i])

scores_train = []
scores_test = []
cm_totale = np.zeros((6, 6))

# boucle sur plusieurs tirages aléatoires
for i in range(20):
    valeurs_train, valeurs_test, classe_train, classe_test = train_test_split(valeurs, classe, test_size=0.33)
    mlp = MLPClassifier(hidden_layer_sizes=(20, 10), solver='lbfgs', alpha=0.5, max_iter=10000)
    mlp.fit(valeurs_train, classe_train)

    scores_train.append(mlp.score(valeurs_train, classe_train))
    scores_test.append(mlp.score(valeurs_test, classe_test))

    pred = mlp.predict(valeurs_test)
    cm_totale = cm_totale + confusion_matrix(classe_test, pred, labels=[0, 1, 2, 3, 4, 5])

print("Score train moyen :", round(np.mean(scores_train), 3))
print("Score test moyen :", round(np.mean(scores_test), 3))

# taux de réussite par classe
print("\nTaux de reconnaissance par classe :")
for c in range(6):
    taux = cm_totale[c, c] / np.sum(cm_totale[c, :])
    print("Classe", c, ":", round(taux * 100, 1), "%")

# affichage de la matrice de confusion cumulée
cm_display = ConfusionMatrixDisplay(cm_totale.astype(int))
cm_display.plot(cmap=plt.cm.Blues)
plt.show()
