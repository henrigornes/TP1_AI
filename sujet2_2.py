import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

data = np.genfromtxt('glass_data.csv', delimiter=',')

valeurs = data[:, 0:9]
classe = data[:, 9]

mlp = MLPClassifier(hidden_layer_sizes=(30, 15), solver='lbfgs', max_iter=10000, random_state=42)
mlp.fit(valeurs, classe)

print("Score train :", mlp.score(valeurs, classe))

pred = mlp.predict(valeurs)  # on calcule des classes sur toutes les entrées
cm = confusion_matrix(classe, pred)  # construction de la matrice de confusion

# affichage de la matrice de confusion
cm_display = ConfusionMatrixDisplay(cm)
cm_display.plot(cmap=plt.cm.Blues)
plt.show()
