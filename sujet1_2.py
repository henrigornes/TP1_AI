import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# chargement des données
data = np.genfromtxt('data.csv', delimiter=',')
valeurs = data[:, 0:2]
classe = data[:, 2]

x_train, x_test, y_train, y_test = train_test_split(valeurs, classe, test_size=0.2, random_state=42)

tailles = [10, 20, 50, 100, 200, 400, 600, 800, 960]
scores_train = []
scores_test = []

# on fait varier le nombre de données d'apprentissage
for n in tailles:
    mlp = MLPClassifier(hidden_layer_sizes=(20, 20), solver='adam', activation='relu', max_iter=10000, random_state=42)
    mlp.fit(x_train[:n], y_train[:n])
    s_train = mlp.score(x_train[:n], y_train[:n])
    s_test = mlp.score(x_test, y_test)
    scores_train.append(s_train)
    scores_test.append(s_test)
    print("n =", n, "-> score train :", round(s_train, 3), "| score test :", round(s_test, 3))

plt.figure()
plt.plot(tailles, scores_train, label="train")
plt.plot(tailles, scores_test, label="test")
plt.xlabel("Nombre de données d'apprentissage")
plt.ylabel("Score")
plt.legend()
plt.show()
