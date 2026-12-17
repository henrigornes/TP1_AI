import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split

data = np.genfromtxt('conso_campus_aix.csv', delimiter=',')

valeurs = data[:, 0:8]
conso = data[:, 8]

# normalisation des entrées entre 0 et 1
for i in range(8):
    valeurs[:, i] = valeurs[:, i] / np.max(valeurs[:, i])

x_train, x_test, y_train, y_test = train_test_split(valeurs, conso, test_size=0.2, random_state=42)

# création et apprentissage du réseau
mlp = MLPRegressor(hidden_layer_sizes=(32, 16), solver='adam', activation='relu', max_iter=500, random_state=42)
mlp.fit(x_train, y_train)

print("Score train :", mlp.score(x_train, y_train))
print("Score test :", mlp.score(x_test, y_test))

# comparaison prédiction / réalité sur les 150 premiers points de test
pred = mlp.predict(x_test)
plt.figure()
plt.plot(y_test[:150], label="Conso réelle")
plt.plot(pred[:150], label="Conso prédite")
plt.legend()
plt.title("Prédiction de la consommation")
plt.show()
