import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# chargement des données
data = np.genfromtxt('data.csv', delimiter=',')
valeurs = data[:, 0:2]
classe = data[:, 2]

x_train, x_test, y_train, y_test = train_test_split(valeurs, classe, test_size=0.2, random_state=42)

# test de différentes tailles de couches, solveurs et activations
for taille in [(1,), (5,), (20,), (20, 20), (50,)]:
    mlp = MLPClassifier(hidden_layer_sizes=taille, solver='lbfgs', activation='relu', max_iter=10000, random_state=42)
    mlp.fit(x_train, y_train)
    print("Taille :", taille, "| train :", round(mlp.score(x_train, y_train), 3), "| test :", round(mlp.score(x_test, y_test), 3))

print("---")
for solver in ['lbfgs', 'adam', 'sgd']:
    mlp = MLPClassifier(hidden_layer_sizes=(20, 20), solver=solver, activation='relu', max_iter=10000, random_state=42)
    mlp.fit(x_train, y_train)
    print("Solver :", solver, "| train :", round(mlp.score(x_train, y_train), 3), "| test :", round(mlp.score(x_test, y_test), 3))

print("---")
for act in ['relu', 'tanh', 'logistic']:
    mlp = MLPClassifier(hidden_layer_sizes=(20, 20), solver='adam', activation=act, max_iter=10000, random_state=42)
    mlp.fit(x_train, y_train)
    print("Activation :", act, "| train :", round(mlp.score(x_train, y_train), 3), "| test :", round(mlp.score(x_test, y_test), 3))
