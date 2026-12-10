import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# chargement des données fichier csv de 3 colonnes par 1200 lignes
data = np.genfromtxt('data.csv', delimiter=',')
valeurs = data[:, 0:2]  # colonnes 1 et 2
classe = data[:, 2]  # colonne 3
score_train=[]
score_test=[]

for i in range (10):
    x_train, x_test, y_train, y_test = train_test_split(valeurs, classe, test_size=0.2, random_state=42)
    # création du réseau
    mlp = MLPClassifier(hidden_layer_sizes=(20,), solver='adam', activation='relu', max_iter=10000)

    # apprentissage
    mlp.fit(x_train, y_train)
    score_train.append(mlp.score(x_train, y_train))
    score_test.append(mlp.score(x_test, y_test))
    print("score train:",score_train[i])
    print("score test:",score_test[i])

