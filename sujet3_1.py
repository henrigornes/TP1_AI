import numpy as np
import matplotlib.pyplot as plt

data = np.genfromtxt('conso_campus_aix.csv', delimiter=',')

valeurs = data[:, 0:8]  # colonnes 1 à 8
conso = data[:, 8]  # conso

mois = np.asarray(["jan", "fév", "mars", "avr", "mai", "juin", "juil", "août", "sept", "oct", "nov", "déc"])

# on récupère les index des débuts de mois
index_debut_de_mois = np.where((valeurs[:, 0] == 1) & (valeurs[:, 3] == 0))[0]

# affichage de la consommation
plt.figure()
ax = plt.gca()
ax.set_xticks(index_debut_de_mois)  # un tick pour chaque début de mois
ax.set_xticklabels(mois[valeurs[:, 1][index_debut_de_mois].astype(int) - 1], rotation=45)
ax.plot(conso)
plt.title("Consommation électrique du campus")
plt.ylabel("Consommation")

# affichage de la température (colonne 6)
plt.figure()
ax2 = plt.gca()
ax2.set_xticks(index_debut_de_mois)
ax2.set_xticklabels(mois[valeurs[:, 1][index_debut_de_mois].astype(int) - 1], rotation=45)
ax2.plot(valeurs[:, 6])
plt.title("Température sur l'année")
plt.ylabel("Température (°C)")

plt.show()
