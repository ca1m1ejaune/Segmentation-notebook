import os
import random
import matplotlib.pyplot as plt
from scipy.io import wavfile
import numpy as np

# 1. Définition du chemin du dossier
dossier_audio = r"C:\Users\AdminIA\Desktop\orl_ia_foch\Segmented_Voyelles_Bad"

# 2. Récupération de tous les fichiers .wav du dossier
fichiers_wav = [f for f in os.listdir(dossier_audio) if f.lower().endswith('.wav')]

if not fichiers_wav:
    print(f"Aucun fichier .wav trouvé dans le dossier : {dossier_audio}")
else:
    # 3. Sélection d'un fichier au hasard
    fichier_aleatoire = random.choice(fichiers_wav)
    chemin_complet = os.path.join(dossier_audio, fichier_aleatoire)
    
    # 4. Lecture du fichier audio
    # samplerate = fréquence d'échantillonnage (ex: 44100 Hz)
    # data = les valeurs d'amplitude du signal
    samplerate, data = wavfile.read(chemin_complet)
    
    # Si le fichier est en stéréo, on ne garde qu'un seul canal pour l'affichage
    if len(data.shape) > 1:
        data = data[:, 0]
        
    # 5. Calcul du temps pour l'axe des abscisses
    # On divise l'indice de chaque échantillon par la fréquence d'échantillonnage
    duree = len(data) / samplerate
    temps = np.linspace(0, duree, num=len(data))
    
    # 6. Création du graphique Matplotlib
    plt.figure(figsize=(10, 4))
    plt.plot(temps, data, color='blue', alpha=0.7)
    
    # Configuration des axes et du titre
    plt.title(f"signal ({fichier_aleatoire})", fontsize=12)
    plt.xlabel("Temps (secondes)", fontsize=10)
    plt.ylabel("Amplitude", fontsize=10)
    
    # Optimisation de l'affichage et grille
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # Affichage du graphique
    plt.show()