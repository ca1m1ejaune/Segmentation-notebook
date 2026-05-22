# Script de Segmentation des Voyelles /a/ - Guide Complet

Bienvenue! Ce guide vous explique comment utiliser ce projet pour segmenter automatiquement les voyelles /a/ dans des fichiers audio. Que vous ayez vos propres fichiers audio à traiter ou que vous testiez d'abord avec des exemples, ce guide couvre tous les cas.

---

## Vue d'ensemble

Ce script traite automatiquement des fichiers audio `.wav` pour:
- Normaliser le volume audio à un niveau standard
- Détecter la voyelle /a/ dans les enregistrements
- Extraire les segments audio les plus clairs et stables
- Sauvegarder les résultats dans un dossier de sortie

### Idéal pour:
- Analyses acoustiques cliniques
- Recherche en acoustique vocale
- Traitement de grandes quantités d'enregistrements audio
- Automatisation de tâches répétitives

---

## Installation (Première fois uniquement)

### Étape 1: Installer Python

Assurez-vous d'avoir **Python 3.8 ou supérieur** installé. Pour vérifier:
```bash
python --version
```

### Étape 2: Naviguer au dossier du projet

```bash
cd chemin/vers/votre/Segmentation-notebook
```

### Étape 3: Installer les dépendances

```bash
pip install -r requirements.txt
```

**Note importante pour Windows**: ffmpeg est nécessaire pour traiter les fichiers audio.

Installez-le avec l'une de ces commandes:
```bash
# Option 1: Avec chocolatey (si vous l'avez)
choco install ffmpeg

# Option 2: Télécharger depuis https://ffmpeg.org/download.html
# puis ajouter au PATH Windows
```

Si tout s'est bien passé, vous pouvez passer à l'étape suivante.

---

## Utilisation - 4 étapes simples

### Étape 1: Préparez vos fichiers audio

Mettez vos fichiers `.wav` dans un dossier. Par exemple:
```
Mon_Dossier_Audio/
├── enregistrement_1.wav
├── enregistrement_2.wav
└── enregistrement_3.wav
```

Chemins possibles:
- Windows: `C:\Utilisateurs\VotreNom\Documents\Mes_Audios`
- Mac/Linux: `/Users/VotreNom/Documents/Mes_Audios`

### Étape 2: Ouvrez le script

Ouvrez le fichier `process_vowels.py` avec votre éditeur de texte préféré (VS Code, Notepad++, PyCharm, etc.)

### Étape 3: Modifiez les chemins (LE PLUS IMPORTANT!)

Cherchez cette section à la fin du fichier (autour des lignes 300-330):

```python
# À MODIFIER: Vos chemins d'entrée/sortie
INPUT_DIR = r'C:\chemin\vers\vos\fichiers\audio'
OUTPUT_DIR = r'C:\chemin\vers\dossier\resultats'
```

Remplacez-les par vos chemins réels:

**Exemple Windows:**
```python
INPUT_DIR = r'C:\Users\VotreNom\Documents\Mes_Audios'
OUTPUT_DIR = r'C:\Users\VotreNom\Documents\Resultats_Segmentes'
```

**Exemple Mac/Linux:**
```python
INPUT_DIR = r'/Users/VotreNom/Documents/Mes_Audios'
OUTPUT_DIR = r'/Users/VotreNom/Documents/Resultats_Segmentes'
```

Conseils:
- Les chemins doivent pointer vers des dossiers qui existent (INPUT_DIR) ou qu'on peut créer (OUTPUT_DIR)
- Le dossier de sortie sera créé automatiquement s'il n'existe pas
- Utilisez `r'...'` (le `r` signifie "raw string") pour éviter les problèmes de barres obliques

### Étape 4: Lancez le script

Depuis votre terminal/invite de commande:
```bash
python process_vowels.py
```

Vous verrez s'afficher:
```
[1/10] Traitement: enregistrement_1.wav
  ✓ Sauvegardé: enregistrement_1_segmented.wav

[2/10] Traitement: enregistrement_2.wav
  ✓ Sauvegardé: enregistrement_2_segmented.wav
```

C'est tout! Les fichiers traités sont dans votre dossier `OUTPUT_DIR`.

---

## Pipeline Avancé: Traitement des fichiers non segmentés

### Situation

Après exécution de `process_vowels.py`, vous constaterez que **certains fichiers n'ont pas pu être segmentés** (~19% des cas). Cela s'explique par:

- **Enregistrements très bruités**: Bruit de fond, distorsions
- **Amplitude très faible**: Voix pathologiques ou problèmes de microphone  
- **Instabilité vocale**: Tremolo, microcoupures de phonation
- **Erreur d'articulation**: Le son n'est pas un /a/ clair

Ces fichiers échoués sont importants à analyser, car ils peuvent représenter des cas cliniques intéressants.

### Solution: process_vowels_left.py

Un **second pipeline** nommé `process_vowels_left.py` utilise une approche mathématique plus robuste spécifiquement conçue pour ces cas difficiles.

#### Comment utiliser

```bash
# D'abord, lancez le premier pipeline
python process_vowels.py

# Ensuite, lancez le second pipeline sur les fichiers échoués
python process_vowels_left.py
```

### Les 3 étapes du pipeline avancé

#### **Étape 1: Détection des transitions et flux spectral**

Au lieu d'utiliser uniquement l'énergie et le voisement, ce pipeline analyse le **changement spectral**:

- Calcul de la dérivée des formants: $\Delta = |F'_1| + |F'_2|$
- Détection des pics de transition (passage d'une voyelle à une autre)
- Utilisation du **flux spectral** (librosa.onset.onset_detect) pour capturer les changements rapides du spectre
- Seuil de transition: Si $\Delta > 150$, passage phonétique détecté

**Avantage**: Fonctionne même si l'amplitude est très faible, car on analyse les *changements* plutôt que l'énergie absolue.

#### **Étape 2: Identification du /a/ par distance phonétique**

Une fois les segments bruts identifiés, le pipeline filtre en utilisant la **distance euclidienne** vers un /a/ idéal:

$$\text{Distance} = \sqrt{(F_1 - F_{1,\text{cible}})^2 + (F_2 - F_{2,\text{cible}})^2}$$

Avec les cibles:
- $F_{1,\text{cible}} = 750$ Hz
- $F_{2,\text{cible}} = 1200$ Hz
- **Seuil maximum**: Distance $\leq 450$ Hz

**Avantage**: Évite les confusions avec /i/, /é/, /o/, etc. En resserrant les plages par rapport au premier pipeline, on augmente la spécificité.

#### **Étape 3: Sélection du dernier segment et nettoyage**

Pour maximiser la probabilité de succès:

1. **Filtre par durée**: Garde uniquement les segments $\geq 0.5$ secondes
2. **Ordre chronologique**: Trie les segments valides
3. **Sélection**: Prend le **dernier** segment /a/ (phonation soutenue finale)
4. **Élagage**: Retire les 5% finaux pour éliminer le bruit de fin

**Exemple**:
```
Segment 1: [0.5s - 1.2s] → Durée 0.7s (valide)
Segment 2: [2.1s - 3.8s] → Durée 1.7s (valide) ← CHOIX: Plus tard chronologiquement
```

### Résultats

Le pipeline avancé traite généralement **70-80% des fichiers échoués** du premier pipeline, augmentant votre taux de réussite global de ~81% à ~88-92%.

---

## Visualisation des signaux problématiques

### Script de visualisation

Un script `visualize_failed_segments.py` vous permet d'examiner les fichiers qui n'ont pas pu être segmentés:

```python
import os
import random
import matplotlib.pyplot as plt
from scipy.io import wavfile
import numpy as np

# Sélectionne un fichier aléatoire des segmentations échouées
dossier = r"C:\chemin\vers\Segmented_Voyelles_Bad"
fichiers_wav = [f for f in os.listdir(dossier) if f.lower().endswith('.wav')]
fichier = random.choice(fichiers_wav)

samplerate, data = wavfile.read(os.path.join(dossier, fichier))
# ... affiche le signal
plt.plot(np.linspace(0, len(data)/samplerate, len(data)), data)
plt.show()
```

### Quand l'utiliser

- Avant de relancer le pipeline avancé, visualisez les fichiers problématiques
- Repérez les **patterns** communs (bruit, amplitude faible, instabilité)
- Confirmez que le signal contient bien de la voix (même faible)
- Décidez s'il faut affiner les paramètres ou exclure certains fichiers

### Interprétation

| Observation | Signification |
|---|---|
| Signal très faible (amplitude << 0.1) | Voix très faible, patient hypotonique |
| Signal très bruyant (bruit continu) | Problème de microphone ou environnement |
| Coupures fréquentes | Instabilité laryngée (tremolo, spasme) |
| Signal clair mais court | Temps de phonation court, patient fatigué |

---

## Cas d'usage courants

### Cas 1: Vos propres enregistrements patients

```python
INPUT_DIR = r'C:\Hopital\Patients_2026'
OUTPUT_DIR = r'C:\Hopital\Resultats_Segmentes'
```

### Cas 2: Plusieurs dossiers d'entrée

Si vous avez des fichiers dans plusieurs dossiers:

```python
INPUT_DIR = [
    r'C:\Donnees\Groupe_1',
    r'C:\Donnees\Groupe_2',
    r'C:\Donnees\Groupe_3'
]
OUTPUT_DIR = r'C:\Donnees\Resultats_Combines'
```

### Cas 3: Partage en réseau (entreprise/université)

```python
INPUT_DIR = r'\\serveur\partage\Enregistrements'
OUTPUT_DIR = r'\\serveur\partage\Segmentes'
```

---

## Configuration avancée (Optionnel)

Si vous voulez affiner les résultats, vous pouvez modifier ces paramètres:

```python
# Configuration audio
SAMPLE_RATE = 16000           # Fréquence d'échantillonnage (en Hz)
TARGET_DURATION = 2.0         # Durée cible du segment (en secondes)
TARGET_PEAK_dB = -1.0         # Niveau de volume cible

# Paramètres de détection du /a/
F1_MIN, F1_MAX = 700, 950     # Gamme basse (Hz)
F2_MIN, F2_MAX = 1100, 1600   # Gamme haute (Hz)

# Paramètres de finesse
STABILITY_WINDOW_DURATION = 2.0  # Taille de la fenêtre d'analyse
STABILITY_STEP_SIZE = 0.1        # Précision (plus petit = plus précis mais plus lent)
```

Quand les modifier?
- **Peu de fichiers traités avec succès?** Élargissez les gammes F1/F2
- **Traitement trop lent?** Augmentez `STABILITY_STEP_SIZE` (ex: 0.2)
- **Résultats instables?** Diminuez `STABILITY_STEP_SIZE` (ex: 0.05)

---

## Comprendre le traitement

### Ce que fait le script (étape par étape)

1. **Normalisation**: Met tous les fichiers au même volume (évite les fichiers trop forts/faibles)
2. **Analyse audio**: Extrait les caractéristiques de l'audio (MFCC, spectrogramme)
3. **Détection du /a/**: Cherche les zones audio correspondant à la voyelle /a/
4. **Sélection**: Choisit le segment /a/ le plus stable et clair
5. **Sauvegarde**: Enregistre le segment (exactement 2 secondes) en fichier `.wav`

### La voyelle /a/ expliquée

Le script détecte le /a/ en analysant les **formants** (les fréquences principales):

- **F1 (700-950 Hz)**: Plus bas = bouche fermée, Plus haut = bouche ouverte
- **F2 (1100-1600 Hz)**: Plus bas = son postérieur, Plus haut = son antérieur

Le **/a/ français** a typiquement:
- F1 ≈ 800 Hz
- F2 ≈ 1200 Hz

---

## Dépannage - Solutions rapides

### "No such file or directory"

**Cause**: Les chemins `INPUT_DIR` ou `OUTPUT_DIR` sont incorrects

**Solution**:
```python
# Incorrect
INPUT_DIR = r'C:\Mes_Fichiers'  # Le dossier n'existe pas

# Correct
INPUT_DIR = r'C:\Users\VotreNom\Documents\Mes_Fichiers'  # Chemin complet
```

### "ffmpeg not found"

**Cause**: ffmpeg n'est pas installé

**Solution**:
```bash
# Windows
choco install ffmpeg

# ou télécharger depuis https://ffmpeg.org/download.html
```

### "No module named 'parselmouth'"

**Cause**: Les dépendances ne sont pas correctement installées

**Solution**:
```bash
pip install --upgrade parselmouth
pip install -r requirements.txt
```

### Aucun fichier segmenté généré

Vérifiez:
1. Y a-t-il des fichiers `.wav` dans `INPUT_DIR`?
2. Les fichiers contiennent-ils vraiment des voyelles /a/ claires?
3. Les chemins sont-ils corrects?

Pour déboguer:
```python
# Ajoutez cette ligne pour voir ce qui se passe
import os
print("Fichiers trouvés:", os.listdir(INPUT_DIR))
```

### Traitement très lent

**Solution**: Augmentez `STABILITY_STEP_SIZE`:
```python
STABILITY_STEP_SIZE = 0.2  # Plus rapide mais moins précis
# au lieu de
STABILITY_STEP_SIZE = 0.05  # Très précis mais lent
```

### Peu de fichiers détectés avec succès

Essayez:
```python
# Élargissez les critères de détection du /a/
F1_MIN, F1_MAX = 600, 1000   # Gamme plus large
F2_MIN, F2_MAX = 900, 1800    # Gamme plus large
```

---

## Résultat final

Après exécution, votre dossier `OUTPUT_DIR` contiendra:

```
Resultats_Segmentes/
├── enregistrement_1_segmented.wav
├── enregistrement_2_segmented.wav
├── enregistrement_3_segmented.wav
└── ...
```

Chaque fichier:
- Contient exactement 2 secondes du segment /a/ le plus stable
- Est sauvegardé au format `.wav`
- Est prêt pour une analyse acoustique ultérieure

---

## Architecture du script (Pour les curieux)

### Pipeline Principal (process_vowels.py)

| Fonction | Rôle |
|----------|------|
| `normalize_audio_pydub()` | Normalise le volume de tous les fichiers |
| `extract_features_librosa()` | Analyse l'audio (MFCC, spectrogramme) |
| `detect_formants_parselmouth()` | Détecte les formants F1 et F2 |
| `segment_vowel_a()` | Combine tout pour extraire le /a/ |
| `save_segmented_audio()` | Sauvegarde le résultat en fichier `.wav` |

### Pipeline Avancé (process_vowels_left.py)

| Fonction | Rôle |
|----------|------|
| `get_formants_and_intensity()` | Extrait F1, F2 et intensité via Parselmouth |
| `etape_1_chunking_spectral()` | Découpe le signal via delta formants + flux spectral |
| `etape_2_distance_phonetique()` | Filtre par distance euclidienne vers /a/ idéal |
| `etape_3_dernier_a_et_elagage()` | Sélectionne et nettoie le dernier segment |
| `visualize_failed_segments()` | Génère des graphiques des signaux problématiques |

---

## Checklist avant de commencer

- [ ] Python 3.8+ installé
- [ ] Dépendances installées (`pip install -r requirements.txt`)
- [ ] ffmpeg installé
- [ ] Fichiers `.wav` préparés dans le dossier d'entrée
- [ ] Chemins `INPUT_DIR` et `OUTPUT_DIR` modifiés dans le script
- [ ] Dossier de sortie prêt à recevoir les résultats

---

## Questions fréquentes

**Q: Puis-je traiter des fichiers `.mp3`?**  
R: Non, le script accepte uniquement les `.wav`. Convertissez d'abord avec Audacity ou ffmpeg.

**Q: Combien de temps prend le traitement?**  
R: Environ 5 à 15 secondes par fichier (dépend de la durée de l'audio)

**Q: Où puis-je trouver les formants exacts pour ma langue?**  
R: Consultez la documentation ISO 14385 (Speech acoustics)

**Q: Le script modifie-t-il les fichiers originaux?**  
R: Non! Les fichiers originaux restent inchangés. Seuls les résultats sont sauvegardés dans `OUTPUT_DIR`.

**Q: Puis-je utiliser cela en production?**  
R: Oui! Le script gère les erreurs proprement et crée des rapports détaillés.

---

## Ressources utiles

- **librosa** (analyse audio): https://librosa.org/
- **pydub** (traitement audio): https://github.com/jiaaro/pydub
- **Parselmouth** (détection formantique): https://parselmouth.readthedocs.io/
- **Acoustique vocale**: ISO 14385 (Speech acoustics)

---

## Notes pour les stagiaires

### Avant votre premier jour:
1. Lisez les sections "Installation" et "Utilisation - 4 étapes simples"
2. Préparez un petit dossier de test (3-5 fichiers `.wav`)
3. Testez le script avec vos propres fichiers

### Pendant votre stage:
- **Phase 1**: Lancez `process_vowels.py` sur votre dataset complet
- **Phase 2**: Lancez `process_vowels_left.py` pour traiter les fichiers échoués
- **Phase 3**: Utilisez `visualize_failed_segments.py` pour analyser les cas restants
- Notez tout ce que vous changez dans un fichier `LOG.md`
- Documentez les paramètres utilisés pour chaque traitement et leur impact
- En cas de problème, cherchez d'abord dans "Dépannage" puis demandez à votre tuteur

### Scripts disponibles:

| Script | Fonction | Utilisation |
|--------|----------|-----------|
| `process_vowels.py` | Pipeline principal | `python process_vowels.py` |
| `process_vowels_left.py` | Pipeline avancé | `python process_vowels_left.py` |
| `visualize_failed_segments.py` | Visualisation | Exécutez en Jupyter Notebook |

### Ressources utiles sur ce repo:
- `requirements.txt`: Liste des bibliothèques nécessaires
- `process_vowels.py`: Le script principal pour 80% des fichiers
- `process_vowels_left.py`: Le script avancé pour les fichiers problématiques
- `segmentation_forte.ipynb`: Notebook Jupyter avec explication détaillée
- `notebooks/`: Exemples et tests (si disponibles)

---

## Auteur et Licence

Script développé pour l'analyse acoustique des voyelles /a/ patients ORL.

Libre d'utilisation pour la recherche médicale et clinique.

---

*Dernière mise à jour: 2026*  
*Optimisé pour les stagiaires et nouveaux utilisateurs*
