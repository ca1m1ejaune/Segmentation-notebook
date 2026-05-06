# Script de Traitement des Voyelles /a/ - Mode d'emploi

## Vue d'ensemble

Ce script traite automatiquement des fichiers audio .wav pour segmenter et normaliser la voyelle /a/.

### Caractéristiques principales:
- ✓ **Normalisation**: Utilise pydub pour normaliser le niveau de crête à -1.0 dB
- ✓ **Extraction de caractéristiques**: Analyse spectrale avec librosa (MFCC, spectrogramme)
- ✓ **Détection du phonème /a/**: Basée sur les fréquences formantiques (F1 ≈ 800 Hz, F2 ≈ 1200 Hz)
- ✓ **Segmentation**: Extraction des segments /a/ les plus stables
- ✓ **Gestion des répertoires**: Traitement récursif des sous-répertoires
- ✓ **Gestion d'erreurs**: Rapports détaillés sur les fichiers non traités

---

## Installation

### Prérequis
- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)

### Étapes d'installation

1. **Naviguer vers le répertoire du projet**:
```bash
cd C:\Users\callu\ORL_Foch_SFE
```

2. **Installer les dépendances**:
```bash
pip install -r requirements.txt
```

**Note importante pour Windows**: pydub nécessite ffmpeg:
```bash
# Option 1: Avec chocolatey (si installé)
choco install ffmpeg

# Option 2: Télécharger depuis https://ffmpeg.org/download.html
# et ajouter au PATH
```

---

## Utilisation

### Exécution basique

```bash
python process_vowels.py
```

### Personnalisation des chemins

Éditez les variables de configuration à la fin du script:

```python
INPUT_DIR_01 = r'C:\chemin\vers\Filtered_Voyelles_01'
INPUT_DIR_02 = r'C:\chemin\vers\Filtered_Voyelles_02'
OUTPUT_DIR = r'C:\chemin\vers\Segmented_Voyelles_02'
```

### Modification des paramètres de traitement

Les constantes suivantes peuvent être ajustées:

```python
# Configuration audio
SAMPLE_RATE = 16000  # Fréquence d'échantillonnage
TARGET_DURATION = 2.0  # Durée cible en secondes
TARGET_PEAK_dB = -1.0  # Niveau de crête cible

# Paramètres de détection du /a/
F1_MIN, F1_MAX = 700, 950  # Gamme F1 en Hz
F2_MIN, F2_MAX = 1100, 1600  # Gamme F2 en Hz

# Paramètres de stabilité
STABILITY_WINDOW_DURATION = 2.0  # Fenêtre d'analyse
STABILITY_STEP_SIZE = 0.1  # Pas de glissement
```

---

## Architecture du script

### Modules principaux

1. **Normalisation** (`normalize_audio_pydub`)
   - Utilise pydub pour normaliser les fichiers .wav
   - Cible un niveau de crête de -1.0 dB
   - Gère différents formats audio

2. **Extraction de caractéristiques** (`extract_features_librosa`)
   - Calcule les coefficients MFCC (13 coefficients)
   - Génère le spectrogramme Mel
   - Évalue l'énergie du signal

3. **Détection formantique** (`detect_formants_parselmouth`)
   - Utilise l'algorithme de Burg via Parselmouth
   - Détecte les formants F1 et F2
   - Filtre selon les critères du /a/ (F1: 700-950 Hz, F2: 1100-1600 Hz)
   - Mesure la stabilité par la variance des formants

4. **Segmentation** (`segment_vowel_a`)
   - Combine toutes les étapes précédentes
   - Extrait le segment /a/ le plus stable
   - Redimensionne à exactement 2 secondes

5. **Sauvegarde** (`save_segmented_audio`)
   - Sauvegarde les segments segmentés en .wav
   - Crée les répertoires de sortie automatiquement

---

## Logique de seuillage pour la détection du /a/

### Critères formantiques

La voyelle /a/ est identifiée par:
- **F1 (Premier formant)**: 700-950 Hz (typiquement ~800 Hz)
  - Plus bas = voyelle plus fermée
  - Plus haut = voyelle plus ouverte
  
- **F2 (Deuxième formant)**: 1100-1600 Hz (typiquement ~1200 Hz)
  - Plus bas = articulation postérieure
  - Plus haut = articulation antérieure

### Mesure de stabilité

La variance combinée (var(F1) + var(F2)) mesure la stabilité:
- **Variance faible** (< quelques milliers): Voyelle stable et bien articulée
- **Variance élevée**: Voyelle instable ou en transition

Le script sélectionne automatiquement la fenêtre temporelle avec la variance la plus faible, garantissant l'extraction d'une voyelle /a/ claire et stable.

---

## Gestion des erreurs

Le script gère automatiquement:
- ✓ Répertoires manquants → création automatique
- ✓ Fichiers corrompus → signalage et saut
- ✓ Pas de /a/ détecté → rapport détaillé
- ✓ Erreurs de normalisation → gestion gracieuse
- ✓ Chemins longs/spéciaux → support complet

### Messages de sortie

```
[1/100] Traitement: patient_001.wav
  ✓ Sauvegardé: patient_001_segmented.wav
```

```
[2/100] Traitement: patient_002.wav
  ⚠ Aucun /a/ détecté dans patient_002.wav
```

---

## Structure de sortie

Les fichiers traités sont sauvegardés dans:
```
Segmented_Voyelles_02/
├── patient_001_segmented.wav
├── patient_002_segmented.wav
└── ...
```

Chaque fichier contient exactement 2 secondes (32,000 échantillons à 16 kHz) du segment /a/ le plus stable de l'audio source.

---

## Dépannage

### Erreur: "ffmpeg not found"
**Solution**: Installer ffmpeg:
```bash
pip install pydub
# Puis installer ffmpeg séparément
choco install ffmpeg  # ou télécharger depuis ffmpeg.org
```

### Erreur: "No module named 'parselmouth'"
**Solution**: Réinstaller les dépendances:
```bash
pip install --upgrade parselmouth
```

### Aucun fichier traité
**Causes possibles**:
- Les chemins d'entrée sont incorrects → vérifier les emplacements
- Les fichiers ne contiennent pas de /a/ → analyser les fichiers audio
- FFmpeg manquant → installer ffmpeg

### Fichiers avec peu de /a/ détectés
Le script dépend de la qualité des enregistrements. Pour les voix pathologiques:
1. Réduire `F1_MIN` ou augmenter `F1_MAX`
2. Diminuer `STABILITY_STEP_SIZE` pour une analyse plus fine
3. Réduire le seuil de variance minimal

---

## Performance

Temps de traitement approximatif:
- Par fichier: ~5-15 secondes (dépend de la durée de l'audio)
- Pour 100 fichiers: ~8-25 minutes
- Utilisation mémoire: ~500 MB (modeste)

---

## Références

- **librosa**: https://librosa.org/
- **pydub**: https://github.com/jiaaro/pydub
- **Parselmouth**: https://parselmouth.readthedocs.io/
- **Formants du français**: ISO 14385 (Speech acoustics)

---

## Auteur

Script développé pour l'analyse acoustique des voyelles /a/ patients ORL.

## Licence

Libre d'utilisation pour la recherche médicale et clinique.
