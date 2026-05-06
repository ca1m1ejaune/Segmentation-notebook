"""
Fichier de configuration pour le script de traitement des voyelles /a/
Configuration file for vowel /a/ processing script

Personnalisez les paramètres ci-dessous selon vos besoins.
Customize the parameters below according to your needs.
"""

# ========================== CHEMINS D'ACCÈS ==========================
# PATHS

# Répertoire contenant les voyelles filtrées 01
INPUT_DIR_01 = r'C:\Users\callu\ORL_Foch_SFE\Filtered_Voyelles_01'

# Répertoire contenant les voyelles filtrées 02 (avec sous-répertoires)
INPUT_DIR_02 = r'C:\Users\callu\ORL_Foch_SFE\Filtered_Voyelles_02'

# Répertoire de sortie pour les voyelles segmentées
OUTPUT_DIR = r'C:\Users\callu\ORL_Foch_SFE\Segmented_Voyelles_02'

# ========================== PARAMÈTRES AUDIO ==========================
# AUDIO PARAMETERS

# Fréquence d'échantillonnage cible (Hz)
# Target sampling rate (Hz)
SAMPLE_RATE = 16000

# Durée cible de chaque segment (secondes)
# Target duration for each segment (seconds)
TARGET_DURATION = 2.0

# Niveau de crête cible pour la normalisation (dB)
# Target peak level for normalization (dB)
# Recommandé: -1.0 dB (évite les clippings)
TARGET_PEAK_dB = -1.0

# ========================== DÉTECTION DU /a/ ==========================
# VOWEL /a/ DETECTION

# Gamme de fréquence pour F1 (Premier formant) en Hz
# Typiquement ~800 Hz pour /a/
# Frequency range for F1 (First formant) in Hz
# Typically ~800 Hz for /a/
F1_MIN = 700
F1_MAX = 950

# Gamme de fréquence pour F2 (Deuxième formant) en Hz
# Typiquement ~1200 Hz pour /a/
# Frequency range for F2 (Second formant) in Hz
# Typically ~1200 Hz for /a/
F2_MIN = 1100
F2_MAX = 1600

# ========================== PARAMÈTRES DE STABILITÉ ==========================
# STABILITY PARAMETERS

# Durée de la fenêtre d'analyse des formants (secondes)
# Duration of the formant analysis window (seconds)
STABILITY_WINDOW_DURATION = 2.0

# Pas de glissement de la fenêtre d'analyse (secondes)
# Pas plus petit = analyse plus fine mais plus lente
# Smaller step = finer analysis but slower processing
STABILITY_STEP_SIZE = 0.1

# ========================== OPTIONS DE VERBOSITÉ ==========================
# VERBOSITY OPTIONS

# Afficher les messages de diagnostic détaillés
# Display detailed diagnostic messages
VERBOSE = True

# Afficher les statistiques formantiques pour chaque fichier
# Display formant statistics for each file
SHOW_FORMANT_STATS = False

# ========================== NOTES ==========================
# NOTES

# Pour les voix pathologiques ou faibles:
# For pathological or weak voices:
# - Réduire F1_MIN (ex: 600) pour capturer les /a/ plus fermés
# - Augmenter F1_MAX (ex: 1050) pour capturer les /a/ plus ouverts
# - Réduire STABILITY_STEP_SIZE pour une meilleure résolution temporelle

# Pour les fichiers avec beaucoup de bruit:
# For files with lots of noise:
# - Augmenter F1_MAX et F2_MAX de ~100-200 Hz
# - Augmenter STABILITY_WINDOW_DURATION pour plus de stabilité
# - Vérifier la qualité des fichiers d'entrée
