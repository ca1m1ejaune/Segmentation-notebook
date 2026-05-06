"""
Script de traitement des fichiers audio pour la segmentation des voyelles /a/
Process audio files for vowel /a/ segmentation

Étapes:
1. Normalisation: Utiliser pydub pour normaliser chaque fichier audio à un niveau de crête cible (-1.0 dB)
2. Extraction des caractéristiques: Utiliser librosa pour analyser l'audio normalisé
3. Détection du phonème: Détecter la voyelle /a/ en fonction des fréquences formantiques
   (F1 ≈ 800 Hz, F2 ≈ 1200 Hz)
4. Segmentation: Extraire les segments temporels où le son /a/ est détecté
5. Sortie: Sauvegarder chaque segment détecté dans un dossier 'exports', 
   étiqueté avec le nom de fichier d'origine et un timestamp
"""

import os
import sys
import warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import librosa
import soundfile as sf
from pydub import AudioSegment
import parselmouth

# Suppression des avertissements pour les segments non-vocalisés
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ========================== CONSTANTES ==========================

# Configuration audio
SAMPLE_RATE = 16000
TARGET_DURATION = 2.0  # Durée cible en secondes
TARGET_SAMPLES = int(SAMPLE_RATE * TARGET_DURATION)

# Paramètres de normalisation
TARGET_PEAK_dB = -1.0  # Niveau de crête cible en dB

# Paramètres de détection des formants pour le /a/
# Les valeurs typiques pour /a/ sont: F1 ≈ 800 Hz, F2 ≈ 1200 Hz
F1_MIN, F1_MAX = 700, 950
F2_MIN, F2_MAX = 1100, 1600

# Paramètres de stabilité
STABILITY_WINDOW_DURATION = 2.0  # Fenêtre d'analyse en secondes
STABILITY_STEP_SIZE = 0.1  # Pas d'analyse en secondes

# ========================== FONCTIONS UTILITAIRES ==========================

def ensure_directory_exists(directory):
    """
    Assure que le répertoire existe, le crée s'il n'existe pas.
    
    Args:
        directory (str): Chemin du répertoire
    
    Raises:
        OSError: Si la création du répertoire échoue
    """
    try:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Répertoire assuré: {directory}")
    except OSError as e:
        print(f"✗ Erreur lors de la création du répertoire {directory}: {e}")
        raise


def get_audio_files(input_dir):
    """
    Récupère tous les fichiers .wav d'un répertoire et de ses sous-répertoires.
    
    Args:
        input_dir (str): Répertoire d'entrée
    
    Returns:
        list: Liste des chemins complets des fichiers .wav
    """
    audio_files = []
    
    # Parcourir tous les fichiers et sous-répertoires
    for root, dirs, files in os.walk(input_dir):
        for filename in files:
            if filename.lower().endswith('.wav'):
                full_path = os.path.join(root, filename)
                audio_files.append(full_path)
    
    print(f"\n✓ Trouvé {len(audio_files)} fichiers .wav dans {input_dir}")
    return audio_files


# ========================== NORMALISATION ==========================

def normalize_audio_pydub(input_path, target_peak_dB=-1.0):
    """
    Normalise un fichier audio à un niveau de crête cible en utilisant pydub.
    
    La normalisation assure que tous les fichiers audio ont le même niveau 
    de volume maximum, ce qui est crucial pour une analyse cohérente.
    
    Args:
        input_path (str): Chemin du fichier audio source
        target_peak_dB (float): Niveau de crête cible en dB (par défaut: -1.0 dB)
    
    Returns:
        np.ndarray: Signal audio normalisé
        int: Fréquence d'échantillonnage
    
    Raises:
        Exception: Si le fichier ne peut pas être chargé
    """
    try:
        # Charger l'audio avec pydub
        audio = AudioSegment.from_wav(input_path)
        
        # Normaliser au niveau cible
        # Le gain est calculé pour atteindre le niveau de crête désiré
        audio = audio.normalize(headroom=abs(target_peak_dB))
        
        # Convertir en numpy array
        samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
        
        # Normaliser au range [-1, 1]
        if audio.sample_width == 2:
            samples = samples / 32768.0
        elif audio.sample_width == 1:
            samples = samples / 128.0
        
        return samples, audio.frame_rate
        
    except Exception as e:
        print(f"✗ Erreur lors de la normalisation de {input_path}: {e}")
        raise


# ========================== EXTRACTION DES CARACTÉRISTIQUES ==========================

def extract_features_librosa(audio_signal, sr):
    """
    Extrait les caractéristiques spectrales d'un signal audio en utilisant librosa.
    
    Cette fonction calcule:
    - MFCC (Mel-Frequency Cepstral Coefficients): Représentation perceptuelle de l'audio
    - Spectrogramme: Représentation temps-fréquence
    - Énergie: Niveau d'énergie du signal
    
    Args:
        audio_signal (np.ndarray): Signal audio
        sr (int): Fréquence d'échantillonnage
    
    Returns:
        dict: Dictionnaire contenant les caractéristiques extraites
    """
    # Calculer les coefficients MFCC
    # Les MFCC sont particulièrement utiles pour la classification phonémique
    mfcc = librosa.feature.mfcc(y=audio_signal, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    
    # Calculer le spectrogramme
    spectrogram = librosa.feature.melspectrogram(y=audio_signal, sr=sr)
    
    # Calculer l'énergie du signal
    energy = np.sqrt(np.sum(spectrogram, axis=0))
    
    return {
        'mfcc': mfcc,
        'mfcc_mean': mfcc_mean,
        'mfcc_std': mfcc_std,
        'spectrogram': spectrogram,
        'energy': energy
    }


# ========================== DÉTECTION DU PHONÈME /a/ ==========================

def detect_formants_parselmouth(audio_signal, sr, window_duration=2.0, step_size=0.1):
    """
    Détecte et analyse les formants pour identifier la voyelle /a/ 
    en utilisant l'algorithme de Burg implémenté dans Parselmouth.
    
    Logique de seuillage:
    - F1 (premier formant): 700-950 Hz (typiquement ~800 Hz pour /a/)
    - F2 (deuxième formant): 1100-1600 Hz (typiquement ~1200 Hz pour /a/)
    
    La variance des formants sur la fenêtre est utilisée comme mesure 
    de stabilité: une variance faible indique un phonème stable et bien formé.
    
    Args:
        audio_signal (np.ndarray): Signal audio
        sr (int): Fréquence d'échantillonnage
        window_duration (float): Durée de la fenêtre d'analyse en secondes
        step_size (float): Pas de glissement de la fenêtre en secondes
    
    Returns:
        tuple: (t_start, t_end, variance) ou None si pas de /a/ détecté
    """
    try:
        # Créer un objet Sound à partir du signal audio
        snd = parselmouth.Sound(audio_signal, sr)
        
        # Analyser les formants avec l'algorithme de Burg
        # Cet algorithme est robuste même pour les voix pathologiques
        formants = snd.to_formant_burg()
        
        num_frames = formants.get_number_of_frames()
        if num_frames == 0:
            return None
        
        # Extraire les timestamps des frames
        try:
            ts = formants.ts()
        except AttributeError:
            # Fallback pour les versions plus anciennes de Parselmouth
            t_start_obj = formants.get_start_time()
            t_step = formants.get_time_step()
            ts = np.array([t_start_obj + i * t_step for i in range(num_frames)])
        
        # Extraire les valeurs des formants F1 et F2
        f1 = np.array([formants.get_value_at_time(1, t) for t in ts])
        f2 = np.array([formants.get_value_at_time(2, t) for t in ts])
        
        # Filtrer les frames non-vocalisés (NaN = non-vocalisé)
        valid_idx = ~np.isnan(f1) & ~np.isnan(f2)
        ts_valid = ts[valid_idx]
        f1_valid = f1[valid_idx]
        f2_valid = f2[valid_idx]
        
        # Traiter le cas où le segment est plus court que la fenêtre cible
        total_duration = snd.duration
        if total_duration <= window_duration:
            if len(f1_valid) == 0:
                return None
            
            mean_f1, mean_f2 = np.mean(f1_valid), np.mean(f2_valid)
            
            # Vérifier si les formants correspondent aux critères du /a/
            if F1_MIN <= mean_f1 <= F1_MAX and F2_MIN <= mean_f2 <= F2_MAX:
                variance = np.var(f1_valid) + np.var(f2_valid)
                return (0.0, total_duration, variance)
            return None
        
        # Cas où le segment est plus long que la fenêtre cible
        # Glisser une fenêtre pour trouver la voyelle /a/ la plus stable
        best_window = None
        lowest_variance = float('inf')
        
        for t_start in np.arange(0, total_duration - window_duration, step_size):
            t_end = t_start + window_duration
            mask = (ts_valid >= t_start) & (ts_valid <= t_end)
            
            f1_win = f1_valid[mask]
            f2_win = f2_valid[mask]
            
            if len(f1_win) < 2:  # Nécessiter au moins 2 points
                continue
            
            mean_f1, mean_f2 = np.mean(f1_win), np.mean(f2_win)
            
            # Vérifier les critères de formant pour le /a/
            if F1_MIN <= mean_f1 <= F1_MAX and F2_MIN <= mean_f2 <= F2_MAX:
                # La variance combinée mesure la stabilité de la voyelle
                # Une variance faible = voyelle stable et claire
                variance = np.var(f1_win) + np.var(f2_win)
                
                if variance < lowest_variance:
                    lowest_variance = variance
                    best_window = (t_start, t_end, variance)
        
        return best_window
        
    except Exception as e:
        print(f"  ⚠ Erreur lors de l'analyse des formants: {e}")
        return None


def pad_or_crop_audio(audio_tensor, target_samples):
    """
    Redimensionne l'audio pour atteindre exactement la durée cible.
    
    Si l'audio est plus court que la cible, il est complété avec des zéros
    de manière équilibrée (padding symétrique).
    Si l'audio est plus long, il est réduit depuis le centre.
    
    Args:
        audio_tensor (np.ndarray): Signal audio
        target_samples (int): Nombre d'échantillons cibles
    
    Returns:
        np.ndarray: Audio redimensionné
    """
    current_samples = len(audio_tensor)
    
    if current_samples < target_samples:
        # Padding: compléter avec des zéros
        pad_total = target_samples - current_samples
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(audio_tensor, (pad_left, pad_right), mode='constant', constant_values=0.0)
    
    elif current_samples > target_samples:
        # Cropping: réduire depuis le centre
        start_idx = (current_samples - target_samples) // 2
        return audio_tensor[start_idx:start_idx + target_samples]
    
    return audio_tensor


# ========================== SEGMENTATION ==========================

def segment_vowel_a(input_path):
    """
    Traite un fichier audio complet pour extraire et segmenter la voyelle /a/.
    
    Processus:
    1. Normalisation du fichier audio
    2. Extraction des caractéristiques avec librosa
    3. Détection des formants avec Parselmouth
    4. Extraction du segment /a/ le plus stable
    5. Redimensionnement à la durée cible (2 secondes)
    
    Args:
        input_path (str): Chemin du fichier audio source
    
    Returns:
        np.ndarray: Signal audio segmenté (2 secondes) ou None en cas d'erreur
    """
    try:
        # Étape 1: Normalisation
        audio_signal, sr = normalize_audio_pydub(input_path, target_peak_dB=TARGET_PEAK_dB)
        
        # Rééchantillonner si nécessaire
        if sr != SAMPLE_RATE:
            audio_signal = librosa.resample(audio_signal, orig_sr=sr, target_sr=SAMPLE_RATE)
            sr = SAMPLE_RATE
        
        # Étape 2: Extraction des caractéristiques
        features = extract_features_librosa(audio_signal, sr)
        
        # Étape 3: Détection des formants
        result = detect_formants_parselmouth(audio_signal, sr, 
                                             window_duration=STABILITY_WINDOW_DURATION,
                                             step_size=STABILITY_STEP_SIZE)
        
        if result is None:
            print(f"  ⚠ Aucun /a/ détecté dans {os.path.basename(input_path)}")
            return None
        
        # Étape 4: Extraction du segment
        t_start, t_end, variance = result
        start_idx = int(t_start * sr)
        end_idx = int(t_end * sr)
        
        vowel_segment = audio_signal[start_idx:end_idx]
        
        # Étape 5: Redimensionnement
        final_audio = pad_or_crop_audio(vowel_segment, TARGET_SAMPLES)
        
        return final_audio
        
    except Exception as e:
        print(f"  ✗ Erreur lors du traitement de {os.path.basename(input_path)}: {e}")
        return None


# ========================== SAUVEGARDE ==========================

def save_segmented_audio(audio_signal, output_path, sr=SAMPLE_RATE):
    """
    Sauvegarde un segment audio traité dans un fichier .wav.
    
    Args:
        audio_signal (np.ndarray): Signal audio à sauvegarder
        output_path (str): Chemin de sortie complet du fichier
        sr (int): Fréquence d'échantillonnage
    
    Raises:
        Exception: Si la sauvegarde échoue
    """
    try:
        # Assurer que le répertoire de sortie existe
        output_dir = os.path.dirname(output_path)
        ensure_directory_exists(output_dir)
        
        # Sauvegarder avec soundfile
        sf.write(output_path, audio_signal, sr)
        
    except Exception as e:
        print(f"  ✗ Erreur lors de la sauvegarde de {output_path}: {e}")
        raise


# ========================== TRAITEMENT PRINCIPAL ==========================

def process_audio_directory(input_dir, output_dir):
    """
    Traite tous les fichiers audio d'un répertoire (et ses sous-répertoires) 
    pour segmenter les voyelles /a/.
    
    Args:
        input_dir (str): Répertoire contenant les fichiers audio
        output_dir (str): Répertoire de sortie pour les fichiers segmentés
    
    Returns:
        dict: Statistiques du traitement
    """
    print("\n" + "="*70)
    print("TRAITEMENT DES VOYELLES /a/")
    print("="*70)
    
    # Créer le répertoire de sortie
    try:
        ensure_directory_exists(output_dir)
    except OSError as e:
        print(f"✗ Impossible de créer le répertoire de sortie: {e}")
        return None
    
    # Récupérer tous les fichiers audio
    audio_files = get_audio_files(input_dir)
    
    if not audio_files:
        print("✗ Aucun fichier .wav trouvé!")
        return None
    
    # Initialiser les statistiques
    stats = {
        'total': len(audio_files),
        'success': 0,
        'failed': 0,
        'files_processed': [],
        'files_failed': []
    }
    
    print("\n" + "-"*70)
    print(f"Traitement de {stats['total']} fichiers...\n")
    
    # Traiter chaque fichier
    for idx, input_path in enumerate(audio_files, 1):
        filename = os.path.basename(input_path)
        print(f"[{idx}/{stats['total']}] Traitement: {filename}")
        
        # Segmenter la voyelle /a/
        segmented_audio = segment_vowel_a(input_path)
        
        if segmented_audio is not None:
            # Générer le nom du fichier de sortie avec timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = os.path.splitext(filename)[0]
            output_filename = f"{base_filename}_segmented.wav"
            output_path = os.path.join(output_dir, output_filename)
            
            # Sauvegarder
            try:
                save_segmented_audio(segmented_audio, output_path, sr=SAMPLE_RATE)
                print(f"  ✓ Sauvegardé: {output_filename}")
                stats['success'] += 1
                stats['files_processed'].append(filename)
            except Exception as e:
                print(f"  ✗ Erreur lors de la sauvegarde: {e}")
                stats['failed'] += 1
                stats['files_failed'].append((filename, str(e)))
        else:
            stats['failed'] += 1
            stats['files_failed'].append((filename, "Aucun /a/ détecté"))
    
    # Afficher le résumé
    print("\n" + "="*70)
    print("RÉSUMÉ DU TRAITEMENT")
    print("="*70)
    print(f"Total de fichiers traités: {stats['total']}")
    print(f"✓ Succès: {stats['success']}")
    print(f"✗ Échecs: {stats['failed']}")
    print(f"Taux de réussite: {(stats['success']/stats['total']*100):.1f}%")
    
    if stats['files_failed']:
        print(f"\nFichiers non traités ({len(stats['files_failed'])}):")
        for filename, reason in stats['files_failed']:
            print(f"  - {filename}: {reason}")
    
    print("="*70 + "\n")
    
    return stats


# ========================== POINT D'ENTRÉE ==========================

if __name__ == "__main__":
    # Configuration des chemins
    # ATTENTION: Adapter ces chemins selon votre configuration
    
    # Répertoires d'entrée
    INPUT_DIR_01 = r'C:\Users\callu\ORL_Foch_SFE\Filtered_Voyelles_01'
    INPUT_DIR_02 = r'C:\Users\callu\ORL_Foch_SFE\Filtered_Voyelles_02'
    
    # Répertoire de sortie
    OUTPUT_DIR = r'C:\Users\callu\ORL_Foch_SFE\Segmented_Voyelles_02'
    
    print("\n" + "#"*70)
    print("# PROCESSEUR DE VOYELLES /a/ - SEGMENTATION ET NORMALISATION")
    print("#"*70)
    
    # Traiter le premier répertoire
    print("\n>>> Traitement de Filtered_Voyelles_01...")
    stats_01 = process_audio_directory(INPUT_DIR_01, OUTPUT_DIR)
    
    # Traiter le deuxième répertoire
    print("\n>>> Traitement de Filtered_Voyelles_02...")
    stats_02 = process_audio_directory(INPUT_DIR_02, OUTPUT_DIR)
    
    # Résumé final
    if stats_01 and stats_02:
        total_success = stats_01['success'] + stats_02['success']
        total_files = stats_01['total'] + stats_02['total']
        print("\n" + "#"*70)
        print("# RÉSUMÉ FINAL")
        print("#"*70)
        print(f"Total de fichiers traités: {total_files}")
        print(f"✓ Succès total: {total_success}")
        print(f"✗ Échecs total: {total_files - total_success}")
        print(f"Taux de réussite global: {(total_success/total_files*100):.1f}%")
        print("#"*70 + "\n")
