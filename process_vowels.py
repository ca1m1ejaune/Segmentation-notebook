"""
Pipeline amélioré de segmentation adaptative des voyelles /a/
pour voix pathologiques ORL — v2
"""
import os
import numpy as np
import parselmouth
import soundfile as sf
import librosa
from pathlib import Path
from typing import Tuple, Optional

# ========================== CONSTANTES ==========================

# Formants /a/ — on élargit les plages pour les voix pathologiques
F1_MIN, F1_MAX = 400, 1150   # élargi vs 700-950
F2_MIN, F2_MAX = 800, 1900   # élargi vs 1100-1600

# Critères VAD énergie
ENERGY_PERCENTILE_THRESHOLD = 15  # % en dessous duquel c'est du silence
MIN_VOICED_DURATION = 0.5         # secondes de /a/ minimum pour valider

# Parselmouth — paramètres adaptés aux voix pathologiques
FORMANT_MAX_FREQ = 5500   # Hz, couvre mieux les femmes/voix aiguës
FORMANT_NUM_POLES = 5     # 5 formants estimés
PITCH_FLOOR = 50          # Hz — assez bas pour voix graves pathologiques
PITCH_CEILING = 600       # Hz — couvre voix féminines aiguës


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


# ========================== CHARGEMENT SANS DÉGRADATION ==========================

def load_audio_native(input_path: str) -> Tuple[np.ndarray, int]:
    """
    Charge l'audio en conservant le sample rate natif.
    Pas de resampling, pas de normalisation destructive.
    Retourne signal float32 normalisé à [-1, 1] et son SR natif.
    """
    audio, sr = sf.read(input_path, dtype='float32', always_2d=False)
    
    # Mono si stéréo
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    
    return audio, sr


def normalize_rms(audio: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """
    Normalisation RMS — préserve le timbre et les relations dynamiques
    contrairement à la normalisation peak qui peut amplifier des artefacts.
    
    target_rms=0.1 correspond à environ -20 dBFS, niveau standard recherche vocale.
    """
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-8:
        return audio
    return audio * (target_rms / rms)


# ========================== VAD MULTI-CRITÈRES ==========================

def compute_energy_mask(audio: np.ndarray, sr: int,
                        frame_length: float = 0.025,
                        hop_length: float = 0.010,
                        percentile_threshold: float = 15) -> Tuple[np.ndarray, np.ndarray]:
    """
    Détecte les zones vocalisées par énergie RMS par trame.
    
    Utilise un seuil adaptatif basé sur le percentile plutôt qu'un seuil absolu —
    crucial pour les voix pathologiques dont le niveau est imprévisible.
    
    Returns:
        times: timestamps des trames
        mask: booléen, True = énergie suffisante
    """
    frame_samples = int(frame_length * sr)
    hop_samples = int(hop_length * sr)
    
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_samples,
        hop_length=hop_samples
    )[0]
    
    times = librosa.frames_to_time(
        np.arange(len(rms)), sr=sr, hop_length=hop_samples
    )
    
    # Seuil adaptatif : percentile sur les trames non-silencieuses
    threshold = np.percentile(rms[rms > 1e-8], percentile_threshold)
    mask = rms > threshold
    
    return times, mask


def compute_pitch_mask(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Détecte les zones voisées via l'extraction de pitch Parselmouth.
    Les zones non-voisées (bruit, fricatives) sont filtrées.
    
    Returns:
        times: timestamps
        mask: booléen, True = voisé
    """
    snd = parselmouth.Sound(audio, sr)
    pitch = snd.to_pitch(
        pitch_floor=PITCH_FLOOR,
        pitch_ceiling=PITCH_CEILING
    )
    
    ts = pitch.xs()
    values = pitch.selected_array['frequency']
    mask = values > 0  # 0 = non-voisé dans Parselmouth
    
    return ts, mask


# ========================== DÉTECTION /a/ ROBUSTE ==========================

def extract_formants_robust(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extrait F1/F2 trame par trame avec paramètres adaptés aux voix pathologiques.
    
    Paramètre clé : max_formant adapté au locuteur.
    - Femme/enfant : 5500 Hz
    - Homme : 5000 Hz
    Si le genre est connu, il faudrait passer ce paramètre dynamiquement.
    
    Returns:
        ts, f1_array, f2_array (NaN = non-voisé ou hors plage)
    """
    snd = parselmouth.Sound(audio, sr)
    formants = snd.to_formant_burg(
        max_number_of_formants=FORMANT_NUM_POLES,
        maximum_formant=FORMANT_MAX_FREQ,
        window_length=0.025,       # 25 ms — standard speech analysis
        pre_emphasis_from=50.0     # pre-emphasis depuis 50 Hz
    )
    
    ts = formants.ts()
    f1 = np.array([formants.get_value_at_time(1, t) for t in ts])
    f2 = np.array([formants.get_value_at_time(2, t) for t in ts])
    
    return ts, f1, f2


def classify_frames_as_vowel_a(ts_f: np.ndarray, f1: np.ndarray, f2: np.ndarray,
                                ts_energy: np.ndarray, energy_mask: np.ndarray,
                                ts_pitch: np.ndarray, pitch_mask: np.ndarray,
                                use_pitch: bool = True) -> np.ndarray:
    """
    Classification trame par trame : est-ce un /a/ valide ?
    
    Critères combinés :
    1. F1 et F2 dans les plages attendues (critère formantique)
    2. Énergie suffisante (critère VAD)
    3. Voisement détecté (critère voisement) — optionnel pour voix sévèrement pathologiques
    
    L'interpolation temporelle permet d'aligner des grilles de temps différentes
    (formants ≠ énergie ≠ pitch).
    """
    # Interpoler les masques énergie et pitch sur la grille de temps des formants
    energy_interp = np.interp(ts_f, ts_energy, energy_mask.astype(float)) > 0.5
    
    if use_pitch and len(ts_pitch) > 0:
        pitch_interp = np.interp(ts_f, ts_pitch, pitch_mask.astype(float)) > 0.5
    else:
        pitch_interp = np.ones(len(ts_f), dtype=bool)
    
    # Critères formantiques
    f1_valid = (f1 >= F1_MIN) & (f1 <= F1_MAX) & ~np.isnan(f1)
    f2_valid = (f2 >= F2_MIN) & (f2 <= F2_MAX) & ~np.isnan(f2)
    
    return f1_valid & f2_valid & energy_interp & pitch_interp


# ========================== SEGMENTATION ADAPTATIVE ==========================

def find_best_vowel_segment(ts: np.ndarray, vowel_mask: np.ndarray,
                             audio_duration: float,
                             min_duration: float = MIN_VOICED_DURATION,
                             smoothing_frames: int = 5) -> Tuple[float, float]:
    """
    Identifie le meilleur segment continu de /a/ sans durée fixe imposée.
    
    Stratégie :
    1. Lissage morphologique du masque pour supprimer les trous transitoires
       (typiques des voix pathologiques : dysphonie, tremblement)
    2. Extraction de tous les segments continus
    3. Sélection du segment le plus long ET de qualité suffisante
    
    Returns:
        (t_start, t_end) en secondes, ou None
    """
    from scipy.ndimage import binary_closing, binary_opening
    
    # Lissage : fermeture morphologique pour combler les trous courts
    # (typiquement des breaks vocaux ≤ 3 trames = 30ms)
    struct = np.ones(smoothing_frames, dtype=bool)
    mask_smooth = binary_closing(vowel_mask, structure=struct)
    mask_smooth = binary_opening(mask_smooth, structure=np.ones(3, dtype=bool))
    
    # Identifier les segments continus
    segments = []
    in_segment = False
    seg_start = 0
    
    for i, val in enumerate(mask_smooth):
        if val and not in_segment:
            in_segment = True
            seg_start = i
        elif not val and in_segment:
            in_segment = False
            seg_end = i
            duration = ts[seg_end - 1] - ts[seg_start]
            if duration >= min_duration:
                segments.append({
                    'start_idx': seg_start,
                    'end_idx': seg_end,
                    'start_time': ts[seg_start],
                    'end_time': ts[seg_end - 1],
                    'duration': duration
                })
    
    # Fermer le dernier segment si le signal se termine voisé
    if in_segment:
        seg_end = len(mask_smooth)
        duration = ts[-1] - ts[seg_start]
        if duration >= min_duration:
            segments.append({
                'start_idx': seg_start,
                'end_idx': seg_end,
                'start_time': ts[seg_start],
                'end_time': ts[-1],
                'duration': duration
            })
    
    if not segments:
        return None
    
    # Choisir le segment le plus long (la phonation soutenue principale)
    best = max(segments, key=lambda s: s['duration'])
    
    # Légères marges pour éviter les transitoires de début/fin
    MARGIN = 0.05  # 50 ms
    t_start = max(0.0, best['start_time'] - MARGIN)
    t_end = min(audio_duration, best['end_time'] + MARGIN)
    
    return t_start, t_end


# ========================== PIPELINE PRINCIPAL ==========================

def segment_vowel_a_adaptive(input_path: str,
                              output_path: str,
                              gender: str = 'unknown') -> dict:
    """
    Pipeline complet de segmentation adaptative.
    
    Nouveautés vs v1 :
    - Pas de resampling destructeur (conservation du SR natif)
    - Normalisation RMS au lieu de peak
    - VAD multi-critères (énergie + pitch + formants)
    - Durée adaptative (pas de padding/crop forcé)
    - max_formant adapté au genre si connu
    
    Args:
        input_path: fichier .wav source
        output_path: fichier .wav de sortie
        gender: 'male', 'female', ou 'unknown'
    
    Returns:
        dict avec métadonnées du segment
    """
    result = {
        'input': input_path,
        'success': False,
        'duration': None,
        'f1_mean': None,
        'f2_mean': None,
        'reason': None
    }
    
    # 1. Chargement natif — pas de resampling ici
    audio, sr = load_audio_native(input_path)
    
    # 2. Normalisation RMS — préserve le timbre
    audio_norm = normalize_rms(audio, target_rms=0.1)
    
    # 3. Adaptation max_formant selon le genre
    max_formant = 5500 if gender in ('female', 'unknown') else 5000
    
    # 4. VAD énergie
    ts_e, energy_mask = compute_energy_mask(audio_norm, sr)
    
    # 5. VAD pitch (voisement)
    ts_p, pitch_mask = compute_pitch_mask(audio_norm, sr)
    
    # 6. Extraction formants
    ts_f, f1, f2 = extract_formants_robust(audio_norm, sr)
    
    # 7. Classification trame par trame
    # use_pitch=False si voix très pathologiques (aphonie partielle, etc.)
    vowel_mask = classify_frames_as_vowel_a(
        ts_f, f1, f2, ts_e, energy_mask, ts_p, pitch_mask,
        use_pitch=True
    )
    
    # 8. Segmentation adaptative
    segment = find_best_vowel_segment(ts_f, vowel_mask, audio.shape[0] / sr)
    
    if segment is None:
        result['reason'] = 'Aucun segment /a/ valide détecté'
        return result
    
    t_start, t_end = segment
    
    # 9. Extraction du segment — sans padding
    start_sample = int(t_start * sr)
    end_sample = int(t_end * sr)
    vowel_audio = audio_norm[start_sample:end_sample]  # audio normalisé RMS
    
    # 10. Sauvegarde au SR natif
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, vowel_audio, sr, subtype='PCM_16')
    
    # Métriques
    valid_f1 = f1[(ts_f >= t_start) & (ts_f <= t_end) & ~np.isnan(f1)]
    valid_f2 = f2[(ts_f >= t_start) & (ts_f <= t_end) & ~np.isnan(f2)]
    
    result.update({
        'success': True,
        'duration': t_end - t_start,
        'f1_mean': float(np.mean(valid_f1)) if len(valid_f1) > 0 else None,
        'f2_mean': float(np.mean(valid_f2)) if len(valid_f2) > 0 else None,
        'sr_native': sr,
    })
    
    return result

# ========================== TRAITEMENT PRINCIPAL ==========================

def process_audio_directory(input_dir, output_dir):
    """
    Traite tous les fichiers audio d'un répertoire (et ses sous-répertoires) 
    pour segmenter les voyelles /a/.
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
        
        # Générer le nom et le chemin du fichier de sortie
        base_filename = os.path.splitext(filename)[0]
        output_filename = f"{base_filename}_segmented.wav"
        output_path = os.path.join(output_dir, output_filename)
        
        # Appel de la nouvelle fonction de segmentation (qui sauvegarde aussi le fichier)
        resultat = segment_vowel_a_adaptive(
            input_path=input_path,
            output_path=output_path,
            gender='unknown'
        )
        
        # Vérifier si la segmentation a réussi
        if resultat['success']:
            print(f"  ✓ Sauvegardé: {output_filename} ({resultat['duration']:.2f}s)")
            stats['success'] += 1
            stats['files_processed'].append(filename)
        else:
            # En cas d'échec (ex: pas de /a/ détecté)
            print(f"  ✗ Échec: {resultat['reason']}")
            stats['failed'] += 1
            stats['files_failed'].append((filename, resultat['reason']))
    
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