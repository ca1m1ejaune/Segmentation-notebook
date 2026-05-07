"""
Pipeline de segmentation des voyelles /a/ — Silero VAD
Comparaison avec le pipeline formantique (process_vowels.py)

Approche :
  1. Chargement audio natif (SR conservé, pas de resampling destructeur)
  2. Normalisation RMS (-20 dBFS)
  3. Silero VAD  → masque de voisement trame par trame
  4. Filtrage formantique F1/F2 sur les zones détectées voisées
  5. Sélection du meilleur segment continu (durée adaptative)
  6. Export au SR natif sans padding/crop forcé

Dépendances :
    pip install torch torchaudio soundfile parselmouth numpy scipy

Output : C:\\Users\\callu\\ORL_Foch_SFE\\Segmented_Voyelles_03\\
"""

import os
import warnings
from pathlib import Path
from typing import Tuple, Optional, List

import numpy as np
import soundfile as sf
import parselmouth
import torch
import torchaudio
from scipy.ndimage import binary_closing, binary_opening

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ========================== CONSTANTES ==========================

# Chemins
INPUT_DIRS = [
    r'C:\Users\callu\ORL_Foch_SFE\Filtered_Voyelles_01',
    r'C:\Users\callu\ORL_Foch_SFE\Filtered_Voyelles_02',
]
OUTPUT_DIR = r'C:\Users\callu\ORL_Foch_SFE\Segmented_Voyelles_03'

# Plages formantiques /a/ — élargies pour voix pathologiques
F1_MIN, F1_MAX = 550, 1050   # Hz
F2_MIN, F2_MAX = 900, 1700   # Hz

# Silero VAD — seuil de confiance (0.0–1.0)
# 0.3 = permissif (recommandé pour voix pathologiques, breathy, aphoniques)
# 0.5 = défaut équilibré
# 0.7 = strict (voix saines seulement)
SILERO_THRESHOLD = 0.35

# Silero VAD — paramètres de fenêtrage (ne pas modifier)
SILERO_SR = 16000             # Silero n'accepte que 8000 ou 16000 Hz
SILERO_WINDOW_MS = 96         # ms, multiple de 32 requis par le modèle

# Paramètres de segmentation
MIN_VOICED_DURATION = 0.4     # secondes — segment minimum valide
SEGMENT_MARGIN = 0.05         # secondes — marge avant/après le segment
SMOOTHING_CLOSE_MS = 80       # ms — fermeture morphologique (comble les trous)
SMOOTHING_OPEN_MS  = 20       # ms — ouverture morphologique (supprime les pics)

# Normalisation RMS
TARGET_RMS = 0.1              # ≈ -20 dBFS

# Parselmouth
FORMANT_MAX_FREQ = 5500       # Hz — défaut femme/inconnu ; passer 5000 pour hommes
FORMANT_NUM_POLES = 5
PITCH_FLOOR = 50              # Hz
PITCH_CEILING = 600           # Hz


# ========================== CHARGEMENT & NORMALISATION ==========================

def load_native(path: str) -> Tuple[np.ndarray, int]:
    """
    Charge le fichier WAV en float32 au sample rate natif.
    Pas de resampling ici — conversion en mono si stéréo.
    """
    audio, sr = sf.read(path, dtype='float32', always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio, sr


def normalize_rms(audio: np.ndarray, target: float = TARGET_RMS) -> np.ndarray:
    """
    Normalisation RMS — préserve le timbre et les formants.
    Contrairement à la normalisation peak, elle ne déforme pas
    la dynamique relative du signal.
    """
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-9:
        return audio
    return audio * (target / rms)


# ========================== SILERO VAD ==========================

_silero_model = None  # Cache global — le modèle est chargé une seule fois


def get_silero_model() -> torch.nn.Module:
    """
    Charge le modèle Silero VAD depuis torch.hub (mis en cache localement).
    Le modèle est léger (~1 MB, LSTM) et tourne sur CPU sans GPU.
    """
    global _silero_model
    if _silero_model is None:
        print("  → Chargement du modèle Silero VAD (première utilisation)...")
        _silero_model, _ = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True,
            verbose=False
        )
        _silero_model.eval()
        print("  ✓ Silero VAD prêt")
    return _silero_model


def silero_vad_mask(audio_native: np.ndarray,
                    sr_native: int,
                    threshold: float = SILERO_THRESHOLD
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applique Silero VAD sur le signal audio et retourne un masque temporel.

    Silero travaille obligatoirement à 16 kHz (ou 8 kHz).
    On rééchantillonne UNIQUEMENT pour l'inférence VAD — l'audio natif
    est préservé intact pour l'export final.

    Retourne :
        times_native : timestamps en secondes sur la grille du SR natif
        vad_mask     : booléen, True = speech détecté
    """
    model = get_silero_model()

    # Rééchantillonnage vers 16 kHz pour Silero uniquement
    if sr_native != SILERO_SR:
        waveform = torch.from_numpy(audio_native).unsqueeze(0)
        waveform_16k = torchaudio.functional.resample(
            waveform, orig_freq=sr_native, new_freq=SILERO_SR
        ).squeeze(0).numpy()
    else:
        waveform_16k = audio_native.copy()

    # Taille de la fenêtre en samples à 16 kHz
    window_samples = int(SILERO_WINDOW_MS * SILERO_SR / 1000)

    # Inférence trame par trame
    model.reset_states()
    n_frames = len(waveform_16k) // window_samples
    probs = []

    with torch.no_grad():
        for i in range(n_frames):
            chunk = waveform_16k[i * window_samples: (i + 1) * window_samples]
            chunk_t = torch.from_numpy(chunk).unsqueeze(0)
            prob = model(chunk_t, SILERO_SR).item()
            probs.append(prob)

    probs = np.array(probs)
    vad_mask_16k = probs >= threshold

    # Timestamps au milieu de chaque fenêtre, ramenés au SR natif
    frame_duration_s = SILERO_WINDOW_MS / 1000.0
    times_native = np.array([
        (i + 0.5) * frame_duration_s for i in range(n_frames)
    ])

    return times_native, vad_mask_16k, probs


# ========================== FILTRAGE FORMANTIQUE ==========================

def extract_formants(audio: np.ndarray, sr: int,
                     max_formant: float = FORMANT_MAX_FREQ
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extrait F1/F2 trame par trame via Parselmouth (algo Burg).
    NaN = trame non-voisée ou estimation échouée.
    """
    snd = parselmouth.Sound(audio, sr)
    formants = snd.to_formant_burg(
        max_number_of_formants=FORMANT_NUM_POLES,
        maximum_formant=max_formant,
        window_length=0.025,
        pre_emphasis_from=50.0
    )
    ts = formants.ts()
    f1 = np.array([formants.get_value_at_time(1, t) for t in ts])
    f2 = np.array([formants.get_value_at_time(2, t) for t in ts])
    return ts, f1, f2


def formant_vowel_a_mask(ts_f: np.ndarray,
                          f1: np.ndarray,
                          f2: np.ndarray) -> np.ndarray:
    """
    Masque formantique : True si la trame est cohérente avec /a/.
    """
    valid = (
        ~np.isnan(f1) & ~np.isnan(f2) &
        (f1 >= F1_MIN) & (f1 <= F1_MAX) &
        (f2 >= F2_MIN) & (f2 <= F2_MAX)
    )
    return valid


# ========================== COMBINAISON VAD + FORMANTS ==========================

def combine_masks(ts_vad: np.ndarray,
                  vad_mask: np.ndarray,
                  ts_fmt: np.ndarray,
                  fmt_mask: np.ndarray) -> np.ndarray:
    """
    Combine le masque Silero VAD et le masque formantique sur une grille commune.
    L'interpolation linéaire aligne les deux grilles temporelles différentes.
    """
    vad_on_fmt = np.interp(ts_fmt, ts_vad, vad_mask.astype(float)) >= 0.5
    combined = vad_on_fmt & fmt_mask
    return combined


# ========================== SEGMENTATION ADAPTATIVE ==========================

def find_best_segment(ts: np.ndarray,
                       mask: np.ndarray,
                       audio_duration: float,
                       sr_vad_frame: float,
                       min_duration: float = MIN_VOICED_DURATION
                       ) -> Tuple[float, float] | None:
    """
    Identifie le segment continu le plus long satisfaisant le masque combiné.

    Lissage morphologique :
    - Fermeture (binary_closing) : comble les trous ≤ SMOOTHING_CLOSE_MS
      Typique des breaks vocaux en dysphonie ou voix tremblante.
    - Ouverture (binary_opening) : supprime les pics isolés < SMOOTHING_OPEN_MS
      Typique des consonnes parasites ou bruits de glotte.
    """
    if len(mask) == 0 or not np.any(mask):
        return None

    frame_step = ts[1] - ts[0] if len(ts) > 1 else 0.096

    close_frames = max(1, int(SMOOTHING_CLOSE_MS / 1000 / frame_step))
    open_frames  = max(1, int(SMOOTHING_OPEN_MS  / 1000 / frame_step))

    mask_s = binary_closing(mask, structure=np.ones(close_frames))
    mask_s = binary_opening(mask_s, structure=np.ones(open_frames))

    # Extraction des segments continus
    segments = []
    in_seg = False
    i_start = 0

    for i, val in enumerate(mask_s):
        if val and not in_seg:
            in_seg = True
            i_start = i
        elif not val and in_seg:
            in_seg = False
            dur = ts[i - 1] - ts[i_start]
            if dur >= min_duration:
                segments.append((ts[i_start], ts[i - 1], dur))

    if in_seg:
        dur = ts[-1] - ts[i_start]
        if dur >= min_duration:
            segments.append((ts[i_start], ts[-1], dur))

    if not segments:
        return None

    # Segment le plus long = phonation soutenue principale
    best = max(segments, key=lambda s: s[2])
    t_start = max(0.0, best[0] - SEGMENT_MARGIN)
    t_end   = min(audio_duration, best[1] + SEGMENT_MARGIN)

    return t_start, t_end


# ========================== PIPELINE FICHIER ==========================

def process_file(input_path: str,
                 output_dir: str,
                 gender: str = 'unknown') -> dict:
    """
    Traitement complet d'un fichier audio.

    Retourne un dict de résultats avec :
        success, duration, f1_mean, f2_mean, silero_speech_ratio, reason
    """
    fname = Path(input_path).stem
    result = {
        'file': fname,
        'success': False,
        'duration_s': None,
        'f1_mean': None,
        'f2_mean': None,
        'silero_speech_ratio': None,
        'reason': None,
    }

    try:
        # 1. Chargement natif
        audio, sr = load_native(input_path)
        audio_duration = len(audio) / sr

        # 2. Normalisation RMS
        audio_norm = normalize_rms(audio)

        # 3. Silero VAD
        ts_vad, vad_mask, vad_probs = silero_vad_mask(audio_norm, sr)

        speech_ratio = vad_mask.mean()
        result['silero_speech_ratio'] = round(float(speech_ratio), 3)

        if speech_ratio < 0.05:
            result['reason'] = f'Silero : ratio speech trop faible ({speech_ratio:.1%})'
            return result

        # 4. Formants (sur SR natif)
        max_f = 5500 if gender in ('female', 'unknown') else 5000
        ts_fmt, f1, f2 = extract_formants(audio_norm, sr, max_formant=max_f)

        # 5. Masque formantique /a/
        fmt_mask = formant_vowel_a_mask(ts_fmt, f1, f2)

        # 6. Combinaison VAD × formants
        combined_mask = combine_masks(ts_vad, vad_mask, ts_fmt, fmt_mask)

        # 7. Segmentation adaptative
        segment = find_best_segment(
            ts_fmt, combined_mask, audio_duration,
            sr_vad_frame=SILERO_WINDOW_MS / 1000
        )

        if segment is None:
            # Fallback : Silero seul sans filtrage formantique
            vad_only_mask = np.interp(ts_fmt, ts_vad, vad_mask.astype(float)) >= 0.5
            segment = find_best_segment(
                ts_fmt, vad_only_mask, audio_duration,
                sr_vad_frame=SILERO_WINDOW_MS / 1000
            )
            if segment is None:
                result['reason'] = 'Aucun segment /a/ valide (VAD + formants)'
                return result
            result['reason'] = 'Fallback : VAD seul (formants hors plage)'

        t_start, t_end = segment

        # 8. Extraction du segment — SR natif, sans padding
        s0 = int(t_start * sr)
        s1 = int(t_end   * sr)
        vowel_audio = audio_norm[s0:s1]

        # 9. Sauvegarde
        out_path = Path(output_dir) / f"{fname}_silero.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), vowel_audio, sr, subtype='PCM_16')

        # 10. Métriques formantiques sur le segment retenu
        seg_mask = (ts_fmt >= t_start) & (ts_fmt <= t_end) & ~np.isnan(f1) & ~np.isnan(f2)
        f1_seg = f1[seg_mask]
        f2_seg = f2[seg_mask]

        result.update({
            'success': True,
            'duration_s': round(t_end - t_start, 3),
            'f1_mean': round(float(np.mean(f1_seg)), 1) if len(f1_seg) else None,
            'f2_mean': round(float(np.mean(f2_seg)), 1) if len(f2_seg) else None,
        })

    except Exception as e:
        result['reason'] = f'Exception : {e}'

    return result


# ========================== TRAITEMENT RÉPERTOIRE ==========================

def process_directory(input_dir: str, output_dir: str) -> List[dict]:
    """
    Traite tous les .wav d'un répertoire (récursif).
    """
    wav_files = sorted(Path(input_dir).rglob('*.wav'))

    if not wav_files:
        print(f"  ⚠ Aucun .wav trouvé dans {input_dir}")
        return []

    print(f"\n  → {len(wav_files)} fichiers trouvés dans {Path(input_dir).name}")
    results = []

    for i, wav_path in enumerate(wav_files, 1):
        print(f"  [{i:>3}/{len(wav_files)}] {wav_path.name}", end=' ... ')
        r = process_file(str(wav_path), output_dir)

        if r['success']:
            print(f"✓  {r['duration_s']:.2f}s  F1={r['f1_mean']} F2={r['f2_mean']}")
        else:
            print(f"✗  {r['reason']}")

        results.append(r)

    return results


def print_summary(all_results: List[dict], label: str = "") -> None:
    """
    Affiche un résumé statistique du traitement.
    """
    total   = len(all_results)
    success = sum(1 for r in all_results if r['success'])
    failed  = total - success

    durations = [r['duration_s'] for r in all_results if r['success'] and r['duration_s']]
    f1_vals   = [r['f1_mean']    for r in all_results if r['success'] and r['f1_mean']]
    f2_vals   = [r['f2_mean']    for r in all_results if r['success'] and r['f2_mean']]

    print(f"\n{'='*65}")
    print(f"  RÉSUMÉ {label}")
    print(f"{'='*65}")
    print(f"  Fichiers traités    : {total}")
    print(f"  ✓ Succès            : {success}  ({success/total*100:.1f}%)")
    print(f"  ✗ Échecs            : {failed}")

    if durations:
        print(f"\n  Durée des segments  : min={min(durations):.2f}s  "
              f"max={max(durations):.2f}s  moy={np.mean(durations):.2f}s")
    if f1_vals:
        print(f"  F1 moyen            : {np.mean(f1_vals):.0f} Hz  "
              f"(σ={np.std(f1_vals):.0f})")
    if f2_vals:
        print(f"  F2 moyen            : {np.mean(f2_vals):.0f} Hz  "
              f"(σ={np.std(f2_vals):.0f})")

    if failed:
        print(f"\n  Fichiers échoués :")
        for r in all_results:
            if not r['success']:
                print(f"    - {r['file']} : {r['reason']}")

    print(f"{'='*65}\n")


# ========================== POINT D'ENTRÉE ==========================

if __name__ == '__main__':
    print("\n" + "#"*65)
    print("  SEGMENTATION VOYELLES /a/ — Silero VAD + Formants")
    print("  Output → Segmented_Voyelles_03")
    print("#"*65)

    # Pré-chargement du modèle Silero (évite le délai au premier fichier)
    get_silero_model()

    all_results = []

    for input_dir in INPUT_DIRS:
        if not Path(input_dir).exists():
            print(f"\n⚠ Répertoire introuvable, ignoré : {input_dir}")
            continue

        results = process_directory(input_dir, OUTPUT_DIR)
        all_results.extend(results)

    if all_results:
        print_summary(all_results, label="GLOBAL — Silero VAD + Formants")

    print("  Fichiers exportés dans :", OUTPUT_DIR)
    print("#"*65 + "\n")