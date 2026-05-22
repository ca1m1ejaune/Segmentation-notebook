import os
import glob
import numpy as np
import parselmouth
from scipy.signal import find_peaks

# ==========================================
# CONFIGURATION DES PARAMÈTRES
# ==========================================
INPUT_DIR = r"C:\Users\AdminIA\Desktop\orl_ia_foch\Segmented_Voyelles_Bad"
OUTPUT_DIR = os.path.join(INPUT_DIR, "Extractions_Dernier_A")

# Cibles formantiques pour le /a/
TARGET_F1 = 750
TARGET_F2 = 1200
MAX_DISTANCE = 450

# Paramètres temporels
MIN_DURATION = 0.5  # Secondes
TRIM_RATIO = 0.05   # 5% d'élagage à la fin du segment

# Création du dossier de sortie s'il n'existe pas
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# FONCTIONS DE TRAITEMENT
# ==========================================

def get_formants_and_intensity(snd):
    """Extrait les trajectoires de F1, F2 et l'intensité via Parselmouth."""
    # Intensité pour détecter l'activité vocale
    intensity = snd.to_intensity(minimum_pitch=75)
    
    # Formants (réglages standards pour voix adulte)
    formants = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5000)
    
    time_steps = formants.xs()
    f1_array = np.array([formants.get_value_at_time(1, t) for t in time_steps])
    f2_array = np.array([formants.get_value_at_time(2, t) for t in time_steps])
    int_array = np.array([intensity.get_value(t) for t in time_steps])
    
    return time_steps, f1_array, f2_array, int_array

def etape_1_chunking_spectral(time_steps, f1_array, f2_array, int_array, int_threshold=50):
    """
    Découpe le signal en segments en utilisant l'intensité (voisement) 
    et les transitions spectrales (changement brutal des formants).
    """
    # Remplacer les NaN par 0 pour le calcul mathématique
    f1_clean = np.nan_to_num(f1_array)
    f2_clean = np.nan_to_num(f2_array)
    int_clean = np.nan_to_num(int_array)
    
    # Masque d'activité vocale basé sur l'intensité (ex: > 50 dB)
    is_voiced = int_clean > int_threshold
    
    # Calcul de la dérivée (Delta) des formants
    delta_f1 = np.abs(np.gradient(f1_clean))
    delta_f2 = np.abs(np.gradient(f2_clean))
    spectral_flux = delta_f1 + delta_f2
    
    # Trouver les pics de transition (changement de voyelle)
    # distance=20 évite de trouver des pics trop rapprochés (20 frames = ~200ms)
    peaks, _ = find_peaks(spectral_flux, height=150, distance=20)
    
    chunks = []
    current_start = None
    
    for i, t in enumerate(time_steps):
        # Si on est voisé et qu'on a pas commencé de segment, on le démarre
        if is_voiced[i] and current_start is None:
            current_start = t
            
        # Si on est dans un segment et qu'on rencontre une pause OU un pic spectral (changement phonème)
        elif current_start is not None and (not is_voiced[i] or i in peaks):
            # On clôture le segment actuel
            chunks.append({'start_time': current_start, 'end_time': t})
            current_start = None if not is_voiced[i] else t # On repart si c'est juste un changement de voyelle
            
    # Ajouter le dernier chunk s'il va jusqu'au bout
    if current_start is not None:
        chunks.append({'start_time': current_start, 'end_time': time_steps[-1]})
        
    return chunks

def etape_2_distance_phonetique(chunks, time_steps, f1_array, f2_array):
    """Filtre les segments en calculant leur distance euclidienne avec un /a/ idéal."""
    valid_a_segments = []
    
    for seg in chunks:
        mask = (time_steps >= seg['start_time']) & (time_steps <= seg['end_time'])
        f1_seg = f1_array[mask]
        f2_seg = f2_array[mask]
        
        # Ignorer les NaN créés par Parselmouth sur les zones non voisées
        valid_indices = ~np.isnan(f1_seg) & ~np.isnan(f2_seg)
        
        if np.sum(valid_indices) < 5: # Trop court ou trop bruité
            continue
            
        f1_median = np.median(f1_seg[valid_indices])
        f2_median = np.median(f2_seg[valid_indices])
        
        # Distance de ciblage
        distance = np.sqrt((f1_median - TARGET_F1)**2 + (f2_median - TARGET_F2)**2)
        
        if distance <= MAX_DISTANCE:
            seg['distance'] = distance
            valid_a_segments.append(seg)
            
    return valid_a_segments

def etape_3_dernier_a_et_elagage(valid_a_segments):
    """Sélectionne le dernier /a/ assez long et rogne sa fin de 5%."""
    # 1. Filtre par durée minimale
    clinical_segments = [s for s in valid_a_segments if (s['end_time'] - s['start_time']) >= MIN_DURATION]
    
    if not clinical_segments:
        return None
        
    # 2. Trier chronologiquement (sécurité)
    clinical_segments.sort(key=lambda x: x['start_time'])
    
    # 3. Récupérer le dernier
    last_a = clinical_segments[-1].copy()
    
    # 4. Élagage de 5% à la fin
    duration = last_a['end_time'] - last_a['start_time']
    trim_amount = duration * TRIM_RATIO
    last_a['end_time'] -= trim_amount
    
    return last_a

# ==========================================
# BOUCLE PRINCIPALE D'EXÉCUTION
# ==========================================

def main():
    wav_files = glob.glob(os.path.join(INPUT_DIR, "*.wav"))
    
    if not wav_files:
        print(f"Aucun fichier .wav trouvé dans : {INPUT_DIR}")
        return
        
    print(f"Début de l'analyse sur {len(wav_files)} fichiers...\n")
    
    success_count = 0
    
    for filepath in wav_files:
        filename = os.path.basename(filepath)
        print(f"Traitement de : {filename}")
        
        try:
            # Chargement audio avec Parselmouth
            snd = parselmouth.Sound(filepath)
            
            # Extraction des caractéristiques
            ts, f1, f2, intensity = get_formants_and_intensity(snd)
            
            # Etape 1 : Chunking
            chunks = etape_1_chunking_spectral(ts, f1, f2, intensity)
            
            # Etape 2 : Identification
            a_segments = etape_2_distance_phonetique(chunks, ts, f1, f2)
            
            # Etape 3 : Dernier segment et rognage
            final_segment = etape_3_dernier_a_et_elagage(a_segments)
            
            if final_segment:
                start = final_segment['start_time']
                end = final_segment['end_time']
                duration = end - start
                
                # Extraction du bout d'audio final
                extracted_snd = snd.extract_part(from_time=start, to_time=end, preserve_times=False)
                
                # Sauvegarde du nouveau fichier
                out_filepath = os.path.join(OUTPUT_DIR, f"final_a_{filename}")
                extracted_snd.save(out_filepath, "WAV")
                
                print(f"  -> Succès: Segment de {duration:.2f}s extrait ({start:.2f}s à {end:.2f}s)")
                success_count += 1
            else:
                print("  -> Échec: Aucun /a/ valide d'au moins 0.5s trouvé.")
                
        except Exception as e:
            print(f"  -> Erreur lors du traitement : {e}")

    print(f"\nTerminé. {success_count}/{len(wav_files)} fichiers traités avec succès.")
    print(f"Fichiers sauvegardés dans : {OUTPUT_DIR}")

if __name__ == "__main__":
    main()