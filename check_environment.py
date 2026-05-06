"""
Script de vérification de l'environnement et de l'installation
Environment and installation verification script

Vérifie que toutes les dépendances sont correctement installées.
Verifies that all dependencies are correctly installed.
"""

import sys
import subprocess
from pathlib import Path

print("\n" + "="*70)
print("VÉRIFICATION DE L'ENVIRONNEMENT - ENVIRONMENT CHECK")
print("="*70 + "\n")

# Liste des packages à vérifier
packages_to_check = {
    'librosa': 'Audio feature extraction',
    'soundfile': 'Audio file I/O',
    'pydub': 'Audio normalization',
    'parselmouth': 'Formant analysis',
    'numpy': 'Numerical computations',
    'scipy': 'Scientific computing',
    'torch': 'PyTorch (audio processing)',
}

print(f"Version de Python: {sys.version}")
print(f"Chemin Python: {sys.executable}\n")

print("-"*70)
print("VÉRIFICATION DES PACKAGES:")
print("-"*70 + "\n")

missing_packages = []
installed_packages = []

for package_name, description in packages_to_check.items():
    try:
        module = __import__(package_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"✓ {package_name:20} v{version:15} - {description}")
        installed_packages.append(package_name)
    except ImportError:
        print(f"✗ {package_name:20} NOT INSTALLED        - {description}")
        missing_packages.append(package_name)

print("\n" + "-"*70)
print("VÉRIFICATION DE FFmpeg:")
print("-"*70 + "\n")

# Vérifier FFmpeg (nécessaire pour pydub)
try:
    result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        ffmpeg_version = result.stdout.split('\n')[0]
        print(f"✓ FFmpeg installé:")
        print(f"  {ffmpeg_version}")
    else:
        print("⚠ FFmpeg trouvé mais ne répond pas correctement")
except FileNotFoundError:
    print("✗ FFmpeg NON TROUVÉ")
    print("  Installez FFmpeg depuis https://ffmpeg.org/download.html")
    print("  Ou utilisez: pip install pydub && choco install ffmpeg")
except Exception as e:
    print(f"Erreur lors de la vérification FFmpeg: {e}")

# Vérifier les répertoires
print("\n" + "-"*70)
print("VÉRIFICATION DES RÉPERTOIRES:")
print("-"*70 + "\n")

base_dir = r'C:\Users\callu\ORL_Foch_SFE'
directories_to_check = {
    'Filtered_Voyelles_01': 'Dossier d\'entrée 1',
    'Filtered_Voyelles_02': 'Dossier d\'entrée 2',
}

for dir_name, description in directories_to_check.items():
    full_path = Path(base_dir) / dir_name
    if full_path.exists():
        # Compter les fichiers .wav
        wav_files = list(full_path.rglob('*.wav'))
        print(f"✓ {dir_name:25} - {description}")
        print(f"  Localisation: {full_path}")
        print(f"  Fichiers .wav trouvés: {len(wav_files)}")
    else:
        print(f"✗ {dir_name:25} - {description}")
        print(f"  Chemin attendu: {full_path}")
        print(f"  RÉPERTOIRE NON TROUVÉ")

# Résumé
print("\n" + "="*70)
print("RÉSUMÉ:")
print("="*70 + "\n")

if missing_packages:
    print(f"⚠ {len(missing_packages)} package(s) manquant(s):")
    for pkg in missing_packages:
        print(f"  - {pkg}")
    print("\nInstallez les dépendances avec:")
    print("  pip install -r requirements.txt")
else:
    print("✓ Tous les packages Python sont installés!")

print("\nPrêt à utiliser le script si:")
print("  1. Tous les packages ci-dessus sont installés ✓")
print("  2. FFmpeg est installé et dans le PATH ✓")
print("  3. Les répertoires d'entrée existent et contiennent des fichiers .wav ✓")

print("\n" + "="*70 + "\n")

# Résumé final
if not missing_packages:
    print("✓ L'environnement semble correctement configuré!")
    print("\nPour démarrer le traitement, exécutez:")
    print("  python process_vowels.py")
else:
    print("✗ Veuillez installer les packages manquants d'abord.")
    print("\nCommande recommandée:")
    print("  pip install -r requirements.txt")

print()
