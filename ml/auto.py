"""Clé en main : enchaîne génération, entraînements et index.
Peut être coupé à tout moment ; relancé, il reprend où il en était."""
import argparse
import ctypes
import shutil
import subprocess
import sys
import time

import common as C

STATE = C.DATA_DIR / "state"


def steps(essai, device):
    dev = ["--device", device]
    if essai:
        return [
            ("scenes", "Scènes synthétiques", ["generate", "scenes", *dev, "--count", "10", "--frames", "6",
             "--width", "384", "--height", "216", "--samples", "4", "--max-parts", "8",
             "--min-objects", "8", "--max-objects", "12"]),
            ("refs", "Vues de référence des pièces", ["generate", "refs", *dev, "--max-parts", "8",
             "--views", "6", "--width", "128", "--height", "128", "--samples", "4"]),
            ("detector", "Entraînement du détecteur", ["train", "detector", "--epochs", "4",
             "--batch", "4", "--imgsz", "320", "--workers", "0"]),
            ("embedder", "Entraînement de l'encodeur", ["train", "embedder", "--epochs", "4",
             "--batch", "8", "--workers", "0"]),
            ("index", "Index de recherche", ["index"]),
        ]
    return [
        ("scenes", "Scènes synthétiques", ["generate", "scenes", *dev, "--count", "800"]),
        ("refs", "Vues de référence des pièces", ["generate", "refs", *dev, "--views", "24"]),
        ("detector", "Entraînement du détecteur", ["train", "detector"]),
        ("embedder", "Entraînement de l'encodeur", ["train", "embedder"]),
        ("index", "Index de recherche", ["index"]),
    ]


def keep_awake():
    if sys.platform == "win32":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, levé à la fin du process
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def cuda_available():
    code = "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)"
    return subprocess.call([sys.executable, "-c", code]) == 0


def run_step(args, attempts=4):
    for attempt in range(1, attempts + 1):
        if subprocess.call([sys.executable, str(C.ML_DIR / "brick.py"), *args]) == 0:
            return True
        if attempt < attempts:
            print(f"\n  L'étape s'est arrêtée sur une erreur. Nouvel essai ({attempt + 1}/{attempts}) "
                  "dans 10 s, en reprenant où elle en était...", flush=True)
            time.sleep(10)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--essai", action="store_true", help="version miniature, pour tester la chaîne")
    ap.add_argument("--cpu", action="store_true", help="accepter de tourner sans GPU")
    a = ap.parse_args()

    if not a.cpu and not a.essai and not cuda_available():
        raise SystemExit(
            "\nPyTorch ne voit aucun GPU NVIDIA. Je m'arrête plutôt que de tourner des jours en CPU.\n"
            "  - Vérifie que `nvidia-smi` répond (pilote NVIDIA installé)\n"
            "  - Si le pilote a été installé après coup : supprime ml\\.venv et relance LANCER.bat\n"
            "  - Pour forcer le CPU : LANCER.bat --cpu")

    keep_awake()
    STATE.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(C.DATA_DIR).free / 2**30
    if free < 20:
        print(f"Attention : seulement {free:.0f} Go libres sur le disque.")

    device = "cpu" if a.cpu else ("auto" if a.essai else "gpu")
    todo = steps(a.essai, device)
    for n, (key, title, args) in enumerate(todo, 1):
        marker = STATE / f"{key}.done"
        head = f"[{n}/{len(todo)}] {title}"
        if marker.exists():
            print(f"{head} : déjà fait")
            continue
        print(f"\n{'=' * 64}\n{head}   ({time.strftime('%H:%M')})\n{'=' * 64}", flush=True)
        if not run_step(args):
            raise SystemExit(f"\n{title} : échec après plusieurs essais. L'erreur est affichée plus haut.\n"
                             "Ce qui est déjà fait est conservé.")
        marker.touch()

    print(f"\nTout est terminé. Modèles dans {C.MODELS_DIR}\n"
          "Tester sur une vidéo : ml\\.venv\\Scripts\\python ml\\brick.py scan chemin\\video.mp4")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nInterrompu. Relance LANCER.bat pour reprendre.")
