"""Modèles entraînés partagés via une Release GitHub.

  share.py publish   envoie les modèles locaux (nécessite `gh` connecté avec droit d'écriture)
  share.py pull      télécharge les modèles publiés (aucun compte nécessaire)

Seuls les modèles, la liste des pièces, le score et la vidéo de synthèse sont envoyés :
jamais les vidéos ni les photos réelles.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import common as C
from fetch_assets import download

REPO = os.environ.get("BRICK_REPO", "TisaTHor08/Let-sGo")
TAG = os.environ.get("BRICK_TAG", "modeles")
BASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}"
MODEL_FILES = ["detector.onnx", "detector.pt", "embedder.onnx", "embedder.pt",
               "parts.usearch", "parts.index.json", "parts.head.npy", "parts.head.json",
               "parts.studs.npz", "rerank.onnx", "rerank.head.npy", "rerank.head.json", "rerank.studs.npz", "balance.json"]


def gh_exe():
    return shutil.which("gh") or next(
        (p for p in [r"C:\Program Files\GitHub CLI\gh.exe"] if os.path.exists(p)), None)


def gh(*args):
    return subprocess.run([gh_exe(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")


def can_publish():
    """Vrai seulement pour quelqu'un de connecté qui peut écrire dans le dépôt."""
    if not gh_exe():
        return False
    r = gh("repo", "view", REPO, "--json", "viewerPermission", "--jq", ".viewerPermission")
    return r.returncode == 0 and r.stdout.strip() in ("ADMIN", "MAINTAIN", "WRITE")


def published_info():
    try:
        with urllib.request.urlopen(f"{BASE_URL}/info.json?t={int(time.time())}", timeout=30) as r:
            return json.load(r)
    except (urllib.error.URLError, ValueError, TimeoutError):
        return None


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(force=False):
    files = [C.MODELS_DIR / n for n in MODEL_FILES if (C.MODELS_DIR / n).exists()]
    if not (C.DETECTOR_ONNX.exists() and C.EMBEDDER_ONNX.exists() and C.INDEX_FILE.exists()):
        raise SystemExit("Pas encore de modèles complets à publier.")
    if not can_publish():
        raise SystemExit(f"Publication impossible : lance PUBLIER.bat pour te connecter à GitHub ({REPO}).")
    exam = C.DATA_DIR / "eval.json"
    score = json.loads(exam.read_text(encoding="utf-8")) if exam.exists() else {}
    pieces = len(set(json.loads(C.INDEX_META.read_text(encoding="utf-8"))))
    online = published_info()
    if not force and online and online.get("pieces") == pieces and online.get("score", 0) > score.get("score", 0):
        print(f"Le modèle en ligne est meilleur ({online['score']:.1%}) : rien n'est remplacé.")
        return
    files.append(C.MANIFEST)
    info = {"score": score.get("score", 0), "pieces": pieces, "date": time.strftime("%Y-%m-%d %H:%M"),
            "manifest_version": C.MANIFEST_VERSION,
            "files": {f.name: {"sha256": sha256(f), "size": f.stat().st_size} for f in files}}
    title = f"Modèles entraînés : {info['score']:.0%} à l'examen, {pieces} pièces"
    notes = (f"Mis à jour le {info['date']}. `LANCER.bat` les télécharge automatiquement sur une "
             "installation neuve.\n\nScore mesuré sur des scènes synthétiques, pas sur de vraies vidéos.")
    if gh("release", "view", TAG, "--repo", REPO).returncode:
        extra = [] if TAG == "modeles" else ["--prerelease"]
        r = gh("release", "create", TAG, "--repo", REPO, "--title", title, "--notes", notes, *extra)
    else:
        r = gh("release", "edit", TAG, "--repo", REPO, "--title", title, "--notes", notes)
    if r.returncode:
        raise SystemExit("GitHub a refusé la release : " + r.stderr.strip())
    with tempfile.TemporaryDirectory() as tmp:
        info_path = Path(tmp) / "info.json"
        info_path.write_text(json.dumps(info), encoding="utf-8")
        video = next((p for p in (C.PROJECT_DIR / "PROGRESSION.mp4", C.DATA_DIR / "PROGRESSION.mp4")
                      if p.exists()), None)
        # info.json en dernier : tant qu'il n'est pas à jour, personne ne prend un mélange.
        for f in [*files, *([video] if video else []), info_path]:
            print(f"  envoi de {f.name} ({f.stat().st_size >> 20} Mo)", flush=True)
            r = gh("release", "upload", TAG, str(f), "--repo", REPO, "--clobber")
            if r.returncode:
                raise SystemExit("Envoi interrompu : " + r.stderr.strip())
    print(f"Publié : https://github.com/{REPO}/releases/tag/{TAG}")


def pull():
    info = published_info()
    if not info or info.get("manifest_version") != C.MANIFEST_VERSION:
        return False
    print(f"Modèle déjà entraîné trouvé en ligne ({info['score']:.1%} à l'examen, {info['pieces']} pièces, "
          f"{info['date']}).", flush=True)
    staging = C.DATA_DIR / "download"
    shutil.rmtree(staging, ignore_errors=True)
    for name, meta in info["files"].items():
        if Path(name).name != name or name not in [*MODEL_FILES, C.MANIFEST.name]:
            raise SystemExit(f"Fichier inattendu dans la release : {name}")
        path = download(f"{BASE_URL}/{name}", staging / name)
        if sha256(path) != meta["sha256"]:
            raise SystemExit(f"{name} est corrompu ou la publication est en cours : réessaie plus tard.")
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in info["files"]:
        os.replace(staging / name, C.MANIFEST if name == C.MANIFEST.name else C.MODELS_DIR / name)
    shutil.rmtree(staging)
    return True


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "publish":
        publish(force="--force" in sys.argv)
    elif action == "pull":
        if not pull():
            raise SystemExit("Aucun modèle publié compatible pour l'instant.")
        print("Modèles installés. Lance TESTER.bat.")
    else:
        raise SystemExit(__doc__)
