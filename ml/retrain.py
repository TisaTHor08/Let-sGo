"""Un cycle de réentraînement avec les corrections : détecteur, encodeur, index, mise en service.
Chaque étape est mémorisée : relancé après une coupure, le cycle reprend où il en était."""
import os
import shutil
import subprocess
import sys

import common as C
from learn import read_json, write_json

STATE = C.DATA_DIR / "retrain.json"
ESSAI = os.environ.get("BRICK_ESSAI") == "1"


def in_progress():
    return (read_json(STATE) or {}).get("active", False)


def possible():
    """Sans les vues de référence (modèle téléchargé), réentraîner réduirait le modèle
    aux seules pièces corrigées : on l'interdit."""
    if not C.INDEX_META.exists():
        return False
    known = len(set(read_json(C.INDEX_META)))
    return sum(1 for _ in C.REFS_DIR.glob("*/.done")) >= known // 2


def start():
    state = read_json(STATE) or {"cycle": 0}
    if not state.get("active"):
        write_json(STATE, {"cycle": state["cycle"] + 1, "active": True, "done": []})


def run(on_step):
    state = read_json(STATE)
    n = state["cycle"]
    staging = C.DATA_DIR / "models-next"
    staging.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "BRICK_MODELS": str(staging), "BRICK_DATA": str(C.DATA_DIR)}
    log = C.DATA_DIR / "retrain.log"

    def script(name, *args):
        with open(log, "a", encoding="utf-8") as out:
            code = subprocess.call([sys.executable, str(C.ML_DIR / name), *map(str, args)],
                                   env=env, stdout=out, stderr=subprocess.STDOUT)
        if code:
            raise RuntimeError(f"{name} a échoué (détails dans {log})")

    def detector():
        if not any((C.REAL_FRAMES / "images").glob("*.jpg")):
            return  # aucune image entièrement encadrée : le détecteur reste tel quel
        init = C.MODELS_DIR / "detector.pt"
        if not init.exists():
            init = C.RUNS_DIR / "detector" / "weights" / "best.pt"
        small = ["--epochs", 2, "--batch", 4, "--imgsz", 320, "--workers", 0] if ESSAI else ["--epochs", 15]
        script("train_detector.py", "--name", f"detector_cycle{n}", "--init", init, *small)

    def embedder():
        # Affinage : 6 rendus par pièce suffisent et gardent un cycle raisonnable.
        small = ["--epochs", 2, "--batch", 8, "--workers", 0] if ESSAI else ["--epochs", 4, "--views", 6]
        script("train_embedder.py", "--name", f"embedder_cycle{n}",
               "--init", C.MODELS_DIR / "embedder.pt", "--lr", "1e-5", *small)

    def index():
        script("build_index.py")

    def publish():
        backup = C.DATA_DIR / "models-versions" / f"avant-cycle-{n}"
        if not backup.exists():
            tmp = backup.with_name(backup.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(C.MODELS_DIR, tmp)
            os.replace(tmp, backup)
        for f in staging.iterdir():
            if f.is_file() and f.suffix != ".tmp":
                shutil.copy2(f, C.MODELS_DIR / (f.name + ".tmp"))
                os.replace(C.MODELS_DIR / (f.name + ".tmp"), C.MODELS_DIR / f.name)

    steps = [("detector", "Réentraînement du détecteur", detector),
             ("embedder", "Réentraînement de la reconnaissance", embedder),
             ("index", "Reconstruction de l'index", index),
             ("publish", "Mise en service", publish)]
    for i, (key, title, fn) in enumerate(steps):
        if key in state["done"]:
            continue
        on_step(int(100 * i / len(steps)), title)
        fn()
        state["done"].append(key)
        write_json(STATE, state)
    shutil.rmtree(staging)
    write_json(C.REAL_DIR / "pending.json", 0)
    write_json(STATE, {"cycle": n, "active": False})
