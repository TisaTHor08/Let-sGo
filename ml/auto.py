"""Clé en main : génère, entraîne, puis recommence (scènes neuves + correction automatique
des erreurs) jusqu'à atteindre l'objectif à l'examen.
Peut être coupé à tout moment ; relancé, il reprend où il en était."""
import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import common as C
import hardware
import share
from fetch_assets import find_blender

STATE = C.DATA_DIR / "state"
LOOP = C.DATA_DIR / "loop.json"
LOGS = C.DATA_DIR / "logs"


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)


def keep_awake():
    if sys.platform == "win32":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, levé à la fin du process
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def run(args, attempts=4):
    """Une commande brick.py, relancée en cas de plantage (chaque étape sait reprendre)."""
    for attempt in range(1, attempts + 1):
        if subprocess.call([sys.executable, str(C.ML_DIR / "brick.py"), *map(str, args)]) == 0:
            return
        if attempt < attempts:
            print(f"\n  L'étape s'est arrêtée sur une erreur. Nouvel essai ({attempt + 1}/{attempts}) "
                  "dans 10 s, en reprenant où elle en était...", flush=True)
            time.sleep(10)
    raise SystemExit("\nÉchec après plusieurs essais. L'erreur est affichée plus haut.\n"
                     "Ce qui est déjà fait est conservé.")


def generate(mode, extra, jobs, count_done, attempts=4):
    """Lance `jobs` Blender en parallèle, chacun sur sa part du travail."""
    LOGS.mkdir(parents=True, exist_ok=True)
    exe = find_blender()
    cards = hardware.render_slots(hardware.gpus(), hardware.ram_gb(), hardware.cpus())
    for attempt in range(1, attempts + 1):
        logs = [LOGS / f"blender-{mode}-{i}.log" for i in range(jobs)]
        procs = [subprocess.Popen(
            [str(exe), "-b", "--factory-startup", "--python-exit-code", "1",
             "-P", str(C.ML_DIR / "blender" / "generate_scene.py"), "--", mode,
             *map(str, extra), "--shard", f"{i}/{jobs}"],
            stdout=open(log, "w", encoding="utf-8", errors="replace"), stderr=subprocess.STDOUT,
            # Le rendu est sur le GPU : le CPU reste aux autres programmes de la machine.
            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            # Plusieurs cartes : chaque Blender n'en voit qu'une.
            env={**os.environ, "PYTHONIOENCODING": "utf-8",
                 **({"CUDA_VISIBLE_DEVICES": cards[i % len(cards)]} if cards[i % len(cards)] else {})})
            for i, log in enumerate(logs)]
        started, first, last_print = time.time(), count_done(), 0
        try:
            while any(p.poll() is None for p in procs):
                time.sleep(2)
                if time.time() - last_print >= 30:
                    last_print = time.time()
                    done, goal = count_done(), count_done.goal
                    eta = ""
                    if done > first:
                        eta = f", reste environ {(time.time() - started) / (done - first) * (goal - done) / 3600:.1f} h"
                    print(f"    {done}/{goal} ({jobs} Blender en parallèle{eta})", flush=True)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
        failed = [i for i, p in enumerate(procs) if p.returncode]
        if not failed:
            return
        tail = logs[failed[0]].read_text(encoding="utf-8", errors="replace")[-1500:]
        print(f"\n  Blender a planté (essai {attempt}/{attempts}). Fin du journal :\n{tail}", flush=True)
        jobs = max(1, jobs - 1)  # souvent un manque de mémoire : on en lance moins
    raise SystemExit("\nLa génération échoue de façon répétée. Ce qui est déjà fait est conservé.")


class Counter:
    def __init__(self, folder, pattern, goal):
        self.folder, self.pattern, self.goal = folder, pattern, goal

    def __call__(self):
        return sum(1 for p in self.folder.glob(self.pattern) if p.suffix != ".try")


class Settings:
    def from_online(self):
        """Après --continuer : repartir du détecteur téléchargé plutôt que de zéro."""
        weights = C.MODELS_DIR / "detector.pt"
        return ["--init", weights] if (STATE / "en_ligne").exists() and weights.exists() else []

    def __init__(self, a):
        essai = self.essai = a.essai
        self.device = "cpu" if a.cpu else ("auto" if essai else "gpu")
        self.jobs = a.jobs or len(hardware.render_slots(hardware.gpus(), hardware.ram_gb(), hardware.cpus()))
        # --pieces est retenu d'un lancement à l'autre (LANCER.bat sans option reprend le même choix).
        pieces = a.pieces if a.pieces is not None else (8 if essai else C.pieces_limit())
        limit = ["--max-parts", pieces] if pieces else []
        common = ["--device", self.device, *limit]
        if essai:
            small = ["--width", 384, "--height", 216, "--samples", 4, "--min-objects", 8, "--max-objects", 12]
            self.scene = [*common, *small, "--frames", 6]
            self.bench = [*common, *small, "--frames", 6]
            self.hard = [*common, *small, "--frames", 6, "--hard"]
            self.refs = [*common, "--views", 6, "--width", 128, "--height", 128, "--samples", 4]
            self.scenes, self.extra, self.bench_scenes = 10, 10, 2
            self.detector = ["--epochs", 4, "--batch", 4, "--imgsz", 320, "--workers", 0]
            self.detector_more = ["--epochs", 2, "--batch", 4, "--imgsz", 320, "--workers", 0]
            self.embedder = ["--batch", 8, "--workers", 0, "--snapshots", 4]
            self.epochs, self.more_epochs = 3, 2
            self.rerank = []
        else:
            # Scènes chargées et tirage équilibré : chaque pièce doit être vue souvent
            # « comme à la caméra », sinon l'encodeur n'apprend que les rendus propres.
            self.scene = [*common, "--min-objects", 40, "--max-objects", 65, "--balanced", 0.7, "--stacks", "2,5"]
            self.bench = [*common, "--frames", 12]
            self.hard = [*common, "--hard", "--min-objects", 24, "--max-objects", 32]
            self.refs = [*common, "--views", 24]
            self.scenes, self.extra, self.bench_scenes = 800, 600, 30
            self.detector = []
            self.detector_more = ["--epochs", 10]
            # DINOv2-base : 4 fois plus de paramètres que la version small, plafonnée vers 67 %.
            # Régularisé (blocs sautés au hasard, premiers blocs presque figés, poids pénalisés) :
            # sans cela il apprend ses scènes par cœur dès la 8e passe.
            self.embedder = ["--backbone", "dinov2b", "--batch", 96, "--snapshots", 10, "--workers", 8,
                             "--drop-path", 0.15, "--layer-decay", 0.75, "--weight-decay", 0.05, "--lr", 1e-4]
            self.epochs, self.more_epochs = 10, 4
            # Second étage : mêmes pièces vues en 336 px, appris à séparer chaque pièce de ses
            # 5 sosies les plus proches ; il part du premier étage qui vient d'être entraîné.
            self.rerank = ["train", "embedder", "--role", "rerank", "--backbone", "dinov2b", "--imgsz", 336,
                           "--batch", 40, "--workers", 8, "--epochs", 3, "--lr", 3e-5, "--hard-k", 5,
                           "--hard-weight", 1.0, "--drop-path", 0.15, "--layer-decay", 0.75,
                           "--weight-decay", 0.05]
        self.pieces = pieces
        self.n_refs = min(pieces or 10**9,
                          sum(1 for v in C.load_manifest()["parts"].values() if v.get("ldraw")))


def cuda_available():
    code = "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)"
    return subprocess.call([sys.executable, "-c", code]) == 0


def scenes_step(s, count, start=0):
    done = Counter(C.SCENES_DIR / "done", "*", start + count)
    generate("scenes", [*s.scene, "--start", start, "--count", count], s.jobs, done)


def embedder_args(s, name, epochs, init):
    args = ["train", "embedder", *s.embedder, "--name", name, "--epochs", epochs]
    return args + (["--init", C.EMBEDDER_PT] if init else [])


def base_steps(s):
    return [
        ("scenes", "Scènes synthétiques (avec translucides et assemblages)", lambda: scenes_step(s, s.scenes)),
        ("bench", "Scènes d'examen (jamais utilisées pour apprendre)", lambda: generate(
            "scenes", [*s.bench, "--root", C.BENCH_DIR, "--seed", 7777, "--count", s.bench_scenes],
            min(s.jobs, s.bench_scenes), Counter(C.BENCH_DIR / "done", "*", s.bench_scenes))),
        ("hard", "Scène difficile de la vidéo", lambda: generate(
            "scenes", [*s.hard, "--root", C.HARD_DIR, "--seed", 4242, "--count", 1],
            1, Counter(C.HARD_DIR / "done", "*", 1))),
        ("refs", "Vues de référence des pièces", lambda: generate(
            "refs", s.refs, s.jobs, Counter(C.REFS_DIR, "*/.done", s.n_refs))),
        ("crops", "Découpe des pièces dans les scènes", lambda: run(["crops"])),
        ("detector", "Entraînement du détecteur", lambda: run(["train", "detector", *s.detector, *s.from_online()])),
        ("embedder", "Entraînement de la reconnaissance",
         lambda: run(embedder_args(s, "embedder", s.epochs, C.EMBEDDER_PT.exists()))),
        ("index", "Index de recherche", lambda: run(["index"])),
    ]


def improve(s, target, max_rounds):
    """Examen ; tant que l'objectif n'est pas atteint : nouvelles scènes, correction
    automatique des erreurs (la vérité est connue), réentraînement."""
    state = read_json(LOOP, {"round": 0, "done": [], "history": []})

    def step(name, action):
        if name not in state["done"]:
            action()
            state["done"].append(name)
            write_json(LOOP, state)

    def exam():
        run(["evaluate", "exam"])
        state["history"].append({"round": state["round"], **read_json(C.DATA_DIR / "eval.json", {})})

    def train_round(r):
        """Le travail du tour r ; relancé après une coupure, il reprend à l'étape interrompue."""
        history = [h for h in state["history"] if h["round"] < r]
        last = history[-1]
        # Nombre de tours récents sans progrès d'au moins un point.
        best_before = max((h["score"] for h in history[:-3]), default=0)
        stuck = len(history) > 3 and max(h["score"] for h in history[-3:]) < best_before + 0.01
        if stuck:
            print("    Le score stagne. Je continue (plus d'epochs) ; pour un objectif atteignable plus vite, "
                  "ferme la fenêtre et relance avec moins de pièces : LANCER.bat --pieces 500")
        epochs = s.more_epochs * (3 if stuck else 1)
        print(f"\n{'=' * 64}\nTour d'amélioration {r}   ({time.strftime('%H:%M')})\n{'=' * 64}", flush=True)
        if "scene_start" not in state:
            done = [int(p.name) for p in (C.SCENES_DIR / "done").glob("*") if p.name.isdigit()]
            state["scene_start"] = max(done, default=s.scenes - 1) + 1
            write_json(LOOP, state)
        step("scenes", lambda: scenes_step(s, s.extra, state["scene_start"]))
        step("crops", lambda: run(["crops"]))
        step("mistakes", lambda: run(["evaluate", "mistakes"]))
        # Réentraînement complet depuis les poids préentraînés, sur toutes les scènes (nouvelles
        # comprises) : affiner un modèle déjà spécialisé le fait apprendre par cœur sans progrès.
        step("embedder", lambda: run(embedder_args(s, f"embedder_r{r}", s.epochs, False)))
        step("index", lambda: run(["index"]))
        if s.rerank:
            step("rerank", lambda: run([*s.rerank, "--name", f"rerank_r{r}", "--init", C.EMBEDDER_PT]))
        step("balance", lambda: run(["evaluate", "balance"]))
        # Priorité à la justesse de ce qui est vu : le détecteur n'est réentraîné qu'un tour sur trois.
        if r % 3 == 0:
            step("detector", lambda: run(["train", "detector", *s.detector_more, "--name", f"detector_r{r}",
                                          "--init", C.MODELS_DIR / "detector.pt"]))
        # Travail fini : l'examen de ce tour peut avoir lieu.
        state["done"] = []
        write_json(LOOP, state)

    while True:
        r = state["round"]
        # Pas encore d'examen pour ce tour : son entraînement n'est pas terminé (coupure).
        if r > 0 and not any(h["round"] == r for h in state["history"]):
            train_round(r)
        step("exam", exam)
        history = state["history"]
        last = history[-1]
        curve = " -> ".join(f"{h['score']:.0%}" for h in history[-8:])
        print(f"\n>>> Tour {r} : {last['score']:.1%} justes à l'examen (objectif {target:.0%}).  {curve}", flush=True)
        run(["video"])
        if not s.essai:
            step("publish", publish_if_owner)
            step("showcase", showcase_if_owner)
        if last["score"] >= target:
            return
        if max_rounds and r >= max_rounds:
            print("Nombre de tours demandé atteint.")
            return
        state.update(round=r + 1, done=[])
        state.pop("scene_start", None)
        write_json(LOOP, state)


def publish_if_owner():
    """Envoie le modèle sur GitHub si ce PC en a le droit ; un échec n'arrête jamais l'entraînement."""
    try:
        if share.can_publish():
            share.publish()
        else:
            print("    (Modèle non publié : lance PUBLIER.bat une fois pour l'envoyer sur GitHub.)")
    except (Exception, SystemExit) as e:
        print(f"    Publication sur GitHub remise au prochain tour : {e}")


def showcase_if_owner():
    """Aperçus annotés + score dans le README, poussés sur GitHub ; un échec n'arrête rien."""
    try:
        if share.can_publish():
            subprocess.call([sys.executable, str(C.ML_DIR / "brick.py"), "showcase", "--push"])
    except Exception as e:
        print(f"    README non mis à jour ce tour-ci : {e}")


def invalidate(s):
    """Refait ce qui dépend d'un générateur ou d'une liste de pièces qui ont changé."""
    version = STATE / "gen_version"
    old = version.read_text() if version.exists() else ""
    if old != str(C.GEN_VERSION):
        if C.SCENES_DIR.exists() or C.REFS_DIR.exists():
            print("Le générateur a changé : les scènes et les vues sont régénérées "
                  "(tes corrections de vidéos réelles sont conservées).")
        for folder in (C.SCENES_DIR, C.REFS_DIR, C.RUNS_DIR, C.BENCH_DIR, C.HARD_DIR,
                       C.SYNTH_CROPS, C.SYNTH_VAL, C.PROGRESS_DIR):
            shutil.rmtree(folder, ignore_errors=True)
        for f in [*STATE.glob("*.done"), LOOP, C.MISTAKES, C.DATA_DIR / "crops_done.txt"]:
            f.unlink(missing_ok=True)
        version.write_text(str(C.GEN_VERSION))
    parts = C.load_manifest()["parts"]
    text = ";".join(f"{k}={v.get('ldraw')}" for k, v in sorted(parts.items())) + f"|{s.pieces}"
    signature = hashlib.sha256(text.encode()).hexdigest()
    previous = STATE / "parts_signature"
    if previous.exists() and previous.read_text() != signature:
        print("La liste des pièces a changé : références, reconnaissance et examen sont refaits.")
        for key in ("refs", "crops", "embedder", "index", "bench", "hard"):
            (STATE / f"{key}.done").unlink(missing_ok=True)
        # L'examen ne doit contenir que des pièces apprises.
        for folder in (C.BENCH_DIR, C.HARD_DIR, C.PROGRESS_DIR):
            shutil.rmtree(folder, ignore_errors=True)
        LOOP.unlink(missing_ok=True)
        C.MISTAKES.unlink(missing_ok=True)
    previous.write_text(signature)
    C.PIECES_FILE.write_text(str(s.pieces))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objectif", type=float, default=80, help="%% de pièces justes à l'examen")
    ap.add_argument("--pieces", type=int, default=None,
                    help="se limiter aux N pièces les plus utiles (0 = toutes) ; retenu pour les lancements suivants")
    ap.add_argument("--jobs", type=int, default=0, help="Blender en parallèle (0 = automatique)")
    ap.add_argument("--max-tours", type=int, default=0, help="0 = sans limite")
    ap.add_argument("--continuer", action="store_true", help="améliorer un modèle téléchargé")
    ap.add_argument("--depuis-zero", action="store_true", help="ignorer le modèle publié sur GitHub")
    ap.add_argument("--essai", action="store_true", help="version miniature, pour tester la chaîne")
    ap.add_argument("--cpu", action="store_true", help="accepter de tourner sans GPU")
    a = ap.parse_args()

    STATE.mkdir(parents=True, exist_ok=True)
    if read_json(C.MANIFEST, {}).get("version") != C.MANIFEST_VERSION:
        print("\nConstruction de la liste des pièces...", flush=True)
        run(["assets"])

    # Installation neuve : inutile de réentraîner si un modèle est déjà publié.
    fresh = not any(STATE.glob("*.done")) and not C.DETECTOR_ONNX.exists()
    if fresh and not (a.essai or a.depuis_zero) and share.pull():
        (STATE / "en_ligne").touch()
    if (STATE / "en_ligne").exists() and not (a.continuer or any(STATE.glob("*.done"))):
        print("\nModèle prêt à l'emploi : lance TESTER.bat.\n"
              "Pour l'améliorer toi-même (plusieurs heures de calcul) : LANCER.bat --continuer")
        return

    if not a.cpu and not a.essai and not cuda_available():
        raise SystemExit(
            "\nPyTorch ne voit aucun GPU NVIDIA. Je m'arrête plutôt que de tourner des jours en CPU.\n"
            "  - Vérifie que `nvidia-smi` répond (pilote NVIDIA installé)\n"
            "  - Si le pilote a été installé après coup : supprime ml\\.venv et relance LANCER.bat\n"
            "  - Pour forcer le CPU : LANCER.bat --cpu")

    keep_awake()
    free = shutil.disk_usage(C.DATA_DIR).free / 2**30
    if free < 30:
        print(f"Attention : seulement {free:.0f} Go libres sur le disque.")
    s = Settings(a)
    invalidate(s)
    todo = base_steps(s)
    print(f"Machine : {hardware.describe()}")
    print(f"{s.n_refs} pièces à apprendre, {s.jobs} Blender en parallèle")
    for n, (key, title, action) in enumerate(todo, 1):
        marker = STATE / f"{key}.done"
        head = f"[{n}/{len(todo)}] {title}"
        if marker.exists():
            print(f"{head} : déjà fait")
            continue
        print(f"\n{'=' * 64}\n{head}   ({time.strftime('%H:%M')})\n{'=' * 64}", flush=True)
        action()
        marker.touch()

    improve(s, a.objectif / 100, a.max_tours)
    print(f"\nTerminé. Modèles dans {C.MODELS_DIR}\n"
          "Vidéo de progression : PROGRESSION.mp4\nTester : TESTER.bat")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nInterrompu. Relance LANCER.bat pour reprendre.")
