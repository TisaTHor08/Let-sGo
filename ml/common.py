"""Chemins partagés. Bibliothèque standard uniquement (importé aussi par Blender)."""
import json
import os
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ML_DIR.parent
DATA_DIR = Path(os.environ.get("BRICK_DATA") or ML_DIR / "data").resolve()

CATALOG_DB = PROJECT_DIR / "catalog.db"
REBRICKABLE_CACHE = PROJECT_DIR / "cache"

TOOLS_DIR = DATA_DIR / "tools"
LDRAW_DIR = DATA_DIR / "ldraw"
WEIGHTS_DIR = DATA_DIR / "weights"
MANIFEST = DATA_DIR / "parts.json"
SCENES_DIR = DATA_DIR / "scenes"
REFS_DIR = DATA_DIR / "refs"
RUNS_DIR = DATA_DIR / "runs"
# Pendant un réentraînement, les nouveaux modèles sont écrits à part puis mis en service d'un bloc.
MODELS_DIR = Path(os.environ.get("BRICK_MODELS") or DATA_DIR / "models").resolve()
SCANS_DIR = DATA_DIR / "scans"
REAL_DIR = DATA_DIR / "real"
REAL_CROPS = REAL_DIR / "crops"
REAL_FRAMES = REAL_DIR / "frames"

DETECTOR_ONNX = MODELS_DIR / "detector.onnx"
EMBEDDER_PT = MODELS_DIR / "embedder.pt"
EMBEDDER_ONNX = MODELS_DIR / "embedder.onnx"
EMBEDDER_BACKBONE = MODELS_DIR / "embedder.backbone"  # architecture de embedder.pt
INDEX_FILE = MODELS_DIR / "parts.usearch"
INDEX_META = MODELS_DIR / "parts.index.json"
HEAD_FILE = MODELS_DIR / "parts.head.npy"     # classifieur : une direction par pièce apprise
HEAD_META = MODELS_DIR / "parts.head.json"
STUDS_FILE = MODELS_DIR / "parts.studs.npz"  # tête « compter les tenons » de l'encodeur
# Second étage : tranche entre les 5 premiers candidats de l'encodeur (découpes plus fines).
RERANK_ONNX = MODELS_DIR / "rerank.onnx"
RERANK_HEAD = MODELS_DIR / "rerank.head.npy"
RERANK_META = MODELS_DIR / "rerank.head.json"
RERANK_STUDS = MODELS_DIR / "rerank.studs.npz"

MANIFEST_VERSION = 2
GEN_VERSION = 2  # à augmenter quand le contenu des scènes change : elles sont alors régénérées

BENCH_DIR = DATA_DIR / "bench"        # examen : jamais utilisé pour apprendre
HARD_DIR = DATA_DIR / "hard"          # la scène difficile filmée dans la vidéo de progression
SYNTH_CROPS = DATA_DIR / "synth"      # pièces découpées dans les scènes d'entraînement
SYNTH_VAL = DATA_DIR / "synth-val"
PROGRESS_DIR = DATA_DIR / "progress"
MISTAKES = DATA_DIR / "mistakes.json"

BACKBONES = {
    "dinov2": "vit_small_patch14_dinov2.lvd142m",
    "dinov2b": "vit_base_patch14_dinov2.lvd142m",
    "convnext": "convnext_tiny.fb_in22k",
}
IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_manifest():
    if not MANIFEST.exists():
        raise SystemExit("parts.json introuvable : lance d'abord `brick.py assets`.")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


PIECES_FILE = DATA_DIR / "state" / "pieces"


def pieces_limit():
    """Nombre de pièces apprises (0 = toutes), choisi par `LANCER.bat --pieces N` et retenu."""
    try:
        return int(PIECES_FILE.read_text())
    except (OSError, ValueError):
        return 0


def active_parts():
    """Les pièces apprises : les N premières (les plus utiles) qui ont une géométrie LDraw,
    dans le même ordre que `generate_scene.py --max-parts N`."""
    parts = load_manifest()["parts"]
    n = pieces_limit()
    if not n:
        return set(parts)
    return set([k for k, v in parts.items() if v.get("ldraw")][:n])


def part_images():
    """(id, rendus seuls, découpes de scènes, photos réelles) pour chaque pièce de la liste.
    Les dossiers d'anciennes listes sont ignorés."""
    for part in sorted(active_parts()):
        folder = REFS_DIR / part
        renders = sorted(folder.glob("*.jpg")) if (folder / ".done").exists() else []
        synth = sorted((SYNTH_CROPS / part).glob("*.jpg"))
        real = sorted((REAL_CROPS / part).glob("*.jpg"))
        if renders or real:
            yield part, renders, synth, real
