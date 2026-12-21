"""Dimensions physiques de chaque pièce (mm), lues dans la géométrie LDraw : la découpe carrée
fait perdre la taille réelle, ces mesures servent à départager les longueurs voisines."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

LDU_MM = 0.4
SIZES = C.DATA_DIR / "part_sizes_v2.json"  # [longueur, largeur, épaisseur (mm), hauteur en plaques]


def library():
    # Le chargeur LDraw de Blender, sans Blender (il ne dépend que de pathlib).
    src = (Path(__file__).parent / "blender" / "generate_scene.py").read_text(encoding="utf-8")
    start = src.index("class LDrawLibrary")
    end = src.index("\ndef ", start)
    ns = {"Path": Path}
    exec(src[start:end], ns)
    return ns["LDrawLibrary"](C.LDRAW_DIR)


def compute():
    lib, parts, out = library(), C.load_manifest()["parts"], {}
    for part in sorted(C.active_parts()):
        tris = lib.triangles(parts[part]["ldraw"] + ".dat")
        if not tris:
            continue
        pts = np.array([p for _, tri in tris for p in tri], np.float32)
        extent = pts.max(0) - pts.min(0)
        dims = [round(float(v), 1) for v in sorted(extent * LDU_MM, reverse=True)]
        # Hauteur en épaisseurs de plaque (axe Y de LDraw, 8 LDU par plaque, tenons compris) :
        # 1 plaque ou tuile, 3 pour une brique ; c'est elle qui trahit 3 plaques clipsées.
        plates = int(min(16, max(1, (float(extent[1]) + 2) // 8)))
        out[part] = [*dims, plates]
    SIZES.write_text(json.dumps(out), encoding="utf-8")
    return out


def load():
    return json.loads(SIZES.read_text(encoding="utf-8")) if SIZES.exists() else compute()


if __name__ == "__main__":
    sizes = compute()
    print(f"{len(sizes)} pièces mesurées -> {SIZES}")
    for p in ("3005", "3023", "3001", "3708", "3737", "2445", "91988", "3068b", "3004", "3710"):
        print(p, sizes.get(p))
