"""Examen sur des scènes jamais utilisées pour apprendre, et repérage des erreurs.

  evaluate.py exam      note le système complet -> data/eval.json
  evaluate.py mistakes  liste les découpes d'entraînement mal reconnues -> data/mistakes.json
"""
import json
import random
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

import common as C
import hardware
from build_index import embed
from scan import Scanner

EVAL = C.DATA_DIR / "eval.json"


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def scenes(root, split="train"):
    """{scène: [(chemin image, vérité)]} dans l'ordre des frames."""
    out = defaultdict(list)
    for meta in sorted((root / "meta" / split).glob("*.json")):
        out[meta.stem.split("_f")[0]].append(
            (root / "images" / split / f"{meta.stem}.jpg", json.loads(meta.read_text(encoding="utf-8"))))
    return out


def same_shape(parts, a, b):
    return a == b or (parts[a]["ldraw"] is not None and parts[a]["ldraw"] == parts.get(b, {}).get("ldraw"))


TWIN_MAX_PX = 48  # en dessous, les détails (tenons, dessous) qui départagent deux pièces miroir sont illisibles


def mirror_twins(parts, a, b):
    """Pièces gauche/droite : même silhouette au miroir près, départagées seulement par les détails."""
    def base(p):
        return (parts.get(p, {}).get("name") or "").replace(" Left", " #").replace(" Right", " #")
    return a != b and " #" in base(a) and base(a) == base(b)


def exam():
    scanner = Scanner()
    total = correct = found = colors = false_tracks = tolerated = 0
    piles = Counter()  # pièces clipsées dans une pile : total, trouvées, justes
    for name, frames in scenes(C.BENCH_DIR).items():
        images = [read_image(p) for p, _ in frames]
        H, W = images[0].shape[:2]
        result = scanner.scan(images, conf=0.25, min_hits=min(3, len(images)))
        side = C.BENCH_DIR / "assembled" / f"{name}.json"
        piled = set(json.loads(side.read_text(encoding="utf-8"))) if side.exists() else set()
        truth, seen = {}, Counter()
        votes = Counter()
        for f, (_, meta) in enumerate(frames):
            for inst, part, color, x0, y0, x1, y1 in meta:
                truth[inst] = (part, str(color))
                seen[inst] += 1
                box = (x0 * W, y0 * H, x1 * W, y1 * H)
                for t in result["tracks"]:
                    if str(f) in t["boxes"] and iou(t["boxes"][str(f)], box) >= 0.5:
                        votes[inst, t["id"]] += 1
        used_i, used_t = set(), set()
        for (inst, tid), _ in votes.most_common():  # association un pour un
            if inst in used_i or tid in used_t:
                continue
            used_i.add(inst)
            used_t.add(tid)
            if seen[inst] >= 3:
                t = result["tracks"][tid]
                found += 1
                ok = same_shape(scanner.parts, truth[inst][0], t["part"])
                correct += ok
                if inst in piled:
                    piles["found"] += 1
                    piles["correct"] += ok
                # Indulgence : jumeaux miroir vus trop petits sur toutes les images de la vidéo.
                biggest = max(max(b[2] - b[0], b[3] - b[1]) for b in t["boxes"].values())
                tolerated += (not ok and biggest < TWIN_MAX_PX
                              and mirror_twins(scanner.parts, truth[inst][0], t["part"]))
                colors += ok and str(t["color_id"]) == truth[inst][1]
        total += sum(1 for i in truth if seen[i] >= 3)
        piles["total"] += sum(1 for i in truth if seen[i] >= 3 and i in piled)
        false_tracks += len(result["tracks"]) - len(used_t)
        print(f"  {name} : {correct}/{total} justes jusqu'ici", flush=True)
    n = max(total, 1)
    report = {"pieces": total, "score": correct / n, "found": found / n,
              "color": colors / n, "false_tracks": false_tracks,
              "tolerant": (correct + tolerated) / n}
    if piles["total"]:
        report["piles"] = {"pieces": piles["total"], "score": piles["correct"] / piles["total"],
                           "found": piles["found"] / piles["total"]}
    EVAL.write_text(json.dumps(report), encoding="utf-8")
    print(f"EXAMEN : {report['score']:.1%} de pièces justes ({correct}/{total}), "
          f"{report['found']:.1%} trouvées, {report['color']:.1%} justes avec la couleur, "
          f"{false_tracks} détection(s) en trop ; {report['tolerant']:.1%} en acceptant les jumeaux "
          f"miroir trop petits pour être départagés")
    if piles["total"]:
        print(f"  dont pièces clipsées : {report['piles']['score']:.1%} justes, {report['piles']['found']:.1%} "
              f"trouvées ({piles['total']} pièces)")


def mistakes(limit=20000):
    scanner = Scanner()
    crops = [p for p in C.SYNTH_CROPS.rglob("*.jpg")]
    random.Random(0).shuffle(crops)
    crops = crops[:limit]
    wrong = []
    size = hardware.inference_batch(hardware.gpus())
    for start in range(0, len(crops), 256):
        batch = crops[start:start + 256]
        images = [cv2.cvtColor(read_image(p), cv2.COLOR_BGR2RGB) for p in batch]
        for path, vec in zip(batch, embed(scanner.embedder, images, size)):
            res = scanner.index.search(vec, 4)
            # La découpe est peut-être elle-même dans l'index : on ignore ce jumeau parfait.
            label = next((scanner.labels[int(k)] for k, d in zip(res.keys, res.distances) if d > 1e-3),
                         scanner.labels[int(res.keys[0])])
            if not same_shape(scanner.parts, path.parent.name, label):
                wrong.append(str(path))
    C.MISTAKES.write_text(json.dumps(wrong), encoding="utf-8")
    print(f"Erreurs repérées : {len(wrong)}/{len(crops)} découpes, elles seront retravaillées en priorité")


if __name__ == "__main__":
    {"exam": exam, "mistakes": mistakes}[sys.argv[1]]()
