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
from scan import Scanner, square_crop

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


COVER_CLASSES = [("peu cachées", 0.0, 0.4), ("à moitié cachées", 0.4, 0.6), ("très cachées", 0.6, 1.01)]
SIZE_CLASSES = [("< 25 px", 0, 25), ("25-50 px", 25, 50), ("50-100 px", 50, 100), ("> 100 px", 100, 1e9)]


def covered_by(box, others):
    """Part de la boîte couverte par la plus envahissante des autres pièces (vérité terrain)."""
    area = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
    best = 0.0
    for o in others:
        w, h = min(box[2], o[2]) - max(box[0], o[0]), min(box[3], o[3]) - max(box[1], o[1])
        if w > 0 and h > 0:
            best = max(best, w * h / area)
    return best


def exam():
    """Examen sur les scènes jamais vues, avec le détail de chaque erreur : non trouvée,
    boîtes du suivi (juste sur les vraies boîtes) ou reconnaissance ; par recouvrement et taille ;
    et le niveau orange (hésitation signalée)."""
    scanner = Scanner()
    total = correct = found = colors = false_tracks = tolerated = 0
    piles = Counter()  # pièces clipsées dans une pile : total, trouvées, justes
    records = []
    for name, frames in scenes(C.BENCH_DIR).items():
        images = [read_image(p) for p, _ in frames]
        H, W = images[0].shape[:2]
        result = scanner.scan(images, conf=0.25, min_hits=min(3, len(images)))
        side = C.BENCH_DIR / "assembled" / f"{name}.json"
        piled = set(json.loads(side.read_text(encoding="utf-8"))) if side.exists() else set()
        truth, seen, views = {}, Counter(), defaultdict(list)
        votes = Counter()
        for f, (_, meta) in enumerate(frames):
            boxes = {m[0]: (m[3] * W, m[4] * H, m[5] * W, m[6] * H) for m in meta}
            for inst, part, color, *_ in meta:
                truth[inst] = (part, str(color))
                seen[inst] += 1
                box = boxes[inst]
                views[inst].append((f, box, covered_by(box, [b for k, b in boxes.items() if k != inst])))
                for t in result["tracks"]:
                    if str(f) in t["boxes"] and iou(t["boxes"][str(f)], box) >= 0.5:
                        votes[inst, t["id"]] += 1
        used_i, used_t, matched = set(), set(), {}
        for (inst, tid), _ in votes.most_common():  # association un pour un
            if inst in used_i or tid in used_t:
                continue
            used_i.add(inst)
            used_t.add(tid)
            matched[inst] = tid
        rgb = None
        for inst in truth:
            if seen[inst] < 3:
                continue
            part = truth[inst][0]
            rec = {"cover": float(np.median([c for _, _, c in views[inst]])),
                   "size": max(max(b[2] - b[0], b[3] - b[1]) for _, b, _ in views[inst]),
                   "found": inst in matched, "ok": False, "cause": "non trouvée", "orange": False}
            if inst in matched:
                t = result["tracks"][matched[inst]]
                found += 1
                ok = same_shape(scanner.parts, part, t["part"])
                correct += ok
                rec.update(ok=ok, orange=t.get("orange", False),
                           in_top=any(same_shape(scanner.parts, part, p) for p, _ in t.get("candidates", [])))
                if ok:
                    rec["cause"] = None
                else:
                    # Vraies boîtes : si elles donnent la bonne pièce, la faute revient au suivi.
                    rgb = rgb or [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images]
                    crops = [square_crop(rgb[f], b) for f, b, _ in views[inst]]
                    rec["cause"] = ("boîtes du suivi" if same_shape(scanner.parts, part, scanner.classify(crops)[0])
                                    else "reconnaissance")
                if inst in piled:
                    piles["found"] += 1
                    piles["correct"] += ok
                # Indulgence : jumeaux miroir vus trop petits sur toutes les images de la vidéo.
                biggest = max(max(b[2] - b[0], b[3] - b[1]) for b in t["boxes"].values())
                tolerated += (not ok and biggest < TWIN_MAX_PX
                              and mirror_twins(scanner.parts, part, t["part"]))
                colors += ok and str(t["color_id"]) == truth[inst][1]
            records.append(rec)
        total += sum(1 for i in truth if seen[i] >= 3)
        piles["total"] += sum(1 for i in truth if seen[i] >= 3 and i in piled)
        false_tracks += len(result["tracks"]) - len(used_t)
        print(f"  {name} : {correct}/{total} justes jusqu'ici", flush=True)
    n = max(total, 1)
    report = {"pieces": total, "score": correct / n, "found": found / n,
              "color": colors / n, "false_tracks": false_tracks,
              "tolerant": (correct + tolerated) / n,
              # Priorité : ce qui est annoncé doit être juste (les pièces manquées se rattrapent).
              "precision": correct / max(found + false_tracks, 1)}

    def stats(group):
        k = max(len(group), 1)
        return {"pieces": len(group), "share": len(group) / n, "found": sum(r["found"] for r in group) / k,
                "score": sum(r["ok"] for r in group) / k}
    report["causes"] = {c: sum(r["cause"] == c for r in records) / n
                        for c in ("non trouvée", "boîtes du suivi", "reconnaissance")}
    report["by_cover"] = {label: stats([r for r in records if lo <= r["cover"] < hi]) for label, lo, hi in COVER_CLASSES}
    report["by_size"] = {label: stats([r for r in records if lo <= r["size"] < hi]) for label, lo, hi in SIZE_CLASSES}
    seen_ = [r for r in records if r["found"]]
    green, orange = [r for r in seen_ if not r["orange"]], [r for r in seen_ if r["orange"]]
    report["orange"] = {"share": len(orange) / max(len(seen_), 1),
                        "green_correct": sum(r["ok"] for r in green) / max(len(green), 1),
                        "orange_has_truth": sum(r.get("in_top", False) for r in orange) / max(len(orange), 1),
                        "errors_flagged": sum(not r["ok"] for r in orange) / max(sum(not r["ok"] for r in seen_), 1)}
    if piles["total"]:
        report["piles"] = {"pieces": piles["total"], "score": piles["correct"] / piles["total"],
                           "found": piles["found"] / piles["total"]}
    EVAL.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(f"EXAMEN : {report['score']:.1%} de pièces justes ({correct}/{total}), "
          f"{report['found']:.1%} trouvées, {report['color']:.1%} justes avec la couleur, "
          f"{false_tracks} détection(s) en trop ; {report['tolerant']:.1%} en acceptant les jumeaux "
          f"miroir trop petits pour être départagés")
    print(f"  Précision : {report['precision']:.1%} des pièces annoncées sont justes "
          f"({correct}/{found + false_tracks})")
    print("  Erreurs : " + ", ".join(f"{c} {v:.1%}" for c, v in report["causes"].items()))
    for title, key in (("Recouvrement", "by_cover"), ("Taille", "by_size")):
        print(f"  {title} : " + " ; ".join(f"{label} ({v['share']:.0%}) {v['score']:.1%} justes, "
                                           f"{v['found']:.1%} trouvées" for label, v in report[key].items()))
    o = report["orange"]
    print(f"  Orange : {o['share']:.1%} des pièces trouvées ; vertes justes {o['green_correct']:.1%} ; "
          f"bonne pièce parmi les 3 proposées en orange {o['orange_has_truth']:.1%} ; "
          f"{o['errors_flagged']:.1%} des erreurs signalées")
    if piles["total"]:
        print(f"  dont pièces clipsées : {report['piles']['score']:.1%} justes, {report['piles']['found']:.1%} "
              f"trouvées ({piles['total']} pièces)")


def balance(n_scenes=25):
    """Équilibre des deux étages, mesuré sur les vraies boîtes de scènes de validation (jamais
    apprises, distinctes de l'examen) : à refaire à chaque fois qu'un étage est réentraîné."""
    scanner = Scanner()
    path = C.MODELS_DIR / "balance.json"
    if scanner.rerank is None:
        path.unlink(missing_ok=True)
        print("Équilibre : pas de second étage")
        return
    sess, head2, _ = scanner.rerank
    items = []
    for name, frames in list(scenes(C.SCENES_DIR, "val").items())[:n_scenes]:
        images = [cv2.cvtColor(read_image(p), cv2.COLOR_BGR2RGB) for p, _ in frames]
        H, W = images[0].shape[:2]
        hits = defaultdict(list)
        for f, (_, meta) in enumerate(frames):
            for inst, part, _, x0, y0, x1, y1 in meta:
                box = (x0 * W, y0 * H, x1 * W, y1 * H)
                hits[inst].append(((box[2] - box[0]) * (box[3] - box[1]), f, box, part))
        for h in hits.values():
            if len(h) >= 3:
                h = sorted(h, key=lambda v: -v[0])[:16]
                crops = [square_crop(images[f], b) for _, f, b, _ in h]
                items.append((h[0][3], (embed(scanner.embedder, crops) @ scanner.head.T).mean(0),
                              (embed(sess, crops) @ head2.T).mean(0)))
    labels = scanner.head_labels

    def acc(w):
        return float(np.mean([same_shape(scanner.parts, t, labels[int((w * a + b).argmax())]) for t, a, b in items]))
    alone1 = float(np.mean([same_shape(scanner.parts, t, labels[int(a.argmax())]) for t, a, _ in items]))
    alone2 = acc(0.0)
    grid = {w: acc(w) for w in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)}
    best = max(grid, key=grid.get)
    if grid[best] <= alone1:
        best = 1000.0  # le second étage n'apporte rien : le premier décide seul
    path.write_text(json.dumps({"first_weight": best, "stage1": alone1, "stage2": alone2,
                                "both": max(grid[best] if best in grid else 0, alone1), "pieces": len(items)}),
                    encoding="utf-8")
    print(f"Équilibre des étages ({len(items)} pièces) : premier seul {alone1:.1%}, second seul {alone2:.1%}, "
          + ", ".join(f"{w:g} -> {v:.1%}" for w, v in grid.items()) + f" ; poids retenu {best:g}")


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
    {"exam": exam, "mistakes": mistakes, "balance": balance}[sys.argv[1]]()
