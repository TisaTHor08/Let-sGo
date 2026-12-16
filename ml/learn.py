"""Transforme les corrections de l'utilisateur en connaissance, et tient le score."""
import json
import os
import time

import cv2
import numpy as np
from usearch.index import Index

import common as C
from build_index import embed
from scan import center_lab, square_crop, write_jpg

BATCH = 5      # vidéos corrigées entre deux réentraînements
TARGET = 0.99


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_rgb(path):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB)


def history():
    return read_json(C.REAL_DIR / "history.json", [])


def summary():
    h = history()
    # Seules les vidéos jamais vues comptent : re-scanner une vidéo apprise gonflerait le score.
    fresh = [x for x in h if x["fresh"]]
    last = fresh[-BATCH:]
    total = sum(x["total"] for x in last)
    accuracy = sum(x["correct"] for x in last) / total if total else None
    pending = read_json(C.REAL_DIR / "pending.json", 0)
    return {
        "history": h, "batch": BATCH, "target": TARGET, "pending": pending,
        "accuracy": accuracy,
        "reached": len(last) == BATCH and accuracy is not None and accuracy >= TARGET,
    }


def validate(scan, body, parts, colors):
    def check_label(x):
        if x.get("part") not in parts or str(x.get("color_id")) not in colors:
            raise ValueError(f"Référence ou couleur inconnue : {x.get('part')} / {x.get('color_id')}")

    tracks = body.get("tracks", [])
    if sorted(t.get("id") for t in tracks) != [t["id"] for t in scan["tracks"]]:
        raise ValueError("Chaque pièce détectée doit être vérifiée avant d'enregistrer")
    for t in tracks:
        if not t.get("reject"):
            check_label(t)
    for m in body.get("missed", []):
        check_label(m)
        box = m.get("box", [])
        if not (0 <= int(m.get("frame", -1)) < scan["frames"] and len(box) == 4
                and 0 <= box[0] < box[2] <= scan["width"] and 0 <= box[1] < box[3] <= scan["height"]):
            raise ValueError("Cadre de pièce oubliée invalide")
    for f in body.get("complete_frames", []):
        if not 0 <= int(f) < scan["frames"]:
            raise ValueError("Numéro d'image invalide")


def apply(scan_id, body, scanner):
    folder = C.SCANS_DIR / scan_id
    scan = read_json(folder / "result.json")
    if scan.get("corrected"):
        raise ValueError("Cette vidéo a déjà été corrigée")
    manifest = C.load_manifest()
    validate(scan, body, manifest["parts"], manifest["colors"])

    predicted = {t["id"]: t for t in scan["tracks"]}
    correct, samples = 0, []  # samples : (part, color_id, [crops])
    for t in body["tracks"]:
        if t.get("reject"):
            continue
        p = predicted[t["id"]]
        correct += t["part"] == p["part"] and int(t["color_id"]) == p["color_id"]
        crops = [read_rgb(folder / "crops" / f"{t['id']}_{k}.jpg") for k in range(p["crops"])]
        samples.append((t["part"], int(t["color_id"]), crops))
    missed = body.get("missed", [])
    for m in missed:
        frame = read_rgb(folder / "frames" / f"{int(m['frame'])}.jpg")
        samples.append((m["part"], int(m["color_id"]), [square_crop(frame, m["box"])]))

    colors = read_json(C.REAL_DIR / "colors.json", [])
    for n, (part, cid, crops) in enumerate(samples):
        for k, crop in enumerate(crops):
            write_jpg(C.REAL_CROPS / part / f"{scan_id}_{n}_{k}.jpg", crop)
        colors.append([cid, [round(float(v), 2) for v in center_lab(crops)]])
    write_json(C.REAL_DIR / "colors.json", colors)

    # Images entièrement encadrées : utilisables pour réentraîner le détecteur.
    W, H = scan["width"], scan["height"]
    rejected = {t["id"] for t in body["tracks"] if t.get("reject")}
    for f in {int(x) for x in body.get("complete_frames", [])}:
        boxes = [t["boxes"][str(f)] for t in scan["tracks"]
                 if t["id"] not in rejected and str(f) in t["boxes"]]
        boxes += [m["box"] for m in missed if int(m["frame"]) == f]
        lines = [f"0 {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}"
                 for a, b, c, d in boxes]
        stem = f"{scan_id}_{f}"
        label = C.REAL_FRAMES / "labels" / f"{stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(lines), encoding="utf-8")
        write_jpg(C.REAL_FRAMES / "images" / f"{stem}.jpg", read_rgb(folder / "frames" / f"{f}.jpg"))

    # Effet immédiat : les crops corrigés entrent dans l'index, sans attendre le réentraînement.
    labels = scanner.labels  # même liste que celle utilisée par classify()
    for part, _, crops in samples:
        vecs = embed(scanner.embedder, crops)
        scanner.index.add(np.arange(len(labels), len(labels) + len(vecs)), vecs)
        labels += [part] * len(vecs)
    tmp = C.INDEX_FILE.with_name(C.INDEX_FILE.name + ".tmp")
    tmp.write_bytes(bytes(scanner.index.save()))
    os.replace(tmp, C.INDEX_FILE)
    write_json(C.INDEX_META, labels)

    total = len(scan["tracks"]) + len(missed)
    h = history()
    fresh = total > 0 and not any(x["sha"] == scan["sha"] for x in h)
    h.append({"id": scan_id, "name": scan["name"], "sha": scan["sha"], "fresh": fresh,
              "correct": int(correct), "total": total, "date": time.strftime("%d/%m %H:%M")})
    write_json(C.REAL_DIR / "history.json", h)
    if fresh:
        write_json(C.REAL_DIR / "pending.json", read_json(C.REAL_DIR / "pending.json", 0) + 1)
    scan["corrected"] = True
    write_json(folder / "result.json", scan)
    return {"correct": int(correct), "total": total, "fresh": fresh}
