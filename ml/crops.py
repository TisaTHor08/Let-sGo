"""Découpe les pièces des scènes synthétiques (dont on connaît la vérité) pour que
l'encodeur apprenne sur des images « comme à la caméra », pas seulement sur des rendus isolés."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import common as C
import shutil

from scan import CROP_VERSION, square_crop, write_jpg

PER_PART = 600  # ~50 apparitions distinctes (9 angles chacune) par pièce, plus les boîtes du détecteur
MIN_SIDE = 14  # pixels : en dessous, rien à apprendre
# Boîtes du détecteur : au scan, la reconnaissance voit des boîtes tronquées ou débordantes
# (pièce longue coupée, voisine incluse). On lui en montre à l'entraînement, quand la boîte
# du détecteur diffère vraiment de la vraie (IoU entre 0,5 et 0,85).
DET_IOU = (0.5, 0.85)


def cut(job):
    meta_path, split = job
    out = C.SYNTH_CROPS if split == "train" else C.SYNTH_VAL
    stem = meta_path.stem
    image_path = C.SCENES_DIR / "images" / split / f"{stem}.jpg"
    if not image_path.exists():
        return
    image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
    H, W = image.shape[:2]
    piles = C.SCENES_DIR / "assembled" / f"{stem.rsplit('_f', 1)[0]}.json"
    piled = set(json.loads(piles.read_text(encoding="utf-8"))) if piles.exists() else set()
    for inst, part, _, x0, y0, x1, y1 in json.loads(meta_path.read_text(encoding="utf-8")):
        if min((x1 - x0) * W, (y1 - y0) * H) >= MIN_SIDE:
            # « _pile » : pièce clipsée sur ou sous une autre (interstices, hauteur à lire).
            write_jpg(out / part / f"{stem}_{inst}{'_pile' if inst in piled else ''}.jpg",
                      square_crop(image, (x0 * W, y0 * H, x1 * W, y1 * H)), bgr=True)


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def detector_crops():
    """Découpes « _det » : les pièces d'entraînement vues à travers les boîtes du détecteur."""
    if not C.DETECTOR_ONNX.exists():
        return
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics import YOLO
    seen = C.DATA_DIR / "crops_det_done.txt"
    done = set(seen.read_text().split()) if seen.exists() else set()
    paths = [p for p in sorted((C.SCENES_DIR / "meta" / "train").glob("*.json"))
             if int(p.stem.rsplit("_f", 1)[1]) % 3 == 0 and p.stem not in done]
    if not paths:
        return
    detector = YOLO(str(C.DETECTOR_ONNX), task="detect")
    written = 0

    def write(job):
        meta_path, image, boxes = job
        H, W = image.shape[:2]
        n = 0
        for inst, part, _, x0, y0, x1, y1 in json.loads(meta_path.read_text(encoding="utf-8")):
            gt = (x0 * W, y0 * H, x1 * W, y1 * H)
            if min(gt[2] - gt[0], gt[3] - gt[1]) < MIN_SIDE or not boxes:
                continue
            best = max(boxes, key=lambda b: iou(gt, b))
            if DET_IOU[0] <= iou(gt, best) < DET_IOU[1]:
                write_jpg(C.SYNTH_CROPS / part / f"{meta_path.stem}_{inst}_det.jpg", square_crop(image, best), bgr=True)
                n += 1
        return n

    with ThreadPoolExecutor(4) as pool:
        for k in range(0, len(paths), 64):
            batch = paths[k:k + 64]
            images = [cv2.imdecode(np.fromfile(str(C.SCENES_DIR / "images" / "train" / f"{p.stem}.jpg"), np.uint8),
                                   cv2.IMREAD_COLOR) for p in batch]
            jobs = [(p, im, detector.predict(im, conf=0.25, verbose=False)[0].boxes.xyxy.tolist())
                    for p, im in zip(batch, images) if im is not None]
            written += sum(pool.map(write, jobs))
            done |= {p.stem for p in batch}
            if k % 1280 == 0:
                print(f"  Boîtes du détecteur : {k + len(batch)}/{len(paths)} images, {written} découpes", flush=True)
    seen.write_text("\n".join(sorted(done)))
    print(f"Boîtes du détecteur : {written} découpes ajoutées", flush=True)


def main():
    seen = C.DATA_DIR / "crops_done.txt"
    version = C.DATA_DIR / "crops_version.txt"
    if (version.read_text().strip() if version.exists() else "1") != str(CROP_VERSION):
        print("Nouvelle méthode de découpe : toutes les scènes sont redécoupées", flush=True)
        for folder in (C.SYNTH_CROPS, C.SYNTH_VAL):
            shutil.rmtree(folder, ignore_errors=True)
        seen.unlink(missing_ok=True)
        (C.DATA_DIR / "crops_det_done.txt").unlink(missing_ok=True)
        C.MISTAKES.unlink(missing_ok=True)
        version.write_text(str(CROP_VERSION))
    done = set(seen.read_text().split()) if seen.exists() else set()
    jobs = []
    for split in ("train", "val"):
        for path in sorted((C.SCENES_DIR / "meta" / split).glob("*.json")):
            # Les frames voisines se ressemblent trop : une sur trois (9 angles par pièce et par scène).
            if int(path.stem.rsplit("_f", 1)[1]) % 3 == 0 and path.stem not in done:
                jobs.append((path, split))
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, min(12, (os.cpu_count() or 2) - 2))) as pool:
            list(pool.map(cut, jobs, chunksize=8))
    detector_crops()
    for folder in C.SYNTH_CROPS.iterdir() if C.SYNTH_CROPS.exists() else []:
        for old in sorted(folder.glob("*.jpg"))[:-PER_PART]:  # on garde les plus récents
            old.unlink()
    seen.write_text("\n".join(sorted(done | {p.stem for p, _ in jobs})))
    print(f"Découpes : {len(jobs)} images de scènes traitées, "
          f"{sum(1 for _ in C.SYNTH_CROPS.rglob('*.jpg'))} pièces découpées au total")


if __name__ == "__main__":
    main()
