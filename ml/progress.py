"""Vidéo de progression : la scène difficile, filmée, où chaque image correspond à un
moment de l'apprentissage. Vert : bonne pièce. Rouge : trouvée mais mal identifiée.
Gris : pas détectée."""
import json
import os
import shutil

import cv2
import numpy as np

import common as C
from evaluate import iou, read_image, same_shape, scenes
from scan import square_crop

GREEN, RED, GREY, WHITE = (80, 200, 60), (50, 50, 235), (150, 150, 150), (245, 245, 245)
FPS = 5


class Recorder:
    def __init__(self):
        found = list(scenes(C.HARD_DIR).values())
        self.frames = found[0] if found else []
        self.parts = C.load_manifest()["parts"]
        self.detector = None
        if self.frames and C.DETECTOR_ONNX.exists():
            from ultralytics import YOLO

            self.detector = YOLO(str(C.DETECTOR_ONNX), task="detect")
        self.out = C.PROGRESS_DIR / "frames"
        self.out.mkdir(parents=True, exist_ok=True)

    def snapshot(self, classify, caption):
        """classify(liste de crops RGB) -> liste d'identifiants de pièces."""
        if not self.frames:
            return
        n = len(list(self.out.glob("*.jpg")))
        path, truth = self.frames[n % len(self.frames)]  # la caméra « tourne » d'image en image
        image = read_image(path)
        H, W = image.shape[:2]
        boxes = [(x0 * W, y0 * H, x1 * W, y1 * H) for *_, x0, y0, x1, y1 in truth]
        if self.detector is None:
            detected = boxes
        else:
            r = self.detector.predict(image, conf=0.25, verbose=False)[0]
            detected = r.boxes.xyxy.tolist()
        matched, free = {}, list(range(len(detected)))
        for i, box in enumerate(boxes):
            best = max(free, key=lambda k: iou(box, detected[k]), default=None)
            if best is not None and iou(box, detected[best]) >= 0.5:
                matched[i] = detected[best]
                free.remove(best)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        order = sorted(matched)
        guesses = classify([square_crop(rgb, matched[i]) for i in order]) if order else []
        said = dict(zip(order, guesses))

        scale = 2 if W < 1200 else 1
        canvas = cv2.resize(image, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)
        good = 0
        for i, row in enumerate(truth):
            part = row[1]
            box = matched.get(i, boxes[i])
            x0, y0, x1, y1 = (int(v * scale) for v in box)
            if i not in matched:
                color, text = GREY, "non trouvee"
            elif same_shape(self.parts, part, said[i]):
                color, text = GREEN, said[i]
                good += 1
            else:
                color, text = RED, f"{said[i]} (vrai {part})"
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            cv2.putText(canvas, text, (x0, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, text, (x0, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, canvas.shape[0] - 46), (canvas.shape[1], canvas.shape[0]), (20, 20, 20), -1)
        summary = (f"{caption}   |   justes {good}/{len(truth)} ({good / max(len(truth), 1):.0%})"
                   f"   trouvees {len(matched)}/{len(truth)}")
        cv2.putText(canvas, summary, (16, canvas.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        buf.tofile(str(self.out / f"{n:06d}.jpg"))


def write_video():
    images = sorted((C.PROGRESS_DIR / "frames").glob("*.jpg"))
    if not images:
        return None
    first = read_image(images[0])
    size = (first.shape[1], first.shape[0])
    tmp = C.PROGRESS_DIR / "video.tmp.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    for path in images:
        writer.write(cv2.resize(read_image(path), size))
    writer.release()
    if not tmp.exists():
        return None
    default = C.DATA_DIR == (C.ML_DIR / "data").resolve()
    target = (C.PROJECT_DIR if default else C.DATA_DIR) / "PROGRESSION.mp4"
    try:
        shutil.copy2(tmp, target)
    except PermissionError:  # la vidéo est ouverte dans un lecteur : on écrit à côté
        target = target.with_name("PROGRESSION-nouvelle.mp4")
        shutil.copy2(tmp, target)
    os.remove(tmp)
    return target


if __name__ == "__main__":
    print(write_video() or "Pas encore d'images de progression")
