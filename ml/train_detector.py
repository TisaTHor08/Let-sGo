"""Étage A : entraîne YOLO11 (1 classe `lego_part`) et l'exporte en ONNX."""
import argparse
import shutil

import albumentations as A
import torch
from ultralytics import YOLO

import common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="yolo11s", choices=["yolo11n", "yolo11s"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    for split in ("train", "val"):
        if not any((C.SCENES_DIR / "images" / split).glob("*.jpg")):
            raise SystemExit(f"Aucune image '{split}'. Lance `brick.py generate scenes` "
                             "avec au moins 10 scènes (1 scène sur 10 part en validation).")
    data = C.SCENES_DIR / "data.yaml"
    data.write_text(
        f"path: '{C.SCENES_DIR.as_posix().replace(chr(39), chr(39) * 2)}'\n"
        "train: images/train\nval: images/val\nnames: [lego_part]\n",
        encoding="utf-8",
    )
    cuda = torch.cuda.is_available()
    model = YOLO(str(C.WEIGHTS_DIR / f"{a.model}.pt"))
    model.train(
        data=str(data), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz,
        device=0 if cuda else "cpu", amp=cuda, workers=a.workers,
        project=str(C.RUNS_DIR), name="detector", exist_ok=True,
        degrees=10, flipud=0.5,
        augmentations=[
            A.MotionBlur(blur_limit=(3, 9), p=0.3),
            A.ImageCompression(quality_range=(35, 85), p=0.4),
            A.Downscale(scale_range=(0.5, 0.9), p=0.25),
            A.RandomBrightnessContrast(p=0.4),
        ],
    )
    best = model.trainer.best if model.trainer.best.exists() else model.trainer.last
    onnx = YOLO(str(best)).export(format="onnx", imgsz=a.imgsz)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx, C.DETECTOR_ONNX)
    print(f"Détecteur exporté : {C.DETECTOR_ONNX}")


if __name__ == "__main__":
    main()
