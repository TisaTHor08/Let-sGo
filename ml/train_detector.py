"""Étage A : entraîne YOLO11 (1 classe `lego_part`) et l'exporte en ONNX."""
import argparse
import os
import shutil

import albumentations as A
import torch
from ultralytics import YOLO

import common as C
import hardware


def keep_resume_point(trainer):
    # Copie atomique : une coupure pendant l'écriture de last.pt ne fait pas perdre le run.
    dest = trainer.wdir / "resume.pt"
    shutil.copy2(trainer.last, dest.with_suffix(".tmp"))
    os.replace(dest.with_suffix(".tmp"), dest)


def resumable(path, epochs):
    if not path.exists():
        return False
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("optimizer") is not None and 0 <= ckpt.get("epoch", -1) < epochs - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="yolo11s", choices=["yolo11n", "yolo11s", "yolo11m"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=float, default=0, help="0 = remplit 80 %% de la mémoire vidéo")
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--workers", type=int, default=hardware.workers())
    ap.add_argument("--name", default="detector", help="nom du run (un par cycle de réentraînement)")
    ap.add_argument("--init", help="poids .pt de départ (affinage)")
    a = ap.parse_args()

    for split in ("train", "val"):
        if not any((C.SCENES_DIR / "images" / split).glob("*.jpg")):
            raise SystemExit(f"Aucune image '{split}'. Lance `brick.py generate scenes` "
                             "avec au moins 10 scènes (1 scène sur 10 part en validation).")
    train_set = "images/train"
    real = sorted((C.REAL_FRAMES / "images").glob("*.jpg"))
    if real:
        # Les images réelles corrigées sont rares : on les répète pour qu'elles pèsent ~25 %.
        synth = sorted((C.SCENES_DIR / "images" / "train").glob("*.jpg"))
        repeat = min(50, max(1, len(synth) // (3 * len(real))))
        listing = C.SCENES_DIR / "train_mix.txt"
        listing.write_text("\n".join(p.as_posix() for p in synth + real * repeat), encoding="utf-8")
        train_set = "train_mix.txt"
    data = C.SCENES_DIR / "data.yaml"
    data.write_text(
        f"path: '{C.SCENES_DIR.as_posix().replace(chr(39), chr(39) * 2)}'\n"
        f"train: {train_set}\nval: images/val\nnames: [lego_part]\n",
        encoding="utf-8",
    )
    cuda = torch.cuda.is_available()
    # Ultralytics mesure lui-même la mémoire et remplit la carte (et réduit le lot s'il déborde).
    batch = int(a.batch) if a.batch >= 1 else (a.batch or (0.8 if cuda else 16))
    augmentations = [
        A.MotionBlur(blur_limit=(3, 9), p=0.3),
        A.ImageCompression(quality_range=(35, 85), p=0.4),
        A.Downscale(scale_range=(0.5, 0.9), p=0.25),
        A.RandomBrightnessContrast(p=0.4),
    ]
    weights = C.RUNS_DIR / a.name / "weights"
    point, trained = weights / "resume.pt", weights / "trained"
    if not trained.exists():
        device = 0 if cuda else "cpu"
        if resumable(point, a.epochs):
            print("Reprise de l'entraînement du détecteur", flush=True)
            model = YOLO(str(point))
            model.add_callback("on_model_save", keep_resume_point)
            model.train(resume=True, device=device, workers=a.workers,
                        augmentations=augmentations)
        elif not point.exists() or torch.load(
                point, map_location="cpu", weights_only=False).get("epoch", -1) < a.epochs - 1:
            start = C.WEIGHTS_DIR / f"{a.model}.pt"
            model = YOLO(a.init or (str(start) if start.exists() else f"{a.model}.pt"))
            model.add_callback("on_model_save", keep_resume_point)
            model.train(
                data=str(data), epochs=a.epochs, batch=batch, imgsz=a.imgsz,
                device=device, amp=cuda, workers=a.workers,
                project=str(C.RUNS_DIR), name=a.name, exist_ok=True,
                degrees=10, flipud=0.5, augmentations=augmentations,
            )
        trained.touch()
    best = weights / "best.pt"
    if not best.exists():
        best = weights / "last.pt"
    onnx = YOLO(str(best)).export(format="onnx", imgsz=a.imgsz)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx, C.DETECTOR_ONNX)
    shutil.copy2(best, C.MODELS_DIR / "detector.pt")  # point de départ du prochain affinage
    print(f"Détecteur exporté : {C.DETECTOR_ONNX}")


if __name__ == "__main__":
    main()
