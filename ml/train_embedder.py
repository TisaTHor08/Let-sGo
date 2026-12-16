"""Étage B : entraîne l'encodeur de pièces (ArcFace) sur les rendus `refs`,
puis l'exporte en ONNX."""
import argparse
import math
import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import common as C

os.environ.setdefault("HF_HOME", str(C.WEIGHTS_DIR / "hf"))
import timm  # noqa: E402


def read_rgb(path):
    # imdecode plutôt que imread : imread échoue sur les chemins non ASCII sous Windows.
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Refs(Dataset):
    def __init__(self, items, train):
        self.items = items
        aug = [
            A.MotionBlur(blur_limit=(3, 7), p=0.3),
            A.ImageCompression(quality_range=(35, 85), p=0.4),
            A.Downscale(scale_range=(0.35, 0.9), p=0.4),
            A.RandomBrightnessContrast(p=0.5),
            A.Affine(scale=(0.85, 1.15), rotate=(-180, 180), p=0.7),
        ] if train else []
        self.tf = A.Compose([*aug, A.Resize(C.IMG_SIZE, C.IMG_SIZE),
                             A.Normalize(mean=C.MEAN, std=C.STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        x = self.tf(image=read_rgb(path))["image"]
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), label


class ArcFace(torch.nn.Module):
    def __init__(self, dim, classes, s=30.0, m=0.3):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(classes, dim))
        torch.nn.init.xavier_uniform_(self.weight)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb.float()), F.normalize(self.weight))
        theta = cos.clamp(-1 + 1e-7, 1 - 1e-7).acos()
        hot = F.one_hot(labels, cos.shape[1]).bool()
        logits = torch.where(hot, (theta + self.m).clamp(max=math.pi).cos(), cos)
        return F.cross_entropy(logits * self.s, labels)


class Normalized(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return F.normalize(self.backbone(x), dim=1)


def create_backbone(name):
    kwargs = {"img_size": C.IMG_SIZE} if name == "dinov2" else {}
    return timm.create_model(C.BACKBONES[name], pretrained=True, num_classes=0, **kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", default="dinov2", choices=list(C.BACKBONES))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--init", help="embedder.pt de départ (affinage)")
    ap.add_argument("--name", default="embedder", help="nom du run (un par cycle de réentraînement)")
    a = ap.parse_args()

    train_items, val_items, classes = [], [], []
    for d in sorted(C.REFS_DIR.iterdir()) if C.REFS_DIR.exists() else []:
        imgs = sorted(d.glob("*.jpg"))
        if not (d / ".done").exists() or len(imgs) < 2:
            continue
        label = len(classes)
        classes.append(d.name)
        held = max(1, len(imgs) // 6)
        train_items += [(p, label) for p in imgs[:-held]]
        val_items += [(p, label) for p in imgs[-held:]]
        # Crops réels validés par l'utilisateur, répétés car bien plus rares que les rendus.
        train_items += [(p, label) for p in sorted((C.REAL_CROPS / d.name).glob("*.jpg"))] * 4
    if len(classes) < 2:
        raise SystemExit("Pas assez de rendus. Lance d'abord `brick.py generate refs`.")
    print(f"{len(classes)} pièces, {len(train_items)} images train, {len(val_items)} val")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Normalized(create_backbone(a.backbone)).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    head = ArcFace(model.backbone.num_features, len(classes)).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": a.lr},
        {"params": head.parameters(), "lr": 1e-2},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    kw = dict(batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0)
    train_dl = DataLoader(Refs(train_items, True), shuffle=True, **kw)
    val_dl = DataLoader(Refs(val_items, False), **kw)

    best, start = -1.0, 1
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    point = C.RUNS_DIR / f"{a.name}_resume.pt"
    signature = {"classes": classes, "backbone": a.backbone, "epochs": a.epochs}
    if point.exists():
        ck = torch.load(point, map_location="cpu", weights_only=False)
        if ck["signature"] == signature:
            model.load_state_dict(ck["model"])
            head.load_state_dict(ck["head"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            best, start = ck["best"], ck["epoch"] + 1
            print(f"Reprise de l'entraînement de l'encodeur à l'epoch {start}/{a.epochs}", flush=True)
    for epoch in range(start, a.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                emb = model(x)
            loss = head(emb, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        sched.step()

        model.eval()
        hits = 0
        with torch.no_grad():
            w = F.normalize(head.weight)
            for x, y in val_dl:
                hits += ((model(x.to(dev)) @ w.T).argmax(1).cpu() == y).sum().item()
        acc = hits / len(val_items)
        print(f"epoch {epoch:3d}  loss {total / len(train_items):6.3f}  val top1 {acc:6.1%}", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), C.EMBEDDER_PT.with_suffix(".tmp"))
            os.replace(C.EMBEDDER_PT.with_suffix(".tmp"), C.EMBEDDER_PT)
        torch.save({"signature": signature, "epoch": epoch, "best": best,
                    "model": model.state_dict(), "head": head.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict()}, point.with_suffix(".tmp"))
        os.replace(point.with_suffix(".tmp"), point)

    model.cpu().load_state_dict(torch.load(C.EMBEDDER_PT, map_location="cpu"))
    model.eval()
    torch.onnx.export(
        model, (torch.zeros(1, 3, C.IMG_SIZE, C.IMG_SIZE),), str(C.EMBEDDER_ONNX),
        input_names=["image"], output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    print(f"Encodeur exporté : {C.EMBEDDER_ONNX} (meilleur val top1 {best:.1%})")
    print("Pense à (re)construire l'index : `brick.py index`")


if __name__ == "__main__":
    main()
