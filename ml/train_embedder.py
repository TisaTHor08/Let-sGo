"""Étage B : entraîne l'encodeur de pièces (ArcFace) sur les rendus `refs`,
puis l'exporte en ONNX."""
import argparse
import gc
import json
import math
import os
import random
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import common as C
import hardware
from progress import Recorder, write_video
import part_sizes

os.environ.setdefault("HF_HOME", str(C.WEIGHTS_DIR / "hf"))
import timm  # noqa: E402


def read_rgb(path):
    # imdecode plutôt que imread : imread échoue sur les chemins non ASCII sous Windows.
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Refs(Dataset):
    def __init__(self, items, train, size=C.IMG_SIZE):
        self.items = items
        # Fortes déformations : la forme doit suffire, pas la couleur, le cadrage ou le flou exact
        # (sinon l'encodeur retient par cœur les quelques vues de chaque pièce).
        aug = [
            A.Affine(scale=(0.8, 1.2), translate_percent=(-0.08, 0.08), rotate=(-180, 180), p=0.8),
            A.MotionBlur(blur_limit=(3, 7), p=0.3),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.ImageCompression(quality_range=(35, 85), p=0.4),
            A.Downscale(scale_range=(0.35, 0.9), p=0.4),
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=0.5),
            A.ChannelShuffle(p=0.2),
            A.ToGray(p=0.1),
            A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.1, 0.3),
                            hole_width_range=(0.1, 0.3), p=0.4),
        ] if train else []
        self.tf = A.Compose([*aug, A.Resize(size, size),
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

    def hard(self, emb, labels, k):
        """Départage : la bonne pièce contre ses k sosies les plus proches (avec la marge)."""
        cos = F.linear(F.normalize(emb.float()), F.normalize(self.weight))
        true = cos.gather(1, labels[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
        pos = (true.acos() + self.m).clamp(max=math.pi).cos()
        neg = cos.scatter(1, labels[:, None], -2.0).topk(k, dim=1).values
        logits = torch.cat([pos, neg], 1) * self.s
        return F.cross_entropy(logits, torch.zeros_like(labels))


class Normalized(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return F.normalize(self.backbone(x), dim=1)


def create_backbone(name, size=C.IMG_SIZE, drop_path=0.0):
    kwargs = {"img_size": size, "drop_path_rate": drop_path} if name.startswith("dinov2") else {}
    return timm.create_model(C.BACKBONES[name], pretrained=True, num_classes=0, **kwargs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", default="dinov2", choices=list(C.BACKBONES))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--drop-path", type=float, default=0.0,
                    help="profondeur stochastique : saute des blocs au hasard, contre l'apprentissage par cœur")
    ap.add_argument("--layer-decay", type=float, default=1.0,
                    help="pas réduit d'un facteur par bloc en descendant : les premiers blocs bougent peu")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--role", default="embedder", choices=["embedder", "rerank"],
                    help="rerank : second étage qui tranche entre les premiers candidats de l'encodeur")
    ap.add_argument("--hard-k", type=int, default=0, help="sosies opposés à la bonne pièce (0 = non)")
    ap.add_argument("--hard-weight", type=float, default=1.0)
    ap.add_argument("--imgsz", type=int, default=C.IMG_SIZE, help="côté des découpes vues par l'encodeur")
    ap.add_argument("--batch", type=int, default=0, help="0 = selon la mémoire vidéo")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--workers", type=int, default=hardware.workers())
    ap.add_argument("--init", help="embedder.pt de départ (affinage)")
    ap.add_argument("--name", default="embedder", help="nom du run (un par cycle de réentraînement)")
    ap.add_argument("--views", type=int, default=0, help="rendus par pièce (0 = tous)")
    ap.add_argument("--snapshots", type=int, default=0, help="images de la vidéo de progression par epoch")
    a = ap.parse_args()

    cards = hardware.gpus() if torch.cuda.is_available() else []
    batch = a.batch or hardware.embed_batch(cards)
    while True:
        try:
            return train(a, batch)
        except torch.cuda.OutOfMemoryError:
            if batch <= 8:
                raise
        # hors du `except` : la trace ne retient plus les tenseurs, la mémoire se libère
        batch //= 2
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Mémoire vidéo insuffisante : nouveau lot de {batch}", flush=True)


SYNTH_PER_EPOCH = 150
STUD_MM, MAX_STUDS = 8.0, 16  # 1 tenon = 8 mm ; au-delà de 16 tenons, une seule classe
STUD_WEIGHT = 0.3  # poids de la tâche « compter les tenons » à côté d'ArcFace


def paths(role):
    if role == "rerank":
        return {"pt": C.MODELS_DIR / "rerank.pt", "onnx": C.RERANK_ONNX, "backbone": C.MODELS_DIR / "rerank.backbone",
                "head_pt": C.MODELS_DIR / "rerank_head.pt", "head": C.RERANK_HEAD, "meta": C.RERANK_META,
                "studs": C.RERANK_STUDS}
    return {"pt": C.EMBEDDER_PT, "onnx": C.EMBEDDER_ONNX, "backbone": C.EMBEDDER_BACKBONE,
            "head_pt": C.MODELS_DIR / "embedder_head.pt", "head": C.HEAD_FILE, "meta": C.HEAD_META,
            "studs": C.STUDS_FILE}


def export_head(out, saved):
    """Classifieur (une direction par pièce) et tête des tenons, lus par le scan sans PyTorch."""
    np.save(out["head"], saved["weight"].numpy().astype(np.float32))
    out["meta"].write_text(json.dumps(saved["classes"]), encoding="utf-8")
    if "studs" in saved:
        np.savez(out["studs"], weight=saved["studs"]["weight"].numpy(), bias=saved["studs"]["bias"].numpy(),
                 dims=stud_dims(saved["classes"]).numpy(), max_studs=MAX_STUDS)


def stud_dims(classes):
    """(longueur, largeur) en tenons de chaque pièce, d'après ses cotes LDraw (-1 : inconnue)."""
    sizes = part_sizes.load()
    out = []
    for part in classes:
        if part in sizes:
            a, b = sizes[part][:2]
            dims = [min(MAX_STUDS, max(1, round(a / STUD_MM))), min(MAX_STUDS, max(1, round(b / STUD_MM)))]
            out.append(dims + ([sizes[part][3]] if len(sizes[part]) > 3 else [-1]))
        else:
            out.append([-1, -1, -1])
    return torch.tensor(out)  # découpes de scènes par pièce et par epoch, retirées à chaque epoch


def train(a, batch):
    per_part, val_items, val_synth, classes = [], [], [], []
    pick = random.Random(0)
    wrong = set(json.loads(C.MISTAKES.read_text(encoding="utf-8"))) if C.MISTAKES.exists() else set()
    for part, renders, synth, real in C.part_images():
        label = len(classes)
        classes.append(part)
        held = max(1, len(renders) // 6) if len(renders) > 1 else 0
        train, val = renders[:len(renders) - held], renders[len(renders) - held:]
        if a.views and len(train) > a.views:
            train = pick.sample(train, a.views)
        hard = [p for p in synth if str(p) in wrong]
        per_part.append((label, train, synth, hard, real))
        synth_val = sorted((C.SYNTH_VAL / part).glob("*.jpg"))[:8]
        val_items += [(p, label) for p in [*val, *synth_val]]
        val_synth += [False] * len(val) + [True] * len(synth_val)
    if len(classes) < 2:
        raise SystemExit("Pas assez de rendus. Lance d'abord `brick.py generate refs`.")
    val_synth = np.array(val_synth)

    def epoch_items(epoch):
        """Un nouveau tirage de découpes à chaque epoch : toute la variété finit par passer."""
        rng = random.Random(epoch)
        items = []
        for label, train, synth, hard, real in per_part:
            if len(synth) > SYNTH_PER_EPOCH:
                synth = rng.sample(synth, SYNTH_PER_EPOCH)
            # Les erreurs repassent 3 fois de plus, les pièces clipsées 2 fois ; les photos réelles,
            # rares, sont répétées.
            piled = [p for p in synth if p.stem.endswith("_pile")]
            items += [(p, label) for p in [*train, *synth, *hard * 3, *piled * 2, *real * 4]]
        return items

    print(f"{len(classes)} pièces, {len(epoch_items(1))} images train par epoch, {len(val_items)} val "
          f"(dont {val_synth.sum()} découpes de scènes)")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    model = Normalized(create_backbone(a.backbone, a.imgsz, a.drop_path)).to(dev)
    if a.init:
        saved_as = C.EMBEDDER_BACKBONE.read_text().strip() if C.EMBEDDER_BACKBONE.exists() else "dinov2"
        if saved_as == a.backbone:
            state = torch.load(a.init, map_location=dev)
            key, mine = "backbone.pos_embed", model.state_dict()["backbone.pos_embed"]
            if key in state and state[key].shape != mine.shape:
                # Découpes plus grandes : la grille de positions est rééchantillonnée.
                from timm.layers import resample_abs_pos_embed
                grid = a.imgsz // 14
                state[key] = resample_abs_pos_embed(state[key], new_size=(grid, grid), num_prefix_tokens=1)
            model.load_state_dict(state)
        else:
            print(f"Encodeur de départ en {saved_as}, pas en {a.backbone} : départ des poids préentraînés", flush=True)
    head = ArcFace(model.backbone.num_features, len(classes)).to(dev)
    # Tâche annexe : prédire longueur et largeur en tenons depuis la découpe. La découpe carrée
    # efface la taille réelle ; le modèle doit compter les tenons pour départager 1x10 et 1x12.
    dims = stud_dims(classes).to(dev)
    # Longueur et largeur en tenons, hauteur en épaisseurs de plaque.
    studs = torch.nn.Linear(model.backbone.num_features, dims.shape[1] * (MAX_STUDS + 1)).to(dev)
    out = paths(a.role)
    if a.init and a.role == "rerank":
        # Le second étage part des directions de pièces de l'encodeur : ses sosies ont un sens d'emblée.
        source = Path(a.init).with_name("embedder_head.pt")
        first = torch.load(source if source.exists() else C.MODELS_DIR / "embedder_head.pt", map_location="cpu")
        if first["classes"] == classes:
            head.weight.data.copy_(first["weight"].to(dev))
            if "studs" in first:
                studs.load_state_dict(first["studs"])
    net = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    scale = math.sqrt(batch / 64) if a.batch == 0 else 1.0  # pas d'apprentissage adapté au lot
    print(f"Lot de {batch} images sur {max(torch.cuda.device_count(), 1)} carte(s), {a.workers} chargeurs", flush=True)
    if a.layer_decay < 1:
        from timm.optim._param_groups import param_groups_layer_decay
        groups = param_groups_layer_decay(model.backbone, weight_decay=a.weight_decay, layer_decay=a.layer_decay)
        for g in groups:
            g["lr"] = a.lr * scale * g.pop("lr_scale")
    else:
        groups = [{"params": model.parameters(), "lr": a.lr * scale}]
    opt = torch.optim.AdamW([
        *groups,
        {"params": [*head.parameters(), *studs.parameters()], "lr": 3e-3 * scale},
    ], weight_decay=a.weight_decay)
    bases = [g["lr"] for g in opt.param_groups]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    kw = dict(batch_size=batch, pin_memory=dev == "cuda")

    def loader(epoch):
        return DataLoader(Refs(epoch_items(epoch), True, a.imgsz), shuffle=True, num_workers=a.workers, **kw)

    train_dl = loader(1)
    # Validation : peu de chargeurs, libérés après chaque passe (chacun coûte ~1,5 Go de mémoire).
    val_dl = DataLoader(Refs(val_items, False, a.imgsz), num_workers=min(a.workers, 4), **kw)

    recorder = Recorder() if a.snapshots else None
    every = max(1, len(train_dl) // a.snapshots) if a.snapshots else 0

    def classify(crops):
        tf = Refs([], False, a.imgsz).tf
        x = torch.from_numpy(np.stack([tf(image=c)["image"].transpose(2, 0, 1) for c in crops])).to(dev)
        with torch.no_grad():
            return [classes[i] for i in (model(x) @ F.normalize(head.weight).T).argmax(1).tolist()]

    def snapshot(caption):
        model.eval()
        recorder.snapshot(classify, caption)
        model.train()

    best, start = -1.0, 1
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    point = C.RUNS_DIR / f"{a.name}_resume.pt"
    signature = {"classes": classes, "backbone": a.backbone, "epochs": a.epochs, "per_epoch": SYNTH_PER_EPOCH,
                 "studs": STUD_WEIGHT, "imgsz": a.imgsz,
                 "regul": [a.drop_path, a.layer_decay, a.weight_decay],
                 "role": a.role, "hard": [a.hard_k, a.hard_weight]}
    if point.exists():
        ck = torch.load(point, map_location="cpu", weights_only=False)
        if ck["signature"] == signature:
            model.load_state_dict(ck["model"])
            head.load_state_dict(ck["head"])
            studs.load_state_dict(ck["studs"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            best, start = ck["best"], ck["epoch"] + 1
            print(f"Reprise de l'entraînement de l'encodeur à l'epoch {start}/{a.epochs}", flush=True)
    for epoch in range(start, a.epochs + 1):
        if epoch > 1:
            train_dl = loader(epoch)
            every = max(1, len(train_dl) // a.snapshots) if a.snapshots else 0
        model.train()
        total = 0.0
        for step, (x, y) in enumerate(train_dl):
            if recorder and step % every == 0:
                snapshot(f"{a.name}  epoch {epoch}/{a.epochs}  {100 * step // len(train_dl):3d}%")
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if epoch == 1:  # montée progressive : un départ trop brusque effondre l'encodeur
                warm = (step + 1) / len(train_dl)
                for g, base in zip(opt.param_groups, bases):
                    g["lr"] = base * warm
            opt.zero_grad()
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                emb = net(x)
            loss = head(emb, y)
            if a.hard_k:
                loss = loss + a.hard_weight * head.hard(emb, y, a.hard_k)
            if STUD_WEIGHT:
                logits = studs(emb.float()).view(len(y), dims.shape[1], MAX_STUDS + 1)
                target = dims[y]
                loss = loss + STUD_WEIGHT * F.cross_entropy(
                    logits.reshape(-1, MAX_STUDS + 1), target.reshape(-1), ignore_index=-1)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters(), *studs.parameters()], 1.0)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        sched.step()

        model.eval()
        right, stud_right = [], []
        with torch.no_grad():
            w = F.normalize(head.weight)
            for x, y in val_dl:
                emb = model(x.to(dev))
                right += ((emb @ w.T).argmax(1).cpu() == y).tolist()
                got = studs(emb.float()).view(len(y), dims.shape[1], MAX_STUDS + 1).argmax(2).cpu()
                stud_right += (got == dims[y].cpu()).all(1).tolist()
        right, stud_right = np.array(right), np.array(stud_right)
        acc = right.mean()
        # Le meilleur modèle se juge sur les découpes de scènes (les rendus seuls sont trop faciles).
        crops_acc = right[val_synth].mean() if val_synth.any() else acc
        print(f"epoch {epoch:3d}  loss {total / len(train_dl.dataset):6.3f}  val top1 {acc:6.1%}"
              f"  (découpes de scènes {crops_acc:6.1%})  tenons justes {stud_right[val_synth].mean():6.1%}",
              flush=True)
        if crops_acc > best:
            best = crops_acc
            torch.save(model.state_dict(), out["pt"].with_suffix(".tmp"))
            os.replace(out["pt"].with_suffix(".tmp"), out["pt"])
            out["backbone"].write_text(a.backbone)
            torch.save({"classes": classes, "weight": F.normalize(head.weight.detach().float()).cpu(),
                        "studs": {k: v.detach().float().cpu() for k, v in studs.state_dict().items()},
                        "imgsz": a.imgsz}, out["head_pt"])
        torch.save({"signature": signature, "epoch": epoch, "best": best,
                    "model": model.state_dict(), "head": head.state_dict(), "studs": studs.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict()}, point.with_suffix(".tmp"))
        os.replace(point.with_suffix(".tmp"), point)
        if recorder:
            write_video()

    model.cpu().load_state_dict(torch.load(out["pt"], map_location="cpu"))
    model.eval()
    torch.onnx.export(
        model, (torch.zeros(1, 3, a.imgsz, a.imgsz),), str(out["onnx"]),
        input_names=["image"], output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    # Classifieur de la tête ArcFace : une direction par pièce, utilisée par le scan.
    export_head(out, torch.load(out["head_pt"], map_location="cpu"))
    print(f"Encodeur exporté : {out['onnx']} (meilleur val top1 {best:.1%} sur les découpes de scènes)")
    print("Pense à (re)construire l'index : `brick.py index`")


if __name__ == "__main__":
    main()
