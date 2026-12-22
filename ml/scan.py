"""Inférence locale : vidéo de table -> pièces comptées -> sets compatibles de catalog.db."""
import argparse
import json
import sqlite3
from pathlib import Path
from collections import Counter, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO
from usearch.index import Index

import common as C
from build_index import embed, session


def sample_frames(path, fps, max_frames):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Impossible de lire la vidéo : {path}")
    step = max(1.0, (cap.get(cv2.CAP_PROP_FPS) or fps) / fps)
    frames, i, nxt = [], 0, 0.0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= nxt:
            frames.append(frame)
            nxt += step
        i += 1
    cap.release()
    return frames


def to_lab(rgb_uint8):
    a = np.float32(rgb_uint8).reshape(-1, 1, 3) / 255
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def center_lab(crops):
    centers = []
    for c in crops:
        h, w = c.shape[:2]
        mid = c[h // 3:max(2 * h // 3, h // 3 + 1), w // 3:max(2 * w // 3, w // 3 + 1)]
        centers.append(np.median(to_lab(mid), axis=0))
    return np.median(centers, axis=0)


class ColorMatcher:
    def __init__(self, colors):
        self.ids = list(colors)
        self.names = [colors[i]["name"] for i in self.ids]
        rgb = [[int(colors[i]["rgb"][k:k + 2], 16) for k in (0, 2, 4)] for i in self.ids]
        self.lab = to_lab(np.uint8(rgb))
        # Couleurs confirmées sur de vraies vidéos : prototypes supplémentaires.
        learned = C.REAL_DIR / "colors.json"
        if learned.exists():
            for cid, lab in json.loads(learned.read_text(encoding="utf-8")):
                if str(cid) in colors:
                    self.ids.append(str(cid))
                    self.names.append(colors[str(cid)]["name"])
                    self.lab = np.vstack([self.lab, np.float32(lab)])

    def __call__(self, crops, usage=None):
        """usage : {couleur: fréquence} de la pièce reconnue. On ne choisit que parmi les
        couleurs dans lesquelles elle existe vraiment (hors raretés < 0,5 %)."""
        distance = np.linalg.norm(self.lab - center_lab(crops), axis=1)
        if usage:
            total = sum(usage.values())
            allowed = np.array([usage.get(i, 0) >= 0.005 * total for i in self.ids])
            if allowed.any():
                distance = np.where(allowed, distance, np.inf)
        k = int(distance.argmin())
        return int(self.ids[k]), self.names[k]


CROP_VERSION = 3
STUD_MIX = 0.0   # poids de l'accord « dimensions en tenons prédites / dimensions du candidat »
# Les deux étages se trompent sur des pièces différentes : leurs scores s'additionnent.
# Mesuré sur les vraies boîtes de l'examen (premier étage du tour 4) : 83,8 % é1, 81,3 % é2, 84,7 % à 1,5 é1 + é2.
FIRST_WEIGHT = 1.5  # par défaut ; remesuré après chaque entraînement (evaluate balance -> balance.json)
HEAD_MIX = 1.0  # part du classifieur appris (le reste : l'index). Mesuré sur l'examen : 76,8 % seul, 73,4 % à 0,7, 65,6 % index seul


# Vues gardées par piste. Mesuré à l'examen : 5 plus grandes 78,0 %, 5 plus sûres 78,3 %,
# toutes (12) 78,9 % : les plus grandes boîtes débordent souvent sur une voisine, le vote de
# toutes les vues les compense. Plafond pour les longues vidéos : les plus sûres d'abord.
# Niveau orange : les deux premiers candidats sont trop proches pour trancher sur ces vues.
# Mesuré (vraies boîtes) : à 0,03, 22 % des pièces en orange, 74 % des erreurs signalées,
# 95 % des vertes justes.
ORANGE_MARGIN = 0.03
# Filtres de vues, mesurés à l'examen et laissés éteints : écarter les vues recouvertes par une
# voisine (50 % : 78,0 %, 30 % : 76,5 %) ou en désaccord avec la piste (0,05 : 78,3 %, 0,1 : 78,7 %)
# fait toujours moins bien que le vote de toutes les vues (78,9 %).
VIEW_OVERLAP = 0.0  # > 0 : écarte les vues dont la boîte est couverte à ce point par une autre détection
VIEW_TRIM = 0.0     # > 0 : écarte les vues qui s'éloignent de l'avis de la piste (piste mélangée)
CROP_PICK = "all"  # area (plus grandes), conf, median (taille typique), all
CROP_VIEWS = 16


def covered(box, others):
    """Part de la boîte couverte par la plus envahissante des autres détections de l'image."""
    area = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
    best = 0.0
    for o in others:
        if o == box or (abs(o[0] - box[0]) < 0.5 and abs(o[1] - box[1]) < 0.5 and abs(o[2] - box[2]) < 0.5):
            continue
        w, h = min(box[2], o[2]) - max(box[0], o[0]), min(box[3], o[3]) - max(box[1], o[1])
        if w > 0 and h > 0:
            best = max(best, w * h / area)
    return best


def pick_views(hits, how=None, n=None):
    """Vues d'une piste soumises à la reconnaissance. Les plus grandes boîtes débordent souvent
    sur une voisine ; la taille typique de la piste est plus sûre."""
    how, n = how or CROP_PICK, n or CROP_VIEWS
    if how == "all":
        return hits if len(hits) <= n else sorted(hits, key=lambda h: -h[4])[:n]
    if how == "conf":
        return sorted(hits, key=lambda h: -h[4])[:n]
    if how == "median":
        mid = float(np.median([h[0] for h in hits]))
        return sorted(hits, key=lambda h: abs(np.log(max(h[0], 1) / max(mid, 1))))[:n]
    return sorted(hits, key=lambda h: -h[0])[:n]


def square_crop(img, box, pad=0.15, focus=True):
    """Découpe carrée centrée sur la boîte. focus : ce qui dépasse de la boîte (pièces voisines,
    fond) est flouté et atténué, pour que la reconnaissance regarde la pièce et pas son
    entourage ; appliqué pareil à l'entraînement et au scan."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = int(np.ceil(side / 2))
    padded = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REPLICATE)
    icx, icy = int(cx) + r, int(cy) + r
    crop = padded[icy - r:icy + r, icx - r:icx + r]
    if not focus or crop.size == 0:
        return crop
    mask = np.zeros(crop.shape[:2], np.float32)
    bx0, by0 = int(x0 - cx + r), int(y0 - cy + r)
    bx1, by1 = int(np.ceil(x1 - cx + r)), int(np.ceil(y1 - cy + r))
    mask[max(by0, 0):by1, max(bx0, 0):bx1] = 1
    k = max(3, (2 * r) // 12 * 2 + 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]
    blur = cv2.GaussianBlur(crop, (0, 0), max(2.0, r / 6))
    dull = blur.astype(np.float32) * 0.4 + 128 * 0.6
    return (crop * mask + dull * (1 - mask)).astype(np.uint8)


def match_sets(found, parts, top=10):
    # Toutes les références d'une même forme comptent comme une seule pièce.
    group = {num: part for part, v in parts.items() for num in v["rebrickable"]}
    have = Counter()
    for item in found:
        have[item["part"]] += item["count"]
    if not have:
        return []
    db = sqlite3.connect(f"{C.CATALOG_DB.as_uri()}?mode=ro", uri=True)
    need = defaultdict(Counter)
    for set_num, part_num, q in db.execute(
        "SELECT set_num, part_num, SUM(quantity) FROM set_parts"
        " WHERE is_spare = 0 GROUP BY set_num, part_num"
    ):
        need[set_num][group.get(part_num, part_num)] += q
    names = dict(db.execute("SELECT set_num, name FROM sets"))
    db.close()
    out = []
    for set_num, req in need.items():
        owned = sum(min(q, have[p]) for p, q in req.items())
        if owned:
            total = sum(req.values())
            out.append({"set_num": set_num, "name": names.get(set_num, ""),
                        "owned": owned, "required": total,
                        "coverage": round(owned / total, 4)})
    return sorted(out, key=lambda s: (-s["coverage"], -s["owned"]))[:top]


class Scanner:
    def __init__(self):
        for f in (C.DETECTOR_ONNX, C.EMBEDDER_ONNX, C.INDEX_FILE, C.INDEX_META):
            if not f.exists():
                raise SystemExit(f"{f.name} introuvable : entraîne les modèles et lance `brick.py index`.")
        manifest = C.load_manifest()
        self.parts = manifest["parts"]
        self.color = ColorMatcher(manifest["colors"])
        self.embedder = session(C.EMBEDDER_ONNX)
        self.labels = json.loads(C.INDEX_META.read_text(encoding="utf-8"))
        self.index = Index(ndim=self.embedder.get_outputs()[0].shape[1], metric="cos")
        self.index.load(C.INDEX_FILE.read_bytes())
        # Classifieur appris (plus fiable que les plus proches voisins sur des pièces en vrac) ;
        # l'index garde les pièces ajoutées et les corrections faites depuis le dernier entraînement.
        self.head, self.head_labels = None, []
        if C.HEAD_FILE.exists() and C.HEAD_META.exists():
            self.head = np.load(C.HEAD_FILE)
            self.head_labels = json.loads(C.HEAD_META.read_text(encoding="utf-8"))
        self.studs = dict(np.load(C.STUDS_FILE)) if C.STUDS_FILE.exists() else None
        # Second étage (facultatif) : il ne tranche qu'entre les premiers candidats de l'encodeur.
        self.rerank = None
        balance = C.MODELS_DIR / "balance.json"
        self.first_weight = (json.loads(balance.read_text(encoding="utf-8"))["first_weight"]
                             if balance.exists() else FIRST_WEIGHT)
        if C.RERANK_ONNX.exists() and C.RERANK_HEAD.exists() and C.RERANK_META.exists():
            labels = json.loads(C.RERANK_META.read_text(encoding="utf-8"))
            if labels == self.head_labels:
                self.rerank = (session(C.RERANK_ONNX), np.load(C.RERANK_HEAD),
                               dict(np.load(C.RERANK_STUDS)) if C.RERANK_STUDS.exists() else None)

    @staticmethod
    def stud_logp(studs, vecs):
        """log P(dimensions en tenons de chaque pièce | découpes), moyenné sur les vues."""
        n, dims = int(studs["max_studs"]) + 1, studs["dims"]
        logits = (vecs @ studs["weight"].T + studs["bias"]).reshape(len(vecs), dims.shape[1], n)
        logits -= logits.max(2, keepdims=True)
        logp = (logits - np.log(np.exp(logits).sum(2, keepdims=True))).mean(0)
        return sum(np.where(dims[:, d] >= 0, logp[d, dims[:, d].clip(0)], 0.0) for d in range(dims.shape[1]))

    def candidates(self, crops, stud_mix=None, rerank=True):
        """[(pièce, score)] du meilleur au moins bon, sur toutes les vues d'une même pièce."""
        stud_mix = STUD_MIX if stud_mix is None else stud_mix
        vecs = embed(self.embedder, crops)
        if VIEW_TRIM and len(crops) >= 4:
            # Piste mélangée (deux pièces sous le même numéro) : on garde les vues d'accord entre elles.
            mean = vecs.mean(0)
            agree = vecs @ (mean / np.linalg.norm(mean))
            keep = agree >= np.median(agree) - VIEW_TRIM
            vecs, crops = vecs[keep], [c for c, k in zip(crops, keep) if k]
        score = (vecs @ self.head.T).mean(0)
        if self.studs is not None and stud_mix:
            score = score + stud_mix * self.stud_logp(self.studs, vecs)
        order = np.argsort(-score)
        if rerank and self.rerank is not None:
            sess, head, studs = self.rerank
            v2 = embed(sess, crops)
            s2 = (v2 @ head.T).mean(0)
            if studs is not None and stud_mix:
                s2 = s2 + stud_mix * self.stud_logp(studs, v2)
            w = self.first_weight
            score = (w * score + s2) / (1 + w)
            order = np.argsort(-score)
        return [(self.head_labels[k], float(score[k])) for k in order[:10]]

    def classify(self, crops, mix=None):
        """mix : part du classifieur dans le score (le reste : l'index). None = HEAD_MIX."""
        mix = HEAD_MIX if mix is None else mix
        if self.head is not None and mix >= 1:
            return self.candidates(crops)[0]
        vecs = embed(self.embedder, crops)
        votes = defaultdict(float)
        if self.head is not None and mix > 0:
            sims = (vecs @ self.head.T).mean(0)
            for k in np.argsort(-sims)[:10]:
                votes[self.head_labels[k]] += mix * float(sims[k])
        if mix < 1 or self.head is None:
            share = 1.0 if self.head is None else 1 - mix
            for vec in vecs:
                res = self.index.search(vec, 10)
                best = {}
                for key, dist in zip(res.keys, res.distances):
                    label = self.labels[int(key)]
                    best[label] = max(best.get(label, 0.0), 1 - float(dist))
                for label, sim in best.items():
                    votes[label] += share * sim / len(crops)
        return max(votes.items(), key=lambda kv: kv[1])

    def scan(self, video, fps=6, max_frames=30, conf=0.25, min_hits=3,
             progress=None, save_to=None):
        """progress(pourcent, message, pièce_ou_None). save_to : dossier où garder
        frames, crops et boîtes pour la correction dans l'interface."""
        report = progress or (lambda *_: None)
        report(1, "Lecture de la vidéo", None)
        # `video` : un fichier, ou directement une liste d'images BGR (examen synthétique).
        frames = video if isinstance(video, list) else sample_frames(video, fps, max_frames)
        if not frames:
            raise ValueError("La vidéo ne contient aucune image lisible")
        # Nouvelle instance par vidéo : l'état ByteTrack ne doit pas fuir d'un scan à l'autre.
        detector = YOLO(str(C.DETECTOR_ONNX), task="detect")
        tracks, frame_boxes = defaultdict(list), defaultdict(list)
        for i, frame in enumerate(frames):
            report(5 + int(55 * i / len(frames)), f"Détection : image {i + 1}/{len(frames)}", None)
            r = detector.track(frame, persist=True, tracker=str(Path(__file__).with_name("tracker.yaml")),
                               conf=conf, verbose=False)[0]
            if r.boxes.id is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_boxes[i] = r.boxes.xyxy.tolist()
            for tid, box, score in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                area = (box[2] - box[0]) * (box[3] - box[1])
                tracks[tid].append((area, square_crop(rgb, box), i, [round(v, 1) for v in box], score))
        kept = [h for h in tracks.values() if len(h) >= min(min_hits, len(frames))]
        counts, scores, details = Counter(), defaultdict(list), []
        for n, hits in enumerate(kept):
            views = pick_views(hits)
            if VIEW_OVERLAP:
                # Vue cachée en partie par une voisine : boîte tronquée ou débordante.
                clear = [h for h in views if covered(h[3], frame_boxes[h[2]]) < VIEW_OVERLAP]
                views = clear if len(clear) >= 3 else sorted(views, key=lambda h: covered(h[3], frame_boxes[h[2]]))[:3]
            crops = [h[1] for h in views if h[1].size]
            if not crops:
                continue
            ranked = self.candidates(crops) if self.head is not None and HEAD_MIX >= 1 else None
            part, score = ranked[0] if ranked else self.classify(crops)
            cid, cname = self.color(crops, self.parts.get(part, {}).get("colors"))
            counts[part, cid, cname] += 1
            scores[part, cid, cname].append(score)
            item = {"id": len(details), "part": part, "color_id": cid, "color": cname,
                    "score": round(float(score), 3), "crops": len(crops),
                    "candidates": [[p, round(float(v), 4)] for p, v in ranked[:3]] if ranked else [],
                    "orange": bool(ranked and len(ranked) > 1 and ranked[0][1] - ranked[1][1] < ORANGE_MARGIN),
                    "boxes": {str(h[2]): h[3] for h in hits}}
            if save_to:
                for k, crop in enumerate(crops):
                    write_jpg(save_to / "crops" / f"{item['id']}_{k}.jpg", crop)
            details.append(item)
            report(60 + int(38 * (n + 1) / len(kept)), f"Reconnaissance : pièce {n + 1}/{len(kept)}", item)
        if save_to:
            for i, frame in enumerate(frames):
                write_jpg(save_to / "frames" / f"{i}.jpg", frame, bgr=True)
        found = [{"part": p, "color_id": cid, "color": cname, "count": n,
                  "score": round(float(np.mean(scores[p, cid, cname])), 3)}
                 for (p, cid, cname), n in counts.most_common()]
        h, w = frames[0].shape[:2]
        return {"frames": len(frames), "width": w, "height": h, "parts": found,
                "tracks": details, "sets": match_sets(found, self.parts)}


def write_jpg(path, image, bgr=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image if bgr else cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 88])
    buf.tofile(str(path))  # imwrite échoue sur les chemins non ASCII sous Windows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=6)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-hits", type=int, default=3)
    a = ap.parse_args()
    result = Scanner().scan(a.video, fps=a.fps, conf=a.conf, min_hits=a.min_hits)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
