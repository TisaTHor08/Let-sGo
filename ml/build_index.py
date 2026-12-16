"""Calcule les embeddings des rendus de référence et construit l'index usearch.
À relancer après l'ajout de pièces : aucun réentraînement nécessaire."""
import json

import cv2
import numpy as np
import onnxruntime as ort
from usearch.index import Index

import common as C


def session(path):
    if hasattr(ort, "preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
        ort.preload_dlls()
    wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(
        str(path), providers=[p for p in wanted if p in ort.get_available_providers()]
    )


def embed(sess, images_rgb, batch=32):
    mean, std = np.float32(C.MEAN), np.float32(C.STD)
    out = []
    for i in range(0, len(images_rgb), batch):
        x = np.stack([
            (cv2.resize(im, (C.IMG_SIZE, C.IMG_SIZE)).astype(np.float32) / 255 - mean) / std
            for im in images_rgb[i:i + batch]
        ]).transpose(0, 3, 1, 2)
        out.append(sess.run(None, {"image": np.ascontiguousarray(x)})[0])
    return np.concatenate(out)


def main():
    if not C.EMBEDDER_ONNX.exists():
        raise SystemExit("embedder.onnx introuvable : lance `brick.py train embedder`.")
    sess = session(C.EMBEDDER_ONNX)
    index, labels = None, []
    dirs = [d for d in sorted(C.REFS_DIR.iterdir()) if (d / ".done").exists()]
    for n, d in enumerate(dirs, 1):
        images = []
        for p in [*sorted(d.glob("*.jpg")), *sorted((C.REAL_CROPS / d.name).glob("*.jpg"))]:
            img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not images:
            continue
        vecs = embed(sess, images)
        if index is None:
            index = Index(ndim=vecs.shape[1], metric="cos")
        index.add(np.arange(len(labels), len(labels) + len(vecs)), vecs)
        labels += [d.name] * len(vecs)
        if n % 100 == 0 or n == len(dirs):
            print(f"{n}/{len(dirs)} pièces indexées", flush=True)
    if index is None:
        raise SystemExit("Aucun rendu de référence : lance `brick.py generate refs`.")
    # save() en mémoire puis écriture Python : sûr avec les chemins non ASCII.
    C.INDEX_FILE.write_bytes(bytes(index.save()))
    C.INDEX_META.write_text(json.dumps(labels), encoding="utf-8")
    print(f"Index : {len(labels)} vecteurs -> {C.INDEX_FILE}")


if __name__ == "__main__":
    main()
