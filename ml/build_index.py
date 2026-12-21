"""Calcule les embeddings des rendus de référence et construit l'index usearch.
À relancer après l'ajout de pièces : aucun réentraînement nécessaire."""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import onnxruntime as ort
from usearch.index import Index

import common as C
import hardware


def session(path):
    if hasattr(ort, "preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
        ort.preload_dlls()
    wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(
        str(path), providers=[p for p in wanted if p in ort.get_available_providers()]
    )


def embed(sess, images_rgb, batch=32):
    mean, std = np.float32(C.MEAN), np.float32(C.STD)
    # Taille d'entrée fixée à l'export : un encodeur entraîné en 336 se lit en 336.
    side = sess.get_inputs()[0].shape[2]
    side = side if isinstance(side, int) else C.IMG_SIZE
    out = []
    for i in range(0, len(images_rgb), batch):
        x = np.stack([
            (cv2.resize(im, (side, side)).astype(np.float32) / 255 - mean) / std
            for im in images_rgb[i:i + batch]
        ]).transpose(0, 3, 1, 2)
        out.append(sess.run(None, {"image": np.ascontiguousarray(x)})[0])
    return np.concatenate(out)


def load_rgb(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    if not C.EMBEDDER_ONNX.exists():
        raise SystemExit("embedder.onnx introuvable : lance `brick.py train embedder`.")
    sess = session(C.EMBEDDER_ONNX)
    batch = hardware.inference_batch(hardware.gpus() if "CUDAExecutionProvider" in sess.get_providers() else [])
    index, labels = None, []
    entries = list(C.part_images())
    paths, names = [], []

    def flush():
        nonlocal index
        if not paths:
            return
        vecs = embed(sess, list(readers.map(load_rgb, paths)), batch)
        if index is None:
            index = Index(ndim=vecs.shape[1], metric="cos")
        index.add(np.arange(len(labels), len(labels) + len(vecs)), vecs)
        labels.extend(names)
        paths.clear()
        names.clear()

    # Lectures en parallèle et lots à cheval sur plusieurs pièces : la carte reste alimentée.
    with ThreadPoolExecutor(hardware.workers()) as readers:
        for n, (part, renders, synth, real) in enumerate(entries, 1):
            # Quelques découpes « vues par la caméra » aident autant que les rendus propres.
            for p in [*renders, *synth[-12:], *real]:
                paths.append(p)
                names.append(part)
            if len(paths) >= batch * 4 or n == len(entries):
                flush()
            if n % 500 == 0 or n == len(entries):
                print(f"{n}/{len(entries)} pièces indexées", flush=True)
    if index is None:
        raise SystemExit("Aucun rendu de référence : lance `brick.py generate refs`.")
    # save() en mémoire puis écriture Python : sûr avec les chemins non ASCII.
    C.INDEX_FILE.write_bytes(bytes(index.save()))
    C.INDEX_META.write_text(json.dumps(labels), encoding="utf-8")
    print(f"Index : {len(labels)} vecteurs -> {C.INDEX_FILE}")


if __name__ == "__main__":
    main()
