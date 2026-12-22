"""Vitrine : après chaque examen, deux images d'exemple annotées et le score dans le README,
poussés sur GitHub. Vert : bonne pièce. Orange : hésite entre des pièces de même forme vue
d'ici (à refilmer). Rouge : trouvée mais mal identifiée. Gris : pas trouvée.

  showcase.py          met à jour les images et le README (sans envoyer)
  showcase.py --push   puis commit et push (README.md et docs/ seulement)
"""
import json
import subprocess
import sys
import time

import cv2

import common as C
from evaluate import EVAL, iou, read_image, same_shape, scenes
from scan import Scanner

DOCS = C.PROJECT_DIR / "docs"
README = C.PROJECT_DIR / "README.md"
START, END = "<!-- SCORE -->", "<!-- /SCORE -->"
GREEN, RED, GREY, WHITE = (80, 200, 60), (50, 50, 235), (150, 150, 150), (245, 245, 245)
ORANGE = (0, 150, 255)


def label(canvas, text, x, y, color):
    for thickness, c in ((3, (0, 0, 0)), (1, color)):
        cv2.putText(canvas, text, (x, max(y, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, thickness, cv2.LINE_AA)


def example(scanner, frames, out):
    """Scanne toute la scène (comme une vraie vidéo), puis annote l'image du milieu."""
    images = [read_image(p) for p, _ in frames]
    result = scanner.scan(images, conf=0.25, min_hits=min(3, len(images)))
    f = len(frames) // 2
    image, truth = images[f], frames[f][1]
    H, W = image.shape[:2]
    tracks = [t for t in result["tracks"] if str(f) in t["boxes"]]
    scale = 2 if W < 1200 else 1
    canvas = cv2.resize(image, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)
    good = found = 0
    used = set()
    for _, part, _, x0, y0, x1, y1 in truth:
        box = (x0 * W, y0 * H, x1 * W, y1 * H)
        best = max((t for t in tracks if t["id"] not in used),
                   key=lambda t: iou(t["boxes"][str(f)], box), default=None)
        if best is not None and iou(best["boxes"][str(f)], box) >= 0.5:
            used.add(best["id"])
            found += 1
            ok = same_shape(scanner.parts, part, best["part"])
            good += ok
            if best.get("orange"):
                color, text = ORANGE, " ou ".join(p for p, _ in best["candidates"][:2]) + " ?"
            elif ok:
                color, text = GREEN, best["part"]
            else:
                color, text = RED, f"{best['part']} (vrai {part})"
            box = best["boxes"][str(f)]
        else:
            color, text = GREY, "non trouvee"
        bx0, by0, bx1, by1 = (int(v * scale) for v in box)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), color, 2)
        label(canvas, text, bx0, by0 - 4, color)
    n = max(len(truth), 1)
    cv2.rectangle(canvas, (0, canvas.shape[0] - 46), (canvas.shape[1], canvas.shape[0]), (20, 20, 20), -1)
    cv2.putText(canvas, f"justes {good}/{len(truth)} ({good / n:.0%})   trouvees {found}/{len(truth)}   "
                        f"(vert : juste, orange : hesite, rouge : faux, gris : non trouvee)",
                (16, canvas.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    buf.tofile(str(out))


def update():
    scanner = Scanner()
    picks = [("apercu-examen.jpg", C.BENCH_DIR), ("apercu-difficile.jpg", C.HARD_DIR)]
    shown = []
    for name, root in picks:
        found = list(scenes(root).values())
        if found:
            example(scanner, found[0], DOCS / name)
            shown.append(name)
    report = json.loads(EVAL.read_text(encoding="utf-8")) if EVAL.exists() else {}
    loop = json.loads((C.DATA_DIR / "loop.json").read_text(encoding="utf-8")) \
        if (C.DATA_DIR / "loop.json").exists() else {}
    pieces = len(set(json.loads(C.INDEX_META.read_text(encoding="utf-8"))))
    curve = " → ".join(f"{h['score']:.0%}" for h in loop.get("history", [])[-10:])
    block = "\n".join([
        START,
        f"## Avancement de l'entraînement",
        "",
        f"Mis à jour automatiquement le {time.strftime('%d/%m/%Y à %H:%M')} (examen du tour {(loop.get('history') or [{}])[-1].get('round', 0)}).",
        "",
        "| Examen (scènes jamais vues à l'entraînement) | |",
        "|---|---|",
        f"| Pièces bien identifiées | **{report.get('score', 0):.1%}** (objectif 80 %) |",
        *([f"| Parmi les pièces annoncées, justes (priorité) | **{report['precision']:.1%}** |"]
          if "precision" in report else []),
        f"| Pièces trouvées | {report.get('found', 0):.1%} |",
        f"| Bonne pièce et bonne couleur | {report.get('color', 0):.1%} |",
        *([f"| Erreurs : non trouvées / boîtes du suivi / reconnaissance | "
           + " / ".join(f"{v:.1%}" for v in report["causes"].values()) + " |"] if "causes" in report else []),
        *([f"| Pièces en orange (hésitation signalée, à refilmer) | {report['orange']['share']:.1%} ; "
           f"vertes justes à {report['orange']['green_correct']:.1%} |"] if "orange" in report else []),
        f"| Pièces connues | {pieces} |",
        f"| Évolution | {curve} |",
        "",
        "Scènes synthétiques, pas de vraies vidéos. Vert : bonne pièce, orange : hésite entre des pièces de "
        "même forme vue d'ici, rouge : trouvée mais mal identifiée, "
        "gris : pas trouvée.",
        "",
        *[f"![{n}](docs/{n})\n" for n in shown],
        END,
    ])
    text = README.read_text(encoding="utf-8")
    if START in text and END in text:
        text = text[:text.index(START)] + block + text[text.index(END) + len(END):]
    else:
        head, sep, rest = text.partition("\n## ")
        text = f"{head.rstrip()}\n\n{block}\n\n{sep.lstrip()}{rest}" if sep else f"{text.rstrip()}\n\n{block}\n"
    README.write_text(text, encoding="utf-8")
    return report, [DOCS / n for n in shown]


def git(*args):
    return subprocess.run(["git", "-C", str(C.PROJECT_DIR), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def push(report, images):
    paths = [str(README), *map(str, images)]
    git("add", "--", *paths)
    msg = f"Avancement : {report.get('score', 0):.1%} à l'examen"
    r = git("commit", "-m", msg, "--", *paths)
    if r.returncode and "nothing" not in (r.stdout + r.stderr):
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    r = git("push")
    if r.returncode:  # quelqu'un a poussé entre-temps : on se remet à jour puis on renvoie
        git("pull", "--rebase", "--autostash")
        r = git("push")
        if r.returncode:
            raise RuntimeError(r.stderr.strip())
    print(f"    README et aperçus envoyés sur GitHub ({msg})", flush=True)


if __name__ == "__main__":
    report, images = update()
    print(f"Aperçus : {', '.join(p.name for p in images)} ; README mis à jour")
    if "--push" in sys.argv:
        push(report, images)
