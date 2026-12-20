"""Point d'entrée unique du pipeline.

  brick.py auto                        TOUT enchaîner, avec reprise après coupure (= LANCER.bat)
  brick.py publish / pull              envoyer / récupérer les modèles (Release GitHub)
  brick.py showcase [--push]           aperçus annotés + score dans le README (et envoi GitHub)
  brick.py assets                      import auto : Blender, LDraw, poids, mapping catalogue
  brick.py generate scenes --count 800 vidéos synthétiques + labels YOLO
  brick.py generate refs --views 24    vues de référence de chaque pièce
  brick.py train detector              YOLO11s -> detector.onnx
  brick.py train embedder              DINOv2-small + ArcFace -> embedder.onnx
  brick.py index                       index vectoriel usearch
  brick.py scan ma_video.mp4           pièces détectées + sets compatibles
  brick.py serve                       page de test + API sur http://127.0.0.1:8081
  brick.py web                         idem, avec le catalogue et le navigateur ouvert (= TESTER.bat)
"""
import subprocess
import sys

import common as C


def run(cmd):
    raise SystemExit(subprocess.call([str(x) for x in cmd]))


def script(name, args):
    run([sys.executable, C.ML_DIR / name, *args])


def main():
    argv = sys.argv[1:]
    match argv:
        case ["auto", *rest]:
            script("auto.py", rest)
        case ["assets", *rest]:
            script("fetch_assets.py", rest)
        case ["generate", ("scenes" | "refs") as mode, *rest]:
            from fetch_assets import find_blender

            exe = find_blender()
            if not exe:
                raise SystemExit("Blender introuvable : lance d'abord `brick.py assets`.")
            run([exe, "-b", "--factory-startup", "--python-exit-code", "1",
                 "-P", C.ML_DIR / "blender" / "generate_scene.py", "--", mode, *rest])
        case ["train", ("detector" | "embedder") as what, *rest]:
            script(f"train_{what}.py", rest)
        case ["crops", *rest]:
            script("crops.py", rest)
        case ["evaluate", *rest]:
            script("evaluate.py", rest or ["exam"])
        case ["video", *rest]:
            script("progress.py", rest)
        case ["showcase", *rest]:
            script("showcase.py", rest)
        case [("publish" | "pull") as action, *rest]:
            script("share.py", [action, *rest])
        case ["index", *rest]:
            script("build_index.py", rest)
        case ["scan", *rest]:
            script("scan.py", rest)
        case ["serve", *rest]:
            script("api.py", rest)
        case ["web", *rest]:
            script("api.py", ["--web", *rest])
        case _:
            print(__doc__)
            raise SystemExit(0 if argv in ([], ["-h"], ["--help"]) else 2)


if __name__ == "__main__":
    main()
