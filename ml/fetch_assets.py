"""Import automatique : Blender portable, bibliothèque LDraw, poids des modèles,
et correspondance entre les pièces de catalog.db et les fichiers LDraw.

Idempotent : ce qui est déjà présent n'est pas retéléchargé.
"""
import argparse
import csv
import gzip
import json
import os
import re
import shutil
import sqlite3
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import common as C

LDRAW_URL = "https://library.ldraw.org/library/updates/complete.zip"
BLENDER_VERSION = "4.2.9"
BLENDER_URL = (
    "https://download.blender.org/release/Blender4.2/"
    f"blender-{BLENDER_VERSION}-windows-x64.zip"
)
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{}.pt"


def download(url, dest: Path):
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "brick-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, shown = 0, -10
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            pct = done * 100 // total if total else 0
            if pct >= shown + 10:
                shown = pct
                print(f"    {dest.name}: {done >> 20} Mo ({pct}%)", flush=True)
    if total and done != total:
        raise SystemExit(f"Téléchargement incomplet de {url} ({done}/{total} octets)")
    os.replace(part, dest)
    return dest


def extract(archive: Path, dest: Path):
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp)
    entries = list(tmp.iterdir())
    root = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp
    os.replace(root, dest)
    shutil.rmtree(tmp, ignore_errors=True)


def find_blender():
    env = os.environ.get("BLENDER_EXE")
    if env and Path(env).exists():
        return Path(env)
    local = C.TOOLS_DIR / "blender" / "blender.exe"
    if local.exists():
        return local
    found = shutil.which("blender")
    return Path(found) if found else None


def get_blender():
    exe = find_blender()
    if exe:
        print(f"  Blender : {exe}")
        return
    if sys.platform != "win32":
        raise SystemExit("Installe Blender 4.2 puis définis BLENDER_EXE.")
    archive = download(BLENDER_URL, C.TOOLS_DIR / "blender.zip")
    print("  Extraction de Blender...")
    extract(archive, C.TOOLS_DIR / "blender")
    archive.unlink()
    print(f"  Blender : {find_blender()}")


def get_ldraw():
    if not (C.LDRAW_DIR / "LDConfig.ldr").exists():
        archive = download(LDRAW_URL, C.DATA_DIR / "ldraw-complete.zip")
        print("  Extraction de LDraw...")
        shutil.rmtree(C.LDRAW_DIR, ignore_errors=True)
        extract(archive, C.LDRAW_DIR)
        archive.unlink()
    n = sum(1 for _ in (C.LDRAW_DIR / "parts").glob("*.dat"))
    print(f"  LDraw : {n} fichiers de pièces")


def get_weights(detector, backbone):
    download(YOLO_URL.format(detector), C.WEIGHTS_DIR / f"{detector}.pt")
    print(f"  Détecteur : {detector}.pt")
    os.environ.setdefault("HF_HOME", str(C.WEIGHTS_DIR / "hf"))
    import timm

    timm.create_model(C.BACKBONES[backbone], pretrained=True, num_classes=0)
    print(f"  Encodeur  : {C.BACKBONES[backbone]}")


def build_manifest():
    """Associe chaque part_num Rebrickable de catalog.db à un fichier LDraw."""
    files = {p.stem.lower() for p in (C.LDRAW_DIR / "parts").glob("*.dat")}

    # Rebrickable relie impressions / variantes de moule à leur pièce parente.
    parents = {}
    rel_path = C.REBRICKABLE_CACHE / "part_relationships.csv.gz"
    try:
        download(
            "https://cdn.rebrickable.com/media/downloads/part_relationships.csv.gz",
            rel_path,
        )
        with gzip.open(rel_path, "rt", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["rel_type"] in ("P", "M", "A", "T"):
                    parents.setdefault(r["child_part_num"], []).append(
                        r["parent_part_num"]
                    )
    except OSError as e:
        print(f"  (part_relationships indisponible, mapping par nom seul : {e})")

    def resolve(num):
        n = num.lower()
        base = re.sub(r"(pr|pat|pb|px|ps)\d.*$", "", n)
        cands = [n] + [p.lower() for p in parents.get(num, [])] + [base]
        cands.append(re.sub(r"(?<=\d)[a-z]$", "", base))
        cands += [base + s for s in "abc"]
        return next((c for c in cands if c in files), None)

    with sqlite3.connect(f"{C.CATALOG_DB.as_uri()}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT part_num, color_id, SUM(quantity) FROM set_parts"
            " GROUP BY part_num, color_id"
        ).fetchall()
        colors = {
            int(i): {"name": n, "rgb": rgb}
            for i, n, rgb in db.execute(
                "SELECT DISTINCT color_id, color_name, color_rgb FROM set_parts"
            )
            if int(i) >= 0 and int(i) != 9999
        }
    db.close()

    parts, missing = {}, Counter()
    for num, color, qty in rows:
        ld = resolve(num)
        if not ld:
            missing[num] += qty
            continue
        p = parts.setdefault(ld, {"rebrickable": [], "colors": {}, "quantity": 0})
        if num not in p["rebrickable"]:
            p["rebrickable"].append(num)
        if color in colors:
            p["colors"][str(color)] = p["colors"].get(str(color), 0) + qty
        p["quantity"] += qty

    # Les plus fréquentes d'abord : `--max-parts N` prend ainsi les N plus utiles.
    ordered = dict(sorted(parts.items(), key=lambda kv: -kv[1]["quantity"]))
    C.MANIFEST.write_text(
        json.dumps(
            {"parts": ordered, "colors": colors, "unmapped": dict(missing)},
            indent=1,
        ),
        encoding="utf-8",
    )
    total = sum(q for _, _, q in rows)
    ok = total - sum(missing.values())
    nums = len({r[0] for r in rows})
    print(f"  Catalogue : {nums - len(missing)}/{nums} références mappées "
          f"-> {len(ordered)} géométries LDraw ({100 * ok / max(total, 1):.1f}% des pièces en volume)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--detector", default="yolo11s", choices=["yolo11n", "yolo11s"])
    ap.add_argument("--backbone", default="dinov2", choices=list(C.BACKBONES))
    ap.add_argument("--skip-blender", action="store_true")
    ap.add_argument("--skip-weights", action="store_true")
    a = ap.parse_args()
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Blender")
    if not a.skip_blender:
        get_blender()
    print("[2/4] Bibliothèque LDraw")
    get_ldraw()
    print("[3/4] Poids des modèles")
    if not a.skip_weights:
        get_weights(a.detector, a.backbone)
    print("[4/4] Pièces du catalogue -> LDraw")
    build_manifest()


if __name__ == "__main__":
    main()
