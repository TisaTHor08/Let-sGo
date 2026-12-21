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
from collections import Counter, defaultdict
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


REBRICKABLE_URL = "https://cdn.rebrickable.com/media/downloads/{}"
# Pas des pièces à reconnaître : autocollants, livrets/porte-clés, décors en carton.
EXCLUDED_CATEGORIES = {"Stickers", "Gear Parts", "Non-System Parts"}
PRINTED = re.compile(r"(pr|pat|pb|px|ps)\d.*$")


def rebrickable(name):
    """Lignes d'un export CSV Rebrickable (téléchargé dans cache/ s'il manque)."""
    path = download(REBRICKABLE_URL.format(name), C.REBRICKABLE_CACHE / name)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def scan_ldraw():
    """Fichiers de pièces LDraw, renvois « ~Moved to » et numéros Rebrickable déclarés."""
    files, moved, keywords = set(), {}, {}
    for path in (C.LDRAW_DIR / "parts").glob("*.dat"):
        stem = path.stem.lower()
        files.add(stem)
        with open(path, encoding="utf-8", errors="replace") as f:
            head = [next(f, "") for _ in range(30)]
        target = re.match(r"0\s+~Moved to\s+(\S+)", head[0])
        if target:
            moved[stem] = target.group(1).lower().removesuffix(".dat")
            continue
        if head[0].startswith(("0 ~", "0 |", "0 _")):
            continue  # sous-ensembles et variantes internes : pas de numéro propre
        for line in head:
            if line.startswith("0 !KEYWORDS"):
                for num in re.findall(r"(?i)\brebrickable\s+([\w.-]+)", line):
                    keywords.setdefault(num.lower(), stem)
    return files, moved, keywords


def build_manifest():
    """Liste des pièces reconnaissables : toute pièce Rebrickable non imprimée présente
    dans au moins 2 sets, plus tout ce qui figure dans catalog.db."""
    categories = {r["id"]: r["name"] for r in rebrickable("part_categories.csv.gz")}
    info = {r["part_num"]: r for r in rebrickable("parts.csv.gz")}
    prints, parents, relatives = set(), {}, {}
    for r in rebrickable("part_relationships.csv.gz"):
        child, parent, kind = r["child_part_num"], r["parent_part_num"], r["rel_type"]
        if kind in ("P", "T"):
            prints.add(child)
            parents.setdefault(child, []).append(parent)
        elif kind in ("M", "A"):  # variantes de moule / équivalents : même forme
            relatives.setdefault(child, []).append(parent)
            relatives.setdefault(parent, []).append(child)

    inventory_set = {r["id"]: r["set_num"] for r in rebrickable("inventories.csv.gz")}
    in_sets, color_use = defaultdict(set), defaultdict(Counter)
    for r in rebrickable("inventory_parts.csv.gz"):
        in_sets[r["part_num"]].add(inventory_set.get(r["inventory_id"]))
        color_use[r["part_num"]][r["color_id"]] += 1

    colors = {
        r["id"]: {"name": r["name"], "rgb": r["rgb"], "trans": r["is_trans"].lower().startswith("t")}
        for r in rebrickable("colors.csv.gz")
        if 0 <= int(r["id"]) != 9999
    }

    db = sqlite3.connect(f"{C.CATALOG_DB.as_uri()}?mode=ro", uri=True)
    owned = Counter(dict(db.execute("SELECT part_num, SUM(quantity) FROM set_parts GROUP BY part_num")))
    owned_names = dict(db.execute("SELECT part_num, MAX(part_name) FROM set_parts GROUP BY part_num"))
    db.close()

    generic = {
        num for num, row in info.items()
        if len(in_sets[num]) >= 2 and num not in prints and not PRINTED.search(num)
        and categories.get(row["part_cat_id"]) not in EXCLUDED_CATEGORIES
    }

    files, moved, keywords = scan_ldraw()

    def lookup(num):
        # Le nom de fichier exact prime ; les mots-clés ne servent qu'à défaut.
        stem = num if num in files else keywords.get(num)
        for _ in range(5):
            if stem not in moved:
                break
            stem = moved[stem]
        return stem if stem in files else None

    def variants(num):
        n = num.lower()
        yield n
        yield from (x.lower() for x in relatives.get(num, []))
        assembly = re.fullmatch(r"(.+?)c\d+(?:h\d+)?[a-z]?", n)
        if assembly:  # jambes, leviers... : même forme, couleurs différentes
            yield from (assembly.group(1) + s for s in ("c00", "c01"))
            return  # surtout pas la pièce de base seule, ce serait une autre forme
        for name in (num, *parents.get(num, [])):
            base = PRINTED.sub("", name.lower())
            yield base
            trimmed = re.sub(r"(?<=\d)[a-z]$", "", base)
            yield trimmed
            yield from (trimmed + s for s in "abc")

    groups = defaultdict(list)  # même géométrie -> une seule classe
    for num in sorted(generic | set(owned)):
        stem = next(filter(None, map(lookup, variants(num))), None)
        groups[stem or "?" + num].append(num)

    parts = {}
    for key, nums in groups.items():
        main_num = max(nums, key=lambda n: (owned[n], len(in_sets[n]), -len(n), n))
        use = Counter()
        for n in nums:
            use.update({c: q for c, q in color_use[n].items() if c in colors})
        parts[main_num] = {
            "ldraw": None if key.startswith("?") else key,
            "name": info.get(main_num, {}).get("name") or owned_names.get(main_num, main_num),
            "rebrickable": nums,
            "colors": dict(use.most_common()),
            "owned": sum(owned[n] for n in nums),
            "quantity": len(set().union(*(in_sets[n] for n in nums))),
        }

    # D'abord les pièces de catalog.db, puis les plus répandues : `--max-parts N` suit cet ordre.
    ordered = dict(sorted(parts.items(), key=lambda kv: (-kv[1]["owned"], -kv[1]["quantity"], kv[0])))
    C.MANIFEST.write_text(
        json.dumps({"version": C.MANIFEST_VERSION, "parts": ordered, "colors": colors}, indent=1),
        encoding="utf-8",
    )
    with_3d = [v for v in ordered.values() if v["ldraw"]]
    n3d = sum(len(v["rebrickable"]) for v in with_3d)
    total = sum(len(v["rebrickable"]) for v in ordered.values())
    print(f"  Pièces : {total} références -> {len(ordered)} entrées dans la liste")
    print(f"           {len(with_3d)} formes avec modèle 3D ({n3d} références) : entraînables")
    print(f"           {total - n3d} références sans modèle 3D : sélectionnables, apprises par correction")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--detector", default="yolo11s", choices=["yolo11n", "yolo11s", "yolo11m"])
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
