"""Génération de données synthétiques dans Blender 4.2 (headless).

  blender -b --factory-startup -P generate_scene.py -- scenes --count 100
  blender -b --factory-startup -P generate_scene.py -- refs --views 24

scenes : pièces lâchées sur une table, caméra en courbe de Bézier,
         frames JPEG + labels YOLO (classe unique lego_part).
refs   : vues multi-angles de chaque pièce seule, pour l'encodeur et l'index.
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

LDU = 0.04  # 1 LDU = 0,4 mm ; 1 unité Blender = 1 cm


class LDrawLibrary:
    def __init__(self, root):
        self.files = {}
        for folder in ("models", "p", "parts"):  # parts gagne en cas d'homonymie
            base = root / folder
            if base.exists():
                for f in base.rglob("*.dat"):
                    self.files[f.relative_to(base).as_posix().lower()] = f
        self.cache = {}

    def triangles(self, name):
        """Liste de (code_couleur, (p0, p1, p2)) en coordonnées LDraw locales."""
        key = name.replace("\\", "/").lower()
        if key in self.cache:
            return self.cache[key]
        out = self.cache[key] = []
        path = self.files.get(key)
        if path is None:
            return out
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.split()
            if not t or t[0] not in ("1", "3", "4"):
                continue
            color = int(t[1], 0)
            if t[0] == "1":
                x, y, z, a, b, c, d, e, f, g, h, i = map(float, t[2:14])
                for sub_color, tri in self.triangles(" ".join(t[14:])):
                    out.append((color if sub_color == 16 else sub_color, tuple(
                        (a * px + b * py + c * pz + x,
                         d * px + e * py + f * pz + y,
                         g * px + h * py + i * pz + z) for px, py, pz in tri)))
            else:
                n = int(t[0])
                v = [tuple(map(float, t[2 + 3 * k:5 + 3 * k])) for k in range(n)]
                out.append((color, (v[0], v[1], v[2])))
                if n == 4:
                    out.append((color, (v[0], v[2], v[3])))
        return out


def load_palette(root):
    palette = {}
    for line in (root / "LDConfig.ldr").read_text(encoding="utf-8").splitlines():
        t = line.split()
        if "!COLOUR" in t and "CODE" in t and "VALUE" in t:
            code = int(t[t.index("CODE") + 1])
            h = t[t.index("VALUE") + 1].lstrip("#")
            srgb = [int(h[k:k + 2], 16) / 255 for k in (0, 2, 4)]
            alpha = int(t[t.index("ALPHA") + 1]) / 255 if "ALPHA" in t else 1.0
            palette[code] = (srgb, alpha, "CHROME" in t or "METAL" in t)
    return palette


def to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


class Materials:
    """Un code entier est une couleur LDraw (détail fixe d'une pièce) ;
    ("rb", id) est la couleur Rebrickable choisie pour le corps de la pièce."""

    def __init__(self, palette, body_colors):
        self.palette, self.body_colors, self.cache = palette, body_colors, {}

    def get(self, code):
        if code in self.cache:
            return self.cache[code]
        if isinstance(code, tuple):
            c = self.body_colors.get(code[1], {"name": "", "rgb": "808080", "trans": False})
            srgb = [int(c["rgb"][k:k + 2], 16) / 255 for k in (0, 2, 4)]
            alpha = 0.5 if c["trans"] else 1.0
            metal = any(w in c["name"] for w in ("Chrome", "Metallic", "Pearl", "Flat Silver"))
        elif code >= 0x2000000:  # couleur directe 0x2RRGGBB
            srgb = [((code >> s) & 255) / 255 for s in (16, 8, 0)]
            alpha, metal = 1.0, False
        else:
            srgb, alpha, metal = self.palette.get(code, ([0.5] * 3, 1.0, False))
        m = bpy.data.materials.new(f"color_{code}")
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*map(to_linear, srgb), 1)
        b.inputs["Roughness"].default_value = 0.22
        b.inputs["Metallic"].default_value = 0.9 if metal else 0.0
        if alpha < 1:
            b.inputs["Transmission Weight"].default_value = 0.9
            b.inputs["IOR"].default_value = 1.46
            b.inputs["Roughness"].default_value = 0.05
        self.cache[code] = m
        return m


def build_mesh(lib, mats, part, color):
    tris = lib.triangles(part + ".dat")
    if not tris:
        return None
    index, verts, faces, codes = {}, [], [], []
    for code, tri in tris:
        face = []
        for x, y, z in tri:
            k = (round(x, 2), round(y, 2), round(z, 2))
            if k not in index:
                index[k] = len(verts)
                verts.append((k[0] * LDU, k[2] * LDU, -k[1] * LDU))  # Y bas -> Z haut
            face.append(index[k])
        if len(set(face)) == 3:
            faces.append(face)
            codes.append(color if code in (16, 24) else code)
    if not faces:
        return None
    lo = Vector(map(min, zip(*verts)))
    hi = Vector(map(max, zip(*verts)))
    center = (lo + hi) / 2
    mesh = bpy.data.meshes.new(part)
    mesh.from_pydata([Vector(v) - center for v in verts], [], faces)
    slots = {}
    for code in codes:
        if code not in slots:
            slots[code] = len(slots)
            mesh.materials.append(mats.get(code))
    mesh.validate()
    if len(mesh.polygons) == len(codes):
        mesh.polygons.foreach_set("material_index", [slots[c] for c in codes])
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.set_sharp_from_angle(angle=math.radians(35))
    obj = bpy.data.objects.new(part, mesh)
    obj["size"] = (hi - lo).length
    obj["center"] = list(center)  # centre du maillage vu depuis l'origine LDraw
    obj["half"] = list((hi - lo) / 2)
    obj["height"] = -lo.z         # de l'origine (dessus de la pièce) au bas
    obj["color_id"] = color[1]
    bpy.context.collection.objects.link(obj)
    return obj


def setup_render(width, height, samples, device):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    if device != "cpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                s.cycles.device = "GPU"
                print(f"Rendu : {kind} ({gpus[0].name})", flush=True)
                break
        if s.cycles.device == "CPU":
            if device == "gpu":
                raise SystemExit("Aucun GPU OptiX/CUDA détecté.")
            print("Rendu : CPU (aucun GPU OptiX/CUDA)", flush=True)
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPENIMAGEDENOISE"
    if s.cycles.device == "GPU" and hasattr(s.cycles, "denoising_use_gpu"):
        s.cycles.denoising_use_gpu = True  # sinon OIDN tourne sur le CPU, déjà saturé
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y = width, height
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "JPEG"
    s.render.image_settings.quality = 83


def reset_scene():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials,
                 bpy.data.lights, bpy.data.cameras):
        for x in list(coll):
            coll.remove(x)


def add_camera_and_lights(rng):
    s = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = rng.uniform(24, 32)  # proche d'un capteur de smartphone
    cam.data.clip_start = 0.2
    s.collection.objects.link(cam)
    s.camera = cam
    world = s.world or bpy.data.worlds.new("world")
    s.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    warm = rng.uniform(0.85, 1.0)
    bg.inputs[0].default_value = (1, (1 + warm) / 2, warm, 1)
    bg.inputs[1].default_value = rng.uniform(0.25, 0.8)
    for _ in range(rng.randint(1, 3)):
        data = bpy.data.lights.new("light", "AREA")
        data.size = rng.uniform(10, 50)
        data.energy = rng.uniform(15000, 60000)
        light = bpy.data.objects.new("light", data)
        a = rng.uniform(0, 2 * math.pi)
        light.location = (50 * math.cos(a), 50 * math.sin(a), rng.uniform(45, 90))
        aim(light, Vector())
        s.collection.objects.link(light)
    return cam


def aim(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def add_table(rng):
    mesh = bpy.data.meshes.new("table")
    r = 250
    mesh.from_pydata([(-r, -r, 0), (r, -r, 0), (r, r, 0), (-r, r, 0)], [], [(0, 1, 2, 3)])
    table = bpy.data.objects.new("table", mesh)
    bpy.context.collection.objects.link(table)
    m = bpy.data.materials.new("table")
    m.use_nodes = True
    n, link = m.node_tree.nodes, m.node_tree.links.new
    b = n["Principled BSDF"]
    kind = rng.choice(["bois", "nappe", "uni", "laque"])
    base = [rng.uniform(0.03, 0.7) for _ in range(3)]
    if kind == "bois":
        base = [rng.uniform(0.2, 0.5), rng.uniform(0.09, 0.22), rng.uniform(0.03, 0.09)]
    if kind in ("bois", "nappe"):
        coord = n.new("ShaderNodeTexCoord")
        if kind == "bois":
            tex = n.new("ShaderNodeTexWave")
            tex.inputs["Scale"].default_value = rng.uniform(0.04, 0.15)
            tex.inputs["Distortion"].default_value = rng.uniform(4, 12)
            out = tex.outputs["Fac"]
        else:
            tex = n.new("ShaderNodeTexChecker")
            tex.inputs["Scale"].default_value = rng.uniform(0.15, 0.6)
            out = tex.outputs["Fac"]
        link(coord.outputs["Object"], tex.inputs["Vector"])
        ramp = n.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*base, 1)
        ramp.color_ramp.elements[1].color = (*[min(1, c * rng.uniform(1.3, 2.2)) for c in base], 1)
        link(out, ramp.inputs["Fac"])
        link(ramp.outputs["Color"], b.inputs["Base Color"])
    else:
        b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Roughness"].default_value = rng.uniform(0.08, 0.25) if kind == "laque" \
        else rng.uniform(0.4, 0.9)
    mesh.materials.append(m)
    return table


def drop_parts(objects, table, rng, radius=9):
    s = bpy.context.scene
    bpy.ops.rigidbody.world_add()
    rw = s.rigidbody_world
    rw.substeps_per_frame = 20
    rw.solver_iterations = 20
    s.gravity = (0, 0, -300)
    frames = 160
    rw.point_cache.frame_start, rw.point_cache.frame_end = 1, frames
    if rw.collection is None:
        rw.collection = bpy.data.collections.new("RigidBodyWorld")
    for obj in [table, *objects]:
        rw.collection.objects.link(obj)
    bpy.context.view_layer.update()
    table.rigid_body.type = "PASSIVE"
    table.rigid_body.collision_shape = "MESH"
    table.rigid_body.friction = 0.8
    height = 3
    for obj in objects:
        a, d = rng.uniform(0, 2 * math.pi), radius * math.sqrt(rng.random())
        height += 1.3
        obj.location = (d * math.cos(a), d * math.sin(a), height + obj["size"] / 2)
        if obj.get("assembly"):  # posé à plat : un assemblage en vrac basculerait toujours pareil
            obj.rotation_euler = (rng.choice([0, 0, math.pi / 2]), 0, rng.uniform(0, 2 * math.pi))
        else:
            obj.rotation_euler = [rng.uniform(0, 2 * math.pi) for _ in range(3)]
        rb = obj.rigid_body
        rb.collision_shape = "CONVEX_HULL"
        rb.friction = 0.7
        rb.use_margin = True
        rb.collision_margin = 0.02
        rb.linear_damping = 0.2
        rb.angular_damping = 0.4
    for f in range(1, frames + 1):
        s.frame_set(f)
    deps = bpy.context.evaluated_depsgraph_get()
    final = [o.evaluated_get(deps).matrix_world.copy() for o in objects]
    bpy.ops.rigidbody.world_remove()
    s.frame_set(1)
    kept = []
    for obj, m in zip(objects, final):
        if m.translation.z < -2 or m.translation.xy.length > 45:  # tombée ou éjectée
            kept.append((obj, None))
        else:
            obj.matrix_world = Matrix(m)
            kept.append((obj, obj.matrix_world.copy()))
    bpy.context.view_layer.update()
    return kept


STACKABLE = re.compile(r"^(Brick|Plate|Tile) +(\d+) x +(\d+)( with Groove)?$")


def build_assembly(lib, mats, parts, names, rng):
    """2 à 3 briques/plaques clipsées tenon sur tenon (grille de 20 LDU)."""
    stud = 20 * LDU
    members, origin, below, previous = [], Vector((0, 0, 0)), None, None
    # Piles trompeuses : la même pièce posée pile dessus (3 plaques = la hauteur d'une brique) ;
    # seuls les fins interstices et la hauteur les distinguent d'une pièce unique.
    mode = rng.random()
    twin = mode < 0.4
    # Petite sur grande (ex. 2x2 rouge au milieu d'une 4x4 bleue) : vue de haut, deux couleurs
    # dans le même contour prouvent deux pièces ; le détecteur doit tracer les deux boîtes.
    inside = 0.4 <= mode < 0.7
    # Souvent de la même couleur : l'interstice est alors le seul indice de la séparation.
    one_color, color = rng.random() < 0.5, None
    for level in range(rng.randint(2, 3)):
        part = previous if twin and previous else rng.choice(names)
        if not (one_color and color and (color[1] in parts[part]["colors"] or twin)):
            color = pick_color(rng, parts, part)
        obj = build_mesh(lib, mats, parts[part]["ldraw"], color)
        if obj is None:
            continue
        if inside and below:
            for _ in range(8):  # une pièce plus petite que celle du dessous, dans les deux sens
                h = Vector(obj["half"])
                if h.x < below[0] - 1e-3 and h.y < below[1] - 1e-3:
                    break
                bpy.data.objects.remove(obj)
                part = rng.choice(names)
                if not (one_color and color and color[1] in parts[part]["colors"]):
                    color = pick_color(rng, parts, part)
                obj = build_mesh(lib, mats, parts[part]["ldraw"], color)
                if obj is None:
                    break
            else:
                bpy.data.objects.remove(obj)
                break
            if obj is None:
                break
        turn = 0 if (twin or inside) else (rng.randrange(4) * math.pi / 2 if level else 0)
        half = Vector(obj["half"])
        hx, hy = (half.y, half.x) if round(turn / (math.pi / 2)) % 2 else (half.x, half.y)
        if below:
            bx, by = below
            # bord gauche de la pièce posée aligné sur un tenon de celle du dessous
            if twin:
                kx = ky = 0
            elif inside:  # entièrement posée sur celle du dessous, souvent au centre
                free_x, free_y = round((2 * bx - 2 * hx) / stud), round((2 * by - 2 * hy) / stud)
                centered = rng.random() < 0.5
                kx = free_x // 2 if centered else rng.randint(0, max(0, free_x))
                ky = free_y // 2 if centered else rng.randint(0, max(0, free_y))
            else:
                kx = rng.randint(-(round(2 * hx / stud) - 1), round(2 * bx / stud) - 1)
                ky = rng.randint(-(round(2 * hy / stud) - 1), round(2 * by / stud) - 1)
            origin = origin + Vector((-bx + hx + kx * stud, -by + hy + ky * stud, obj["height"]))
        rot = Matrix.Rotation(turn, 4, "Z")
        local = Matrix.Translation(origin + rot @ Vector(obj["center"])) @ rot
        obj["part"] = part
        obj["assembled"] = 1
        previous = part
        members.append((obj, local))
        below = (hx, hy)
        if parts[part]["name"].startswith("Tile"):
            break  # rien ne se clipse sur une tuile lisse
    return members


def make_bodies(assemblies):
    """Un proxy invisible par assemblage : la physique le traite comme un seul solide."""
    bodies = []
    for members in assemblies:
        verts = [local @ v.co for obj, local in members for v in obj.data.vertices]
        lo = Vector(map(min, zip(*verts)))
        hi = Vector(map(max, zip(*verts)))
        center = (lo + hi) / 2
        mesh = bpy.data.meshes.new("proxy")
        mesh.from_pydata([v - center for v in verts], [], [])
        proxy = bpy.data.objects.new("proxy", mesh)
        bpy.context.collection.objects.link(proxy)
        # une face est requise pour que Bullet accepte l'objet
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.convex_hull(bm, input=bm.verts)
        bm.to_mesh(mesh)
        bm.free()
        proxy["size"] = (hi - lo).length
        proxy["assembly"] = True
        for obj, _ in members:
            obj.hide_viewport = True
        bodies.append((proxy, [(obj, Matrix.Translation(-center) @ local) for obj, local in members]))
    return bodies


def bezier(p, t):
    u = 1 - t
    return p[0] * u**3 + p[1] * 3 * u * u * t + p[2] * 3 * u * t * t + p[3] * t**3


def camera_path(rng):
    start = rng.uniform(0, 2 * math.pi)
    sweep = rng.uniform(0.7, 2.0) * rng.choice([-1, 1])
    pts = []
    for k in range(4):
        a = start + sweep * k / 3
        r = rng.uniform(14, 28)
        pts.append(Vector((r * math.cos(a), r * math.sin(a), rng.uniform(20, 38))))
    return pts


def ground_truth(cam, objects, rng, min_visible):
    """[(objet, x0, y0, x1, y1)] normalisés pour les pièces réellement visibles."""
    s = bpy.context.scene
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    origin = cam.matrix_world.translation
    found = []
    for obj in objects:
        mw = obj.matrix_world
        polys = obj.data.polygons
        sample = list(polys) if len(polys) <= 240 else rng.sample(list(polys), 240)
        visible = 0
        for p in sample:
            target = mw @ p.center
            ray = target - origin
            dist = ray.length
            hit, loc, _, _, who, _ = s.ray_cast(deps, origin, ray / dist, distance=dist + 0.1)
            if hit and who.original == obj:
                visible += 1
        # Les faces internes ou arrière sont cachées par la pièce elle-même :
        # le seuil porte donc sur la part de faces vues, pas sur 100 %.
        if not sample or visible < 3 or visible / len(sample) < min_visible:
            continue
        pts = [world_to_camera_view(s, cam, mw @ v.co) for v in obj.data.vertices]
        pts = [q for q in pts if q.z > 0]
        if not pts:
            continue
        x0, x1 = min(q.x for q in pts), max(q.x for q in pts)
        y0, y1 = 1 - max(q.y for q in pts), 1 - min(q.y for q in pts)
        cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, 1), max(y0, 0), min(y1, 1)
        w, h = cx1 - cx0, cy1 - cy0
        if w <= 0.006 or h <= 0.006 or w * h < 0.3 * (x1 - x0) * (y1 - y0):
            continue
        found.append((obj, cx0, cy0, cx1, cy1))
    return found


TRANSPARENT = ["47", "36", "43", "46", "34", "41", "42", "57"]  # ids Rebrickable « Trans- »


def pick_color(rng, parts, part, trans_share=0.12):
    colors = parts[part]["colors"]
    if rng.random() < trans_share:
        own = [c for c in colors if c in TRANSPARENT]
        return ("rb", rng.choice(own or TRANSPARENT[:5]))
    if not colors:
        return ("rb", "71")
    codes = list(colors)
    # Racine carrée : les couleurs rares restent représentées.
    return ("rb", rng.choices(codes, weights=[colors[c] ** 0.5 for c in codes])[0])


def too_many_crashes(marker):
    """Compte les tentatives : un élément qui a tué Blender 2 fois est ignoré."""
    n = int(marker.read_text() or 0) if marker.exists() else 0
    marker.write_text(str(n + 1))
    return n >= 2


def run_scenes(a, lib, palette, body_colors, parts):
    names = list(parts)
    weights = [max(parts[n]["quantity"], 1) ** 0.5 for n in names]
    cycle = sorted(names)
    random.Random(a.seed).shuffle(cycle)
    stackable = [n for n in names if STACKABLE.match(parts[n]["name"])
                 and max(int(x) for x in STACKABLE.match(parts[n]["name"]).group(2, 3)) <= 6]
    root = Path(a.root) if a.root else C.SCENES_DIR
    trans = 0.3 if a.hard else 0.12
    index, count = a.shard
    for idx in range(a.start + index, a.start + a.count, count):
        # Découpage train/val par scène : deux frames d'une même vidéo
        # ne doivent jamais se retrouver de part et d'autre.
        split = "val" if idx % 10 == 9 and not a.root else "train"
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        meta_dir = root / "meta" / split
        done = root / "done" / f"{idx:06d}"
        if done.exists():
            continue
        for d in (img_dir, lbl_dir, meta_dir, done.parent):
            d.mkdir(parents=True, exist_ok=True)
        if too_many_crashes(done.with_suffix(".try")):
            print(f"[scene {idx}] ignorée après 2 plantages", flush=True)
            for f in [*img_dir.glob(f"s{idx:06d}_f*"), *lbl_dir.glob(f"s{idx:06d}_f*"),
                      *meta_dir.glob(f"s{idx:06d}_f*")]:
                f.unlink()
            done.touch()
            continue
        rng = random.Random(a.seed * 1_000_003 + idx)
        reset_scene()
        mats = Materials(palette, body_colors)
        table = add_table(rng)
        assemblies = []
        if stackable:
            stacks = (4, 6) if a.hard else (tuple(map(int, a.stacks.split(","))) if a.stacks else None)
            for _ in range(rng.randint(*stacks) if stacks else rng.choice([0, 1, 1, 2, 3])):
                members = build_assembly(lib, mats, parts, stackable, rng)
                if members:
                    assemblies.append(members)
        singles = []
        for slot in range(rng.randint(a.min_objects, a.max_objects)):
            if rng.random() < a.balanced:
                # Chaque scène prend la tranche suivante du catalogue : toutes les pièces
                # finissent par apparaître, pas seulement les plus courantes.
                part = cycle[(idx * a.max_objects + slot) % len(cycle)]
            else:
                part = rng.choices(names, weights=weights)[0]
            color = pick_color(rng, parts, part, trans)
            obj = build_mesh(lib, mats, parts[part]["ldraw"], color)
            if obj is None:
                continue
            if obj["size"] > 22:  # plaques de base etc. : écraseraient la scène
                bpy.data.objects.remove(obj)
                continue
            obj["part"] = part
            singles.append(obj)
        bodies = make_bodies(assemblies)
        items = [b for b, _ in bodies] + singles
        rng.shuffle(items)
        placed = dict(drop_parts(items, table, rng, radius=7 if a.hard else 9))
        objects = []
        for obj in singles:
            if placed[obj] is None:
                bpy.data.objects.remove(obj)
            else:
                objects.append(obj)
        for proxy, members in bodies:
            matrix = placed[proxy]
            for obj, local in members:
                if matrix is None:
                    bpy.data.objects.remove(obj)
                else:
                    obj.hide_viewport = False
                    obj.matrix_world = matrix @ local
                    objects.append(obj)
            bpy.data.objects.remove(proxy)
        # Pièces clipsées dans une pile : revues plus souvent à l'entraînement, mesurées à part à l'examen.
        piles = meta_dir.parent.parent / "assembled"
        piles.mkdir(parents=True, exist_ok=True)
        (piles / f"s{idx:06d}.json").write_text(json.dumps(
            [objects.index(o) for o in objects if o.get("assembled")]), encoding="utf-8")
        cam = add_camera_and_lights(rng)
        path = camera_path(rng)
        for f in range(a.frames):
            cam.location = bezier(path, f / max(a.frames - 1, 1))
            aim(cam, Vector((0, 0, 1)))
            truth = ground_truth(cam, objects, rng, a.min_visible)
            stem = f"s{idx:06d}_f{f:02d}"
            bpy.context.scene.render.filepath = str(img_dir / f"{stem}.jpg")
            bpy.ops.render.render(write_still=True)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(
                f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
                for _, x0, y0, x1, y1 in truth), encoding="utf-8")
            (meta_dir / f"{stem}.json").write_text(json.dumps([
                [objects.index(o), o["part"], o["color_id"],
                 round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]
                for o, x0, y0, x1, y1 in truth]), encoding="utf-8")
        done.touch()
        print(f"[scene {idx}] {len(objects)} pièces dont {len(assemblies)} assemblage(s), "
              f"{a.frames} frames ({split})", flush=True)


def run_refs(a, lib, palette, body_colors, parts):
    names = list(parts)
    index, count = a.shard
    started, rendered = time.time(), 0
    for n, part in enumerate(names, 1):
        if (n - 1) % count != index:
            continue
        out = C.REFS_DIR / part
        done = out / ".done"
        if done.exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        if too_many_crashes(out / ".try"):
            print(f"[ref {n}/{len(names)}] {part} ignorée après 2 plantages", flush=True)
            continue
        rng = random.Random(f"{a.seed}:{part}")
        reset_scene()
        mats = Materials(palette, body_colors)
        add_table(rng)
        if rendered % 200 == 199:
            lib.cache.clear()  # sinon des milliers de pièces saturent la RAM
        obj = build_mesh(lib, mats, parts[part]["ldraw"], pick_color(rng, parts, part, 0))
        if obj is None:
            continue
        cam = add_camera_and_lights(rng)
        cam.data.lens = 50
        size = max(obj["size"], 1.0)
        for v in range(a.views):
            mesh = obj.data
            color = mats.get(pick_color(rng, parts, part, 1.0 if v % 6 == 5 else 0))
            if len(mesh.materials):
                mesh.materials[0] = color
            obj.rotation_euler = [rng.uniform(0, 2 * math.pi) for _ in range(3)]
            bpy.context.view_layer.update()
            low = min((obj.matrix_world @ p.co).z for p in mesh.vertices)
            obj.location.z -= low
            az, el = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.35)
            dist = size * rng.uniform(1.9, 2.5)
            target = obj.location.copy()
            cam.location = target + dist * Vector(
                (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
            aim(cam, target)
            bpy.context.scene.render.filepath = str(out / f"{v:03d}.jpg")
            bpy.ops.render.render(write_still=True)
        done.touch()
        rendered += 1
        left = (time.time() - started) / rendered * (len(names) - n) / count / 3600
        print(f"[ref {n}/{len(names)}] {part}  (reste environ {left:.1f} h)", flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["scenes", "refs"])
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--min-objects", type=int, default=12)
    ap.add_argument("--max-objects", type=int, default=35)
    ap.add_argument("--min-visible", type=float, default=0.04)
    ap.add_argument("--views", type=int, default=24)
    ap.add_argument("--max-parts", type=int, default=0, help="0 = toutes")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", help="dossier de sortie des scènes (examen, scène difficile)")
    ap.add_argument("--stacks", help="nombre de piles clipsées par scène, « min,max » (défaut : 0 à 3)")
    ap.add_argument("--hard", action="store_true", help="scène chargée, translucides, assemblages")
    ap.add_argument("--balanced", type=float, default=0.0,
                    help="part des pièces tirées en faisant le tour du catalogue (les rares aussi)")
    ap.add_argument("--shard", default="0/1", help="i/n : part du travail de ce processus")
    a = ap.parse_args(argv)
    a.shard = tuple(map(int, a.shard.split("/")))
    refs = a.mode == "refs"
    a.width = a.width or (256 if refs else 768)
    a.height = a.height or (256 if refs else 432)

    manifest = C.load_manifest()
    parts = {k: v for k, v in manifest["parts"].items() if v.get("ldraw")}
    if a.max_parts:
        parts = dict(list(parts.items())[: a.max_parts])
    lib = LDrawLibrary(C.LDRAW_DIR)
    palette = load_palette(C.LDRAW_DIR)
    setup_render(a.width, a.height, a.samples, a.device)
    (run_refs if refs else run_scenes)(a, lib, palette, manifest["colors"], parts)


if __name__ == "__main__":
    main()
