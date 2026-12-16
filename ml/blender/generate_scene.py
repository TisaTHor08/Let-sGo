"""Génération de données synthétiques dans Blender 4.2 (headless).

  blender -b --factory-startup -P generate_scene.py -- scenes --count 100
  blender -b --factory-startup -P generate_scene.py -- refs --views 24

scenes : pièces lâchées sur une table, caméra en courbe de Bézier,
         frames JPEG + labels YOLO (classe unique lego_part).
refs   : vues multi-angles de chaque pièce seule, pour l'encodeur et l'index.
"""
import argparse
import math
import random
import sys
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
    def __init__(self, palette):
        self.palette, self.cache = palette, {}

    def get(self, code):
        if code in self.cache:
            return self.cache[code]
        if code >= 0x2000000:  # couleur directe 0x2RRGGBB
            srgb = [((code >> s) & 255) / 255 for s in (16, 8, 0)]
            alpha, metal = 1.0, False
        else:
            srgb, alpha, metal = self.palette.get(code, ([0.5] * 3, 1.0, False))
        m = bpy.data.materials.new(f"ldraw_{code}")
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


def drop_parts(objects, table, rng):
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
    for i, obj in enumerate(objects):
        a, d = rng.uniform(0, 2 * math.pi), 9 * math.sqrt(rng.random())
        obj.location = (d * math.cos(a), d * math.sin(a), 3 + i * 1.3 + obj["size"] / 2)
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
            bpy.data.objects.remove(obj)
        else:
            obj.matrix_world = Matrix(m)
            kept.append(obj)
    bpy.context.view_layer.update()
    return kept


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


def yolo_labels(cam, objects, rng, min_visible):
    s = bpy.context.scene
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    origin = cam.matrix_world.translation
    lines = []
    for obj in objects:
        mw = obj.matrix_world
        polys = obj.data.polygons
        normal_m = mw.to_3x3()
        front = [p for p in polys if (normal_m @ p.normal).dot(origin - mw @ p.center) != 0]
        sample = front if len(front) <= 240 else rng.sample(front, 240)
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
        lines.append(f"0 {cx0 + w / 2:.6f} {cy0 + h / 2:.6f} {w:.6f} {h:.6f}")
    return lines


def pick_color(rng, part):
    colors = part["colors"]
    if not colors:
        return 7
    codes = list(colors)
    return int(rng.choices(codes, weights=[colors[c] for c in codes])[0])


def too_many_crashes(marker):
    """Compte les tentatives : un élément qui a tué Blender 2 fois est ignoré."""
    n = int(marker.read_text() or 0) if marker.exists() else 0
    marker.write_text(str(n + 1))
    return n >= 2


def run_scenes(a, lib, mats_palette, parts):
    names = list(parts)
    for idx in range(a.start, a.start + a.count):
        # Découpage train/val par scène : deux frames d'une même vidéo
        # ne doivent jamais se retrouver de part et d'autre.
        split = "val" if idx % 10 == 9 else "train"
        img_dir = C.SCENES_DIR / "images" / split
        lbl_dir = C.SCENES_DIR / "labels" / split
        done = C.SCENES_DIR / "done" / f"{idx:06d}"
        if done.exists():
            continue
        for d in (img_dir, lbl_dir, done.parent):
            d.mkdir(parents=True, exist_ok=True)
        if too_many_crashes(done.with_suffix(".try")):
            print(f"[scene {idx}] ignorée après 2 plantages", flush=True)
            for f in [*img_dir.glob(f"s{idx:06d}_f*.jpg"), *lbl_dir.glob(f"s{idx:06d}_f*.txt")]:
                f.unlink()
            done.touch()
            continue
        rng = random.Random(a.seed * 1_000_003 + idx)
        reset_scene()
        mats = Materials(mats_palette)
        table = add_table(rng)
        objects = []
        for _ in range(rng.randint(a.min_objects, a.max_objects)):
            part = rng.choice(names)
            obj = build_mesh(lib, mats, part, pick_color(rng, parts[part]))
            if obj is None:
                continue
            if obj["size"] > 22:  # plaques de base etc. : écraseraient la scène
                bpy.data.objects.remove(obj)
                continue
            objects.append(obj)
        objects = drop_parts(objects, table, rng)
        cam = add_camera_and_lights(rng)
        path = camera_path(rng)
        for f in range(a.frames):
            cam.location = bezier(path, f / max(a.frames - 1, 1))
            aim(cam, Vector((0, 0, 1)))
            labels = yolo_labels(cam, objects, rng, a.min_visible)
            stem = f"s{idx:06d}_f{f:02d}"
            bpy.context.scene.render.filepath = str(img_dir / f"{stem}.jpg")
            bpy.ops.render.render(write_still=True)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(labels), encoding="utf-8")
        done.touch()
        print(f"[scene {idx}] {len(objects)} pièces, {a.frames} frames ({split})", flush=True)


def run_refs(a, lib, mats_palette, parts):
    names = list(parts)[: a.max_parts or None]
    for n, part in enumerate(names, 1):
        out = C.REFS_DIR / part.replace("/", "_")
        done = out / ".done"
        if done.exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        if too_many_crashes(out / ".try"):
            print(f"[ref {n}/{len(names)}] {part} ignorée après 2 plantages", flush=True)
            continue
        rng = random.Random(f"{a.seed}:{part}")
        reset_scene()
        mats = Materials(mats_palette)
        add_table(rng)
        obj = build_mesh(lib, mats, part, pick_color(rng, parts[part]))
        if obj is None:
            continue
        cam = add_camera_and_lights(rng)
        cam.data.lens = 50
        size = max(obj["size"], 1.0)
        for v in range(a.views):
            mesh = obj.data
            color = mats.get(pick_color(rng, parts[part]))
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
        print(f"[ref {n}/{len(names)}] {part}", flush=True)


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
    a = ap.parse_args(argv)
    refs = a.mode == "refs"
    a.width = a.width or (256 if refs else 768)
    a.height = a.height or (256 if refs else 432)

    parts = C.load_manifest()["parts"]
    if a.max_parts:
        parts = dict(list(parts.items())[: a.max_parts])
    lib = LDrawLibrary(C.LDRAW_DIR)
    palette = load_palette(C.LDRAW_DIR)
    setup_render(a.width, a.height, a.samples, a.device)
    (run_refs if refs else run_scenes)(a, lib, palette, parts)


if __name__ == "__main__":
    main()
