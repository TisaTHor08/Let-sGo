"""Détecte la machine et en déduit les réglages (bibliothèque standard uniquement).

Tout se base sur la mémoire vidéo LIBRE : si un autre programme occupe la carte,
on prend moins de place."""
import ctypes
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass


@dataclass
class Gpu:
    index: str
    name: str
    total: float  # Go
    free: float


def parse_smi(text, visible=None):
    found = []
    for line in text.strip().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) == 4:
            try:
                found.append(Gpu(cells[0], cells[1], float(cells[2]) / 1024, float(cells[3]) / 1024))
            except ValueError:
                pass
    if visible is not None:
        wanted = [v.strip() for v in visible.split(",")]
        found = [g for g in found if g.index in wanted]
    return found


def gpus():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_smi(out, os.environ.get("CUDA_VISIBLE_DEVICES"))


def ram_gb():
    if sys.platform != "win32":
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "aev")]

    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.total / 2**30


def cpus():
    return os.cpu_count() or 2


def render_slots(cards, ram, cores):
    """Une entrée par Blender à lancer : l'index de sa carte (None = CPU).
    Budget par processus : 2,5 Go de vidéo, 5 Go de RAM, 3 fils d'exécution."""
    limit = max(1, min(int(ram // 5), cores // 3, 32))
    if not cards:
        return [None] * min(limit, 4)
    room = {g.index: max(1, min(int(g.free // 2.5), 20)) for g in cards}
    slots = []
    while len(slots) < limit and any(room.values()):
        for g in cards:  # réparti en alternance entre les cartes
            if room[g.index] and len(slots) < limit:
                slots.append(g.index)
                room[g.index] -= 1
    return slots


def embed_batch(cards):
    """Lot d'entraînement de l'encodeur : environ 12 images par Go libre et par carte."""
    if not cards:
        return 32
    smallest = min(g.free for g in cards)
    return max(16, min(int(smallest * 12) // 16 * 16, 1024)) * len(cards)


def inference_batch(cards):
    return 32 if not cards else max(32, min(int(cards[0].free * 24) // 16 * 16, 1536))


def workers():
    return max(1, min(16, cpus() - 2, int(ram_gb() // 2)))


def describe():
    cards = gpus()
    text = ", ".join(f"{g.name} ({g.free:.0f}/{g.total:.0f} Go libres)" for g in cards) or "aucune carte NVIDIA"
    return f"{text} ; {cpus()} fils CPU ; {ram_gb():.0f} Go de RAM"
