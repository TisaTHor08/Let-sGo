"""Interface web locale de test : import vidéo, correction, réentraînement.
  http://127.0.0.1:8081/   (POST /scan reste disponible en API simple)"""
import gc
import hashlib
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

import common as C
import learn
import retrain
from scan import Scanner

ESSAI = os.environ.get("BRICK_ESSAI") == "1"
SCAN_OPTS = {"conf": 0.0005, "min_hits": 1, "max_frames": 6} if ESSAI else {}
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

app = FastAPI(title="Let'sGo scanner")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
lock = threading.Lock()  # un seul travail lourd à la fois : scan, correction ou réentraînement
jobs = {}
training = {"running": False, "percent": 0, "message": "", "error": None}
_scanner = None


def scanner():
    global _scanner
    if _scanner is None:
        _scanner = Scanner()
    return _scanner


def models_ready():
    return all(f.exists() for f in (C.DETECTOR_ONNX, C.EMBEDDER_ONNX, C.INDEX_FILE, C.INDEX_META))


def refuse_if_busy():
    if retrain.in_progress():
        raise HTTPException(409, "Réentraînement en cours, réessaie quand il sera fini")
    if not models_ready():
        raise HTTPException(409, "Les modèles ne sont pas encore entraînés : lance d'abord LANCER.bat")


def save_upload(video, folder):
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise HTTPException(415, "Format vidéo non pris en charge")
    path = Path(folder) / f"video{suffix}"
    with open(path, "wb") as out:
        shutil.copyfileobj(video.file, out)
    return path


def scan_job(job_id, path, name):
    job = jobs[job_id]
    folder = C.SCANS_DIR / job_id

    def progress(percent, message, item):
        job["percent"], job["message"] = percent, message
        if item:
            job["found"].append(item)

    with lock:
        try:
            with open(path, "rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            result = scanner().scan(path, progress=progress, save_to=folder, **SCAN_OPTS)
            result.update(name=name, sha=sha, corrected=False)
            learn.write_json(folder / "result.json", result)
            job.update(percent=100, message="Terminé", result=result)
        except Exception as e:  # remonté tel quel à la page
            job["error"] = f"{type(e).__name__} : {e}"
        finally:
            path.unlink(missing_ok=True)


def retrain_worker():
    global _scanner

    def step(percent, message):
        training.update(percent=percent, message=message)

    with lock:
        _scanner = None
        gc.collect()  # libère la VRAM pour l'entraînement
        try:
            retrain.run(step)
            training.update(percent=100, message="Terminé")
        except Exception as e:
            training["error"] = str(e)
        finally:
            training["running"] = False


def launch_retrain():
    if training["running"]:
        return
    retrain.start()
    training.update(running=True, percent=0, message="Démarrage", error=None)
    threading.Thread(target=retrain_worker, daemon=True).start()


def scan_dir(scan_id):
    if not re.fullmatch(r"[0-9a-f]{32}", scan_id):
        raise HTTPException(404)
    return C.SCANS_DIR / scan_id


@app.get("/")
def page():
    return FileResponse(C.ML_DIR / "web" / "scan.html")


@app.get("/api/status")
def status():
    return {**learn.summary(), "ready": models_ready(), "training": training,
            "retrain_pending": retrain.in_progress()}


@app.get("/api/catalog")
def catalog():
    manifest = C.load_manifest()
    with sqlite3.connect(f"{C.CATALOG_DB.as_uri()}?mode=ro", uri=True) as db:
        names = dict(db.execute("SELECT part_num, MAX(part_name) FROM set_parts GROUP BY part_num"))
    db.close()
    parts = [{"id": k, "name": next((names[n] for n in v["rebrickable"] if n in names), k)}
             for k, v in manifest["parts"].items()]
    return {"parts": parts, "colors": manifest["colors"]}


@app.get("/api/refs/{part}")
def reference_image(part: str):
    path = (C.REFS_DIR / part / "000.jpg").resolve()
    if not path.is_relative_to(C.REFS_DIR.resolve()) or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.post("/api/jobs")
def create_job(video: UploadFile = File(...)):
    refuse_if_busy()
    job_id = uuid.uuid4().hex
    folder = C.SCANS_DIR / job_id
    folder.mkdir(parents=True)
    try:
        path = save_upload(video, folder)
    except HTTPException:
        shutil.rmtree(folder)
        raise
    jobs[job_id] = {"percent": 0, "message": "En file d'attente", "found": [], "error": None, "result": None}
    threading.Thread(target=scan_job, args=(job_id, path, video.filename), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    return jobs[job_id]


@app.get("/api/scans/{scan_id}/frames/{n}")
def frame_image(scan_id: str, n: int):
    path = scan_dir(scan_id) / "frames" / f"{n}.jpg"
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/api/scans/{scan_id}/crops/{track}")
def crop_image(scan_id: str, track: int):
    path = scan_dir(scan_id) / "crops" / f"{track}_0.jpg"
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.post("/api/scans/{scan_id}/corrections")
def corrections(scan_id: str, body: dict = Body(...)):
    refuse_if_busy()
    if not (scan_dir(scan_id) / "result.json").is_file():
        raise HTTPException(404)
    with lock:
        try:
            outcome = learn.apply(scan_id, body, scanner())
        except (ValueError, TypeError, KeyError) as e:
            raise HTTPException(400, str(e)) from e
    s = learn.summary()
    if s["pending"] >= learn.BATCH and not s["reached"]:
        launch_retrain()
        outcome["retraining"] = True
    return outcome


@app.post("/api/retrain")
def retrain_now():
    if not models_ready():
        raise HTTPException(409, "Lance d'abord LANCER.bat")
    launch_retrain()
    return {"ok": True}


@app.post("/scan")
def scan_video(video: UploadFile = File(...)):
    refuse_if_busy()
    with tempfile.TemporaryDirectory() as tmp:
        path = save_upload(video, tmp)
        with lock:
            try:
                return scanner().scan(path, **SCAN_OPTS)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e


def open_browser():
    time.sleep(2)
    webbrowser.open("http://127.0.0.1:8081/")


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if retrain.in_progress():
        print("Un réentraînement avait été coupé : reprise.")
        launch_retrain()
    catalog_server = None
    if "--web" in sys.argv:
        catalog_server = subprocess.Popen([sys.executable, str(C.PROJECT_DIR / "server.py")], cwd=C.PROJECT_DIR)
        threading.Thread(target=open_browser, daemon=True).start()
        print("Page de test : http://127.0.0.1:8081/   (ferme cette fenêtre pour arrêter)")
    try:
        uvicorn.run(app, host="127.0.0.1", port=8081, log_level="warning")
    finally:
        if catalog_server:
            catalog_server.terminate()
