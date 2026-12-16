"""API locale : POST /scan (champ multipart `video`) -> JSON pièces + sets."""
import shutil
import tempfile
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile

from scan import Scanner

app = FastAPI(title="Brick scanner")
scanner = None
lock = threading.Lock()


@app.post("/scan")
def scan_video(video: UploadFile = File(...)):
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(415, "Format vidéo non pris en charge")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        with open(path, "wb") as out:
            shutil.copyfileobj(video.file, out)
        with lock:  # un seul scan à la fois sur le GPU
            try:
                return scanner.scan(path)
            except ValueError as e:
                raise HTTPException(400, str(e).replace(str(path), video.filename or "")) from e


if __name__ == "__main__":
    scanner = Scanner()
    uvicorn.run(app, host="127.0.0.1", port=8081)
