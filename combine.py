"""Combine many video clips into one MP4."""
import json
import os
import shutil
import threading
import traceback
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import pipeline as pl

router = APIRouter(prefix="/api/combine")
DATA = Path(__file__).parent / "data"
SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "vertical": (1080, 1920)}
FPS = 30
JOBS = {}
_lock = threading.RLock()


def _store(pid):
    """Job state is kept on disk, so a restart does not lose a long job."""
    with _lock:
        part = DATA / pid / "job.part"
        part.write_text(json.dumps(JOBS[pid], ensure_ascii=False), encoding="utf-8")
        os.replace(part, DATA / pid / "job.json")


def recover():
    for path in DATA.glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa
            continue
        JOBS[path.parent.name] = job
        if job["status"] == "processing":
            job.update(status="error", error="The server stopped during this job. Press Retry to continue.")
            _store(path.parent.name)


recover()


def _prepare(src: Path, out: Path, w: int, h: int):
    """Convert one clip to the common format; picture and sound get exactly the same length."""
    frames = max(1, round(pl.duration(src) * FPS))
    length = f"{frames / FPS:.6f}"
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    if pl.has_audio(src):
        audio = "0:a:0"
    else:  # silent clip: add a silent sound track so joining works
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        audio = "1:a:0"
    vf = (f"fps={FPS}:start_time=0,scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,tpad=stop_mode=clone:stop_duration={length}")
    pl.run(cmd + ["-map", "0:V:0", "-map", audio, "-vf", vf,
                  "-af", "aresample=48000:async=1:first_pts=0,apad",
                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                  "-c:a", "pcm_s16le", "-ac", "2", "-t", length, str(out)])


def _job(pid: str):
    d, job = DATA / pid, JOBS[pid]
    try:
        w, h = SIZES[job["size"]]
        parts = []
        for i, (name, title) in enumerate(job["sources"]):
            src, part = d / name, d / f"part_{i:04}.mkv"
            parts.append(part)
            if part.exists():  # prepared before a Retry
                src.unlink(missing_ok=True)
                continue
            job["step"] = f"Preparing clip {i + 1}/{len(job['sources'])}: {title}"
            _store(pid)
            unfinished = d / f"unfinished_{i:04}.mkv"
            try:
                _prepare(src, unfinished, w, h)
                os.replace(unfinished, part)
            except Exception as e:  # noqa
                unfinished.unlink(missing_ok=True)
                raise RuntimeError(f"Could not convert clip '{title}'. Check that it plays and that the disk "
                                   f"has free space. {str(e)[-400:]}")
            src.unlink(missing_ok=True)  # save disk space
        job["step"] = "Joining clips"
        _store(pid)
        listing = d / "list.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="utf-8")
        out = d / "combined.mp4"
        pl.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)])
        job.update(status="done", step="Done", duration=pl.duration(out))
        _store(pid)
        for p in parts + [listing]:
            p.unlink(missing_ok=True)
    except Exception as e:  # noqa
        traceback.print_exc()
        job.update(status="error", error=str(e))
        _store(pid)


def _start(pid):
    threading.Thread(target=_job, args=(pid,), daemon=True).start()


@router.post("")
def create(files: List[UploadFile] = File(...), size: str = Form("720p")):
    if size not in SIZES:
        raise HTTPException(400, "Unknown size")
    pid = uuid.uuid4().hex[:10]
    d = DATA / pid
    d.mkdir(parents=True)
    sources = []
    try:
        for i, f in enumerate(files):  # kept in the order the page sent them
            name = f"clip_{i:04}{Path(f.filename or '.mp4').suffix.lower()}"
            with open(d / name, "wb") as out:
                shutil.copyfileobj(f.file, out)
            sources.append((name, f.filename or name))
        need = sum((d / n).stat().st_size for n, _ in sources) * 2 + 3 * 1024 ** 3
        free = shutil.disk_usage(d).free
        if free < need:
            raise OSError(f"about {need / 1024 ** 3:.0f} GB of free space is recommended, "
                          f"only {free / 1024 ** 3:.0f} GB is free")
    except OSError as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(507, f"Not enough disk space: {e}")
    JOBS[pid] = {"status": "processing", "step": "Starting", "error": None, "size": size, "sources": sources}
    _store(pid)
    _start(pid)
    return {"id": pid}


@router.post("/{pid}/retry")
def retry(pid: str):
    with _lock:
        if JOBS.get(pid, {}).get("status") != "error":
            raise HTTPException(409, "Nothing to retry")
        JOBS[pid].update(status="processing", step="Retrying", error=None)
        _store(pid)
    _start(pid)
    return {"ok": True}


@router.get("/{pid}")
def status(pid: str):
    if pid not in JOBS:
        raise HTTPException(404, "Job not found")
    return JOBS[pid]


@router.get("/{pid}/download")
def download(pid: str):
    p = DATA / pid / "combined.mp4"
    if JOBS.get(pid, {}).get("status") != "done" or not p.exists():
        raise HTTPException(404, "Not ready")
    return FileResponse(p, media_type="video/mp4", filename="combined.mp4")
