"""DubStudio - AI video dubbing with Gemini. Run: uvicorn main:app --reload"""
import json
import os
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import combine
import pipeline as pl

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
app = FastAPI(title="DubStudio")
app.include_router(combine.router)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def pdir(pid: str) -> Path:
    d = DATA / pid
    if not d.exists():
        raise HTTPException(404, "Project not found")
    return d


_files = threading.RLock()  # a project file is never read while half written
BUSY = ("queued", "processing")
TIGHTEN_RATIO = float(os.environ.get("TIGHTEN_RATIO", "1.7"))  # lines are only cut when they cannot fit even sped up


def load(pid):
    path = pdir(pid) / "project.json"
    if not path.exists():
        raise HTTPException(404, "Project not found")
    with _files:
        return json.loads(path.read_text(encoding="utf-8"))


def save(pid, proj):
    path = DATA / pid / "project.json"
    with _files:
        part = path.with_suffix(".part")
        part.write_text(json.dumps(proj, ensure_ascii=False, indent=1), encoding="utf-8")
        for attempt in range(20):
            try:
                os.replace(part, path)
                return
            except PermissionError:  # Windows: a virus scanner may hold the file for a moment
                if attempt == 19:
                    raise
                time.sleep(0.1)


def recover():
    """Jobs cut off by a restart are marked, so they can be continued with Retry."""
    for path in DATA.glob("*/project.json"):
        try:
            proj = load(path.parent.name)
            if proj.get("status") in BUSY:
                proj.update(status="error", error="The server stopped during this job. Press Retry to continue.")
                save(path.parent.name, proj)
        except Exception:  # noqa - one damaged project must not stop the app
            traceback.print_exc()


recover()


def set_status(pid, status, step=None, error=None):
    proj = load(pid)
    proj.update(status=status, step=step or proj.get("step"), error=error)
    save(pid, proj)


VOICE_WAITS = (0, 20, 60, 120)  # seconds to pause before each round of retries


def synth_segment(pid, i, proj):
    s = proj["segments"][i]
    d = DATA / pid
    part = d / f"new_{i}.wav"
    try:
        pl.tts_segment(s["translated"], proj["voice"], part, proj["language"])
        part.replace(d / f"seg_{i}.wav")  # only complete files are kept
    finally:
        part.unlink(missing_ok=True)


def generate_voices(pid, proj):
    """Voice every line with the chosen voice only. Lines already generated are kept."""
    count = len(proj["segments"])
    todo = [i for i in range(count) if not (DATA / pid / f"seg_{i}.wav").exists()]
    done = count - len(todo)
    started = time.perf_counter()
    set_status(pid, "processing", f"Generating voices {done}/{count}")
    failed = []
    with ThreadPoolExecutor(max_workers=pl.TTS_WORKERS) as ex:
        jobs = {ex.submit(synth_segment, pid, i, proj): i for i in todo}
        for job in as_completed(jobs):
            if job.exception():
                failed.append(jobs[job])
            else:
                done += 1
                set_status(pid, "processing", f"Generating voices {done}/{count}")
    failed = sorted(failed)
    print(f"[time] voices: {len(todo)} lines requested, {len(failed)} failed first time, "
          f"{time.perf_counter() - started:.0f}s")
    rewritten = False
    for wait in VOICE_WAITS:  # patient retries: most voice errors pass after a pause
        if not failed:
            break
        if wait:
            set_status(pid, "processing", f"Voice service is busy: waiting {wait}s ({len(failed)} lines left)")
            time.sleep(wait)
        failed = try_again(pid, proj, failed)
        working = len(failed) < count  # some lines work, so the text of the failing ones is the likely problem
        if failed and working and not rewritten and not pl.MOCK and not proj.get("from_srt"):
            rewritten = True  # others work, so the text of these lines is the likely problem
            repair(pid, proj, failed)
            failed = try_again(pid, proj, failed)
    saved = load(pid)
    saved["failed"] = sorted(failed)
    save(pid, saved)
    if failed:
        why = f" Last error from the voice service: {pl.last_tts_error[0]}." if pl.last_tts_error[0] else ""
        raise RuntimeError(f"Voice '{proj['voice']}' could not finish {len(failed)} of {count} lines.{why} "
                           "Finished lines are kept. Check your internet, update edge-tts "
                           "(pip install -U edge-tts) and press Retry, or edit the lines below.")


def repair(pid, proj, lines):
    set_status(pid, "processing", f"Repairing {len(lines)} lines the voice could not read")
    items = [{"id": i, "original": proj["segments"][i]["original"],
              "text": proj["segments"][i]["translated"]} for i in lines]
    try:
        fixed = pl.rewrite_for_voice(items, proj["language"])
    except Exception:  # noqa - the lines can still be edited by hand
        traceback.print_exc()
        return
    for i in lines:
        if fixed.get(i) and not pl.foreign_script(fixed[i], proj["language"]):
            proj["segments"][i]["translated"] = fixed[i]
    saved = load(pid)
    saved["segments"] = proj["segments"]
    save(pid, saved)


def try_again(pid, proj, lines):
    """Voice the given lines one by one; returns those still missing (untried ones first)."""
    failed, in_a_row = [], 0
    for n, i in enumerate(lines):
        set_status(pid, "processing", f"Retrying voice line {i + 1} ({n + 1}/{len(lines)})")
        try:
            synth_segment(pid, i, proj)
            in_a_row = 0
        except Exception:  # noqa
            traceback.print_exc()
            failed.append(i)
            in_a_row += 1
            if in_a_row == 3:  # probably an outage: stop and wait instead of hammering the service
                return lines[n + 1:] + failed
    return failed


def ensure_background(video, d):
    """Create d/background.wav (original sound without the speech), unless it is already there."""
    if (d / "background.wav").exists():
        return True
    try:
        return pl.separate_background(video, d)
    except Exception as e:  # noqa - never fall back to audio that still has the speech
        raise RuntimeError(f"Could not remove the original speech. Check that Demucs works. {e}")


def gate_subtitles(pid, proj, d, total):
    """Before any voice is made: stop early when the subtitle times clearly do not fit the speech in this video."""
    set_status(pid, "processing", "Checking that the subtitles belong to this video")
    try:
        import copy
        info = pl.sync_times(copy.deepcopy(proj["segments"]), pl.speech_regions(d / "audio.mp3", d), total, apply=False)
    except Exception:  # noqa - never block a job because of the check itself
        traceback.print_exc()
        return
    if info.get("checked") and info["verdict"] == "wrong":
        raise RuntimeError(
            f"This subtitle file does not seem to belong to this video: only {info['hits']}% of its lines start where "
            "someone starts speaking, even after the best time shift. Nothing was voiced. "
            "Choose the right .srt file and start again. If you are sure it is correct (for example the video has "
            "loud music over the speech), untick \"Check times against the video\" to use your times as they are.")


def sync_subtitle_times(pid, proj, d, separation, total):
    """Compare the subtitle times with when people really speak in the video, and correct the times (not the text)."""
    set_status(pid, "processing", "Checking subtitle times against the video")
    try:
        if separation is not None:
            separation.result()  # waits for Demucs: its speech-only track gives the most exact timing
        source = d / "vocals.wav" if (d / "vocals.wav").exists() else d / "audio.mp3"
        regions = pl.speech_regions(source, d)
        info = pl.sync_times(proj["segments"], regions, total)
    except Exception:  # noqa - the times in your file are still usable
        traceback.print_exc()
        info = {"checked": False}
    rep = proj.get("translation_report") or {"text": "", "problems": []}
    if not info.get("checked"):
        rep["problems"].append("Could not find clear speech in the video to check the times, so your subtitle times were used as they are.")
    else:
        bits = [f"Times checked against the video: match {info['before']}% to {info['after']}%."]
        if abs(info["shift"]) >= 0.1:
            bits.append(f"Your subtitles were {abs(info['shift']):.1f}s {'late' if info['shift'] < 0 else 'early'} and were shifted.")
        if info["stretch"] != 1.0:
            bits.append(f"Speed difference corrected (x{info['stretch']}).")
        if info["snapped"]:
            bits.append(f"{info['snapped']} line starts adjusted to the real speech.")
        rep["text"] = (rep.get("text", "") + " " + " ".join(bits)).strip()
        bits_hit = f"{info['hits']}% of line starts match the start of speech."
        rep["text"] += " " + bits_hit
        if info["verdict"] != "ok":
            rep["problems"].append("The times do not fit the speech well, so this subtitle file may be for a different "
                                   "cut of the video. Listen to the preview and check the lines.")
    proj["translation_report"] = rep
    proj["synced"] = True  # only once, so Retry never moves lines you edited
    saved = load(pid)
    saved.update(segments=proj["segments"], translation_report=rep, synced=True)
    save(pid, saved)


def tighten(pid, proj):
    """Shorten the translations that are clearly too long for their time, then voice them again."""
    if pl.MOCK or proj.get("tightened") or os.environ.get("TIGHTEN", "1") != "1":
        return
    d, segs, items = DATA / pid, proj["segments"], []
    for i, s in enumerate(segs):
        until = segs[i + 1]["start"] if i + 1 < len(segs) else s["end"] + 1.0
        slot = max(until - s["start"], s["end"] - s["start"], 0.3)
        spoken = pl.duration(d / f"seg_{i}.wav")
        if spoken > slot * TIGHTEN_RATIO:
            items.append({"id": i, "original": s["original"], "text": s["translated"],
                          "keep": round(max(slot * 1.1 / spoken, 0.65), 2)})
    if not items:
        return
    set_status(pid, "processing", f"Tightening {len(items)} long lines")
    proj["tightened"] = True  # only once, so Retry never rewrites your edits
    try:
        shorter = pl.shorten_lines(items, proj["language"])
    except Exception:  # noqa - optional step: keep the first translation
        traceback.print_exc()
        return
    changed = False
    saved = load(pid)
    saved["tightened"] = True
    save(pid, saved)
    for item in items:
        i, text = item["id"], shorter.get(item["id"], "")
        if text and len(text) < len(item["text"]) and not pl.bad_translation(text, proj["language"]):
            segs[i]["translated"] = text
            (d / f"seg_{i}.wav").unlink(missing_ok=True)
            changed = True
    if changed:
        saved = load(pid)
        saved["segments"] = segs
        save(pid, saved)
        generate_voices(pid, proj)


def fix_wrong_language(pid, proj):
    """Translate again every line containing another language (e.g. Thai inside Khmer). A line that
    cannot be fixed stops the job and is shown for editing: it is never voiced as it is."""
    if pl.MOCK or proj.get("from_srt"):  # your own subtitles are never rewritten by Gemini
        return
    segs, lang = proj["segments"], proj["language"]
    bad = [i for i, s in enumerate(segs) if pl.bad_translation(s["translated"], lang)]
    if not bad:
        return
    before = {i: segs[i]["translated"] for i in bad}
    problem = ""
    try:
        for n in range(0, len(bad), 30):  # first in groups
            set_status(pid, "processing", f"Fixing mixed-language lines {n}/{len(bad)}")
            pl.ensure_language(segs, lang, bad[n:n + 30])
        stubborn = [i for i in bad if pl.foreign_script(segs[i]["translated"], lang)]
        for n, i in enumerate(stubborn, 1):  # then one line at a time
            set_status(pid, "processing", f"Fixing difficult line {i + 1} ({n}/{len(stubborn)})")
            pl.ensure_language(segs, lang, [i], rounds=4)
    except Exception as e:  # noqa
        traceback.print_exc()
        problem = f" Details: {e}"
    for i in bad:
        if segs[i]["translated"] != before[i]:
            (DATA / pid / f"seg_{i}.wav").unlink(missing_ok=True)
    wrong = [i for i in bad if pl.foreign_script(segs[i]["translated"], lang)]
    saved = load(pid)
    saved.update(segments=segs, failed=wrong)
    save(pid, saved)
    if wrong:
        raise RuntimeError(f"{len(wrong)} lines still contain text that is not {lang}. "
                           "Edit them below, or press Retry to try again." + problem)


def improve_translation(proj):
    """Accurate translation of the saved transcript: English meaning, then the target language, then a review
    pass. Never raises. Leaves a short report in proj["translation_report"] that the page shows."""
    segs, lang = proj["segments"], proj["language"]
    before = [s["translated"] for s in segs]
    problems = []
    pl._models_used.clear()
    try:
        pl.refine_translation(segs, lang, proj.get("notes", ""))
    except Exception as e:  # noqa
        traceback.print_exc()
        problems.append("The accuracy pass stopped early, so some lines are still the quick first translation. "
                        + str(e)[-160:])
    rewritten = sum(1 for s, b in zip(segs, before) if s["translated"] != b)
    via_english = sum(1 for s in segs if s.get("english"))
    if lang != "English" and via_english < len(segs):
        problems.append(f"The English check is missing for {len(segs) - via_english} lines.")
    corrected = 0
    try:
        corrected = len(pl.verify_translation(segs, lang))
    except Exception as e:  # noqa
        traceback.print_exc()
        problems.append("The review pass failed. " + str(e)[-160:])
    used = sorted(pl._models_used) or [pl._last_model[0] or "Gemini"]
    lite = [m for m in used if "lite" in m]
    if lite:
        problems.append(f"Part of this translation was written by a lite model ({', '.join(lite)}), which misreads "
                        "idioms more often. Your daily quota for the better models is probably used up: press "
                        "Re-translate again later (or set TRANSLATE_NO_LITE=1 to stop instead of using lite models).")
    fixed = sum(1 for s in segs if s.get("heard"))
    text = (f"Khmer translation by {', '.join(used)}: {len(segs)} lines, "
            f"{via_english} translated through English, {fixed} mishearings repaired, "
            f"{corrected} corrected by the reviewer.")
    proj["translation_report"] = {"text": text, "problems": problems}
    print("[info]", text, *problems)
    return proj["translation_report"]


def rebuild(pid, bg_volume, retighten=False):
    """Voices for changed or missing lines, timing, background sound and the final video."""
    d = DATA / pid
    current = load(pid)
    fix_wrong_language(pid, current)
    generate_voices(pid, current)  # only lines that changed or are missing
    if retighten:
        current["tightened"] = False
        tighten(pid, current)
    pl.schedule(current["segments"], d)
    saved = load(pid)
    saved["segments"] = current["segments"]
    save(pid, saved)
    set_status(pid, "processing", "Mixing video")
    if bg_volume > 0 and not (d / "background.wav").exists():
        set_status(pid, "processing", "Removing the original speech (first time only)")
        ensure_background(d / current.get("input", current["video"]), d)
        set_status(pid, "processing", "Mixing video")
    pl.render(d / current["video"], current["segments"], d, d / "dubbed.mp4", bg_volume)
    pl.make_srt(current["segments"], d / "subtitles.srt")
    set_status(pid, "done", "Done")


def process(pid):
    d = DATA / pid
    t0 = time.perf_counter()

    def lap(label):
        print(f"[time] {label}: {time.perf_counter() - t0:.0f}s since start")

    try:
        proj = load(pid)
        video = d / proj.get("input", proj["video"])  # always start from the upload
        # the video is cleaned up in the background while the audio is being dubbed
        background = ThreadPoolExecutor(max_workers=1)
        cleanup = background.submit(pl.normalize_video, video, d / "source.mp4")
        background.shutdown(wait=False)
        set_status(pid, "processing", "Extracting audio")
        if not pl.has_audio(video):
            raise RuntimeError("This file has no sound, so there is nothing to dub.")
        pl.extract_audio(video, d / "audio.mp3")
        total = pl.duration(d / "audio.mp3")
        mmss = f"{int(total // 60)}:{int(total % 60):02d}"
        print(f"[info] media length: audio {total:.1f}s (video track {pl.stream_duration(video, 'v:0')})")

        # speech removal runs in the background while Gemini transcribes
        separation = None
        if proj.get("keep_music"):
            remover = ThreadPoolExecutor(max_workers=1)
            separation = remover.submit(ensure_background, video, d)
            remover.shutdown(wait=False)

        proj = load(pid)
        if proj.get("from_srt"):
            # the lines come from your subtitle file: no listening and no translation, so no Gemini requests at all
            set_status(pid, "processing", "Using your subtitles")
            proj = load(pid)
            kept = [s for s in proj["segments"] if s["start"] < total - 0.2]
            if not kept:
                raise RuntimeError(f"All {len(proj['segments'])} subtitle lines start after the end of this video "
                                   f"({mmss}). Check that the subtitle file belongs to this video.")
            for s in kept:
                s["end"] = min(s["end"], total)
            late = len(proj["segments"]) - len(kept)
            proj["segments"] = kept
            proj["translation_report"] = {
                "text": f"Voiced from your subtitle file ({proj.get('subtitle_name', 'subtitles')}): {len(kept)} lines. "
                        "No Gemini requests were used.",
                "problems": ([f"{late} subtitle line(s) start after the end of the video and were skipped."]
                             if late else [])}
            save(pid, proj)
            if proj.get("sync_times", True) and not proj.get("synced"):
                gate_subtitles(pid, proj, d, total)  # stops here, in seconds, if the file is for another video
        else:
            set_status(pid, "processing", f"Transcribing & translating (audio length {mmss})")
            proj = load(pid)
        if not proj["segments"]:  # on Retry the saved transcript is reused (no Gemini requests)
            proj["segments"] = pl.transcribe_translate(
                d / "audio.mp3", proj["language"],
                progress=lambda i, n: set_status(pid, "processing",
                                                 f"Transcribing {i}/{n} done (audio length {mmss})"))
            if not proj["segments"]:
                raise RuntimeError("No speech was found in this video.")
            proj["tightened"] = False
            for old in d.glob("seg_*.wav"):
                old.unlink()
            save(pid, proj)  # keep the transcript right away: a Retry never listens to the audio again
        if any(not s.get("translated", "").strip() for s in proj["segments"]):
            set_status(pid, "processing", "Translating to Khmer")
            improve_translation(proj)  # never raises; the page shows what happened
            missing = [i + 1 for i, s in enumerate(proj["segments"]) if not s.get("translated", "").strip()]
            saved = load(pid)
            saved.update(segments=proj["segments"], translation_report=proj.get("translation_report"))
            save(pid, saved)
            if missing:
                raise RuntimeError(f"{len(missing)} lines could not be translated yet (e.g. line {missing[0]}). "
                                   "Finished lines are kept. Press Retry in a minute.")
        lap("transcribed")
        fix_wrong_language(pid, proj)
        lap("language check")
        generate_voices(pid, proj)
        lap("first voice pass")
        tighten(pid, proj)
        lap("tightened")
        if proj.get("from_srt") and proj.get("sync_times", True) and not proj.get("synced"):
            sync_subtitle_times(pid, proj, d, separation, total)
        pl.schedule(proj["segments"], d)
        saved = load(pid)
        saved.update(segments=proj["segments"])
        save(pid, saved)
        lap("voices generated")
        has_background = False
        if separation is not None:
            set_status(pid, "processing", "Removing the original speech (almost done)")
            has_background = separation.result()
            lap("speech removed")
        set_status(pid, "processing", "Preparing video")
        if cleanup.result():
            video = d / "source.mp4"
            proj = load(pid)
            proj["video"] = video.name  # preview and download both use this file
            save(pid, proj)
        lap("video prepared")
        bg_volume = 1.0 if has_background else 0.0  # never mix in the original speech by default
        proj = load(pid)
        proj["bg_volume"] = bg_volume
        save(pid, proj)
        set_status(pid, "processing", "Mixing video")
        pl.render(video, proj["segments"], d, d / "dubbed.mp4", bg_volume)
        pl.make_srt(proj["segments"], d / "subtitles.srt")
        lap("finished")
        set_status(pid, "done", "Done")
    except Exception as e:  # noqa
        traceback.print_exc()
        set_status(pid, "error", error=str(e))


@app.get("/api/options")
def options():
    return {"languages": pl.LANGUAGES, "voices": pl.VOICES, "mock": pl.MOCK}


@app.post("/api/projects")
def create(file: UploadFile = File(...), language: str = Form("Khmer"), voice: str = Form("Piseth (Male)"),
                 keep_music: bool = Form(True), notes: str = Form(""), srt: Optional[UploadFile] = File(None),
                 sync: bool = Form(True)):
    language = "Khmer"  # DubStudio dubs into Khmer only
    segments, srt_name = [], None
    if srt is not None and srt.filename:  # your own Khmer subtitles: checked before anything is saved
        try:
            segments = pl.parse_subtitles(srt.file.read())
        except ValueError as e:
            raise HTTPException(400, str(e))
        srt_name = srt.filename
    pid = uuid.uuid4().hex[:10]
    d = DATA / pid
    d.mkdir()
    name = "input" + Path(file.filename or "video.mp4").suffix.lower()
    with open(d / name, "wb") as f:
        shutil.copyfileobj(file.file, f)
    save(pid, {"id": pid, "title": file.filename, "video": name, "input": name, "language": language,
               "voice": voice, "keep_music": keep_music, "notes": notes.strip()[:2000], "status": "queued", "step": "Queued", "segments": segments, "error": None,
               **({"from_srt": True, "subtitle_name": srt_name, "tightened": True, "sync_times": sync} if segments else {})})
    threading.Thread(target=process, args=(pid,), daemon=True).start()
    return {"id": pid}


class RetryBody(BaseModel):
    texts: dict = {}


@app.post("/api/projects/{pid}/retry")
def retry(pid: str, body: Optional[RetryBody] = None):
    with _files:  # two quick clicks must not start two jobs
        start_retry(pid, body)
    return {"ok": True}


def start_retry(pid, body):
    proj = load(pid)
    if proj["status"] != "error":
        raise HTTPException(409, "Nothing to retry")
    for key, text in (body.texts if body else {}).items():
        i = int(key)
        if 0 <= i < len(proj["segments"]):
            proj["segments"][i]["translated"] = text
            (DATA / pid / f"seg_{i}.wav").unlink(missing_ok=True)
    proj.update(status="queued", step="Retrying", error=None, failed=[])
    save(pid, proj)
    threading.Thread(target=process, args=(pid,), daemon=True).start()


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return load(pid)


class SegEdit(BaseModel):
    translated: str


@app.post("/api/projects/{pid}/segments/{i}")
def edit_segment(pid: str, i: int, body: SegEdit):
    proj = load(pid)
    if proj["status"] in BUSY:
        raise HTTPException(409, "Please wait until the current job is finished")
    if not 0 <= i < len(proj["segments"]):
        raise HTTPException(404, "Segment not found")
    proj["segments"][i]["translated"] = body.translated
    try:
        synth_segment(pid, i, proj)
        pl.schedule(proj["segments"], DATA / pid)
        save(pid, proj)
    except Exception as e:  # noqa
        raise HTTPException(500, str(e))
    return {"ok": True, "segments": proj["segments"]}


@app.get("/api/projects/{pid}/segments/{i}/audio")
def segment_audio(pid: str, i: int):
    p = pdir(pid) / f"seg_{i}_fit.wav"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav", headers={"Cache-Control": "no-store"})


class RenderOpts(BaseModel):
    bg_volume: float = 0.0


@app.post("/api/projects/{pid}/render")
def rerender(pid: str, opts: RenderOpts):
    d = pdir(pid)
    with _files:
        proj = load(pid)
        if proj["status"] in BUSY:
            raise HTTPException(409, "A job is already running for this video")
        proj.update(bg_volume=opts.bg_volume, status="processing", step="Mixing video", error=None)
        save(pid, proj)

    def job():
        try:
            rebuild(pid, opts.bg_volume)
        except Exception as e:  # noqa
            traceback.print_exc()
            set_status(pid, "error", error=str(e))
    threading.Thread(target=job, daemon=True).start()
    return {"ok": True}


class RetranslateBody(BaseModel):
    notes: str = ""
    bg_volume: float = 0.0


@app.post("/api/projects/{pid}/retranslate")
def retranslate(pid: str, body: RetranslateBody):
    """Translate the saved transcript again, accurately, then voice the changed lines and render again.
    Replaces ALL translated lines (manual edits too)."""
    d = pdir(pid)
    with _files:
        proj = load(pid)
        if proj["status"] in BUSY:
            raise HTTPException(409, "A job is already running for this video")
        if not proj.get("segments"):
            raise HTTPException(400, "There is nothing to translate yet")
        if proj.get("from_srt"):
            raise HTTPException(400, "This project uses your own subtitle file, so there is nothing to translate. "
                                     "Edit a line and press Regenerate voice, or upload a new subtitle file.")
        proj.update(notes=body.notes.strip()[:2000] or proj.get("notes", ""), bg_volume=body.bg_volume,
                    status="processing", step="Re-translating with Gemini", error=None)
        save(pid, proj)

    def job():
        try:
            current = load(pid)
            before = [s["translated"] for s in current["segments"]]
            for s in current["segments"]:
                s.pop("english", None)  # the English meaning is made again with the new notes
            improve_translation(current)
            for i, (s, b) in enumerate(zip(current["segments"], before)):
                if s["translated"] != b:
                    (d / f"seg_{i}.wav").unlink(missing_ok=True)  # this line gets a new voice
            saved = load(pid)
            saved.update(segments=current["segments"], translation_report=current["translation_report"])
            save(pid, saved)
            rebuild(pid, body.bg_volume, retighten=True)
        except Exception as e:  # noqa
            traceback.print_exc()
            set_status(pid, "error", error=str(e))
    threading.Thread(target=job, daemon=True).start()
    return {"ok": True}


@app.get("/api/projects/{pid}/background")
def background_audio(pid: str):
    p = pdir(pid) / "background.wav"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")


@app.get("/api/projects/{pid}/video")
def original_video(pid: str):
    d, proj = pdir(pid), load(pid)
    return FileResponse(d / proj["video"])


@app.get("/api/projects/{pid}/download/{kind}")
def download(pid: str, kind: str):
    d = pdir(pid)
    files = {"video": ("dubbed.mp4", "video/mp4"), "srt": ("subtitles.srt", "text/plain")}
    if kind not in files:
        raise HTTPException(404)
    name, mt = files[kind]
    title = Path(load(pid).get("title") or "video").stem
    saved_as = title + Path(name).suffix  # keep the original video title
    if not (d / name).exists():
        raise HTTPException(404, "Not ready")
    return FileResponse(d / name, media_type=mt, filename=saved_as, headers={"Cache-Control": "no-store"})


def page(name: str) -> str:
    return (ROOT / "static" / name).read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index():
    return page("index.html")


@app.get("/dubber", response_class=HTMLResponse)
def dubber_page():
    return page("dubber.html")


@app.get("/srtdub", response_class=HTMLResponse)
def srtdub_page():
    return page("srtdub.html")


@app.get("/combine", response_class=HTMLResponse)
def combine_page():
    return page("combine.html")