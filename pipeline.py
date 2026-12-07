"""Dubbing pipeline: FFmpeg + Demucs (vocal removal) + Gemini (transcribe/translate) + TTS."""
import array
import asyncio
import base64
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import wave
from pathlib import Path

MOCK = os.environ.get("MOCK") == "1"
TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.7-flash")
# used in this order when TEXT_MODEL has no free requests left for today (or does not exist for your key)
FALLBACK_MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_FALLBACK_MODELS",
    "gemini-3.6-flash,gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]
# Optional: a stronger model used first for the translation steps only (not for listening to the audio).
# Example: set GEMINI_TRANSLATE_MODEL=gemini-3.1-pro-preview ; if it is unavailable the normal models are used.
TRANSLATE_MODEL = os.environ.get("GEMINI_TRANSLATE_MODEL", "").strip()
TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview")
# edge = the voices shown in the page | gtts | gemini (needs quota/billing). No automatic backup voice.
TTS_PROVIDER = os.environ.get("TTS_PROVIDER", "edge").lower()
GEMINI_TTS_INTERVAL = float(os.environ.get("GEMINI_TTS_INTERVAL", "21"))  # free tier ~3 req/min; 0 on paid
EDGE_GAP = float(os.environ.get("EDGE_TTS_GAP", "0.15"))  # seconds between starting Edge requests
TTS_WORKERS = max(1, int(os.environ.get("TTS_WORKERS", "5")))  # voice lines generated at once
TTS_RATE = 24000  # output wav: 24kHz, 16-bit, mono
DEMUCS_MODEL = os.environ.get("DEMUCS_MODEL", "htdemucs")  # "htdemucs_ft" removes speech more cleanly but is ~4x slower
# DEMUCS_JOBS=4 splits the speech removal over 4 CPU processes (much faster on a many-core PC, needs more RAM).
# 1 = off, the old behaviour.
DEMUCS_JOBS = max(1, int(os.environ.get("DEMUCS_JOBS", "1")))
DUCK_BACKGROUND = os.environ.get("DUCK_BACKGROUND", "1") == "1"  # lower the background while a dubbed line speaks

# DubStudio dubs into Khmer only. The spoken language of the video is detected automatically.
LANGUAGES = ["Khmer"]

# Voices shown in the UI: (label, Edge voice id).
EDGE_VOICES = {
    "Khmer": [("Sreymom (Female)", "km-KH-SreymomNeural"), ("Piseth (Male)", "km-KH-PisethNeural")],
}
# What the web page shows: {language: [voice labels]}
VOICES = {lang: [label for label, _ in EDGE_VOICES[lang]] for lang in LANGUAGES}

GEMINI_VOICES = ["Kore", "Puck", "Charon", "Zephyr", "Fenrir", "Leda", "Aoede", "Orus"]
LEGACY_MALE = {"Puck", "Charon", "Fenrir", "Orus"}  # old Gemini names saved in older projects

GTTS_LANG = {"Khmer": "km"}


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-800:]}")
    return r.stdout


def duration(path):
    """Length in seconds. WAV files are read from their header (no ffprobe process, which is slow to start
    on Windows); anything else is measured with ffprobe."""
    if str(path).lower().endswith(".wav"):
        try:
            with wave.open(str(path), "rb") as w:
                return w.getnframes() / w.getframerate()
        except Exception:  # noqa - an unusual wav header: ask ffprobe
            pass
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip())


def stream_duration(path, selector):
    """Duration in seconds of one stream (e.g. "v:0" or "a:0"), or None if unknown."""
    try:
        out = run(["ffprobe", "-v", "error", "-select_streams", selector, "-show_entries",
                   "stream=duration", "-of", "default=nw=1:nk=1", str(path)])
        return float(out.split()[0])
    except Exception:  # noqa - no such stream, or duration reported as N/A
        return None


def _client():
    from google import genai
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY (free key at aistudio.google.com)")
    return genai.Client(api_key=key)


def _with_retry(fn, tries=6, wait=15):
    """Retry on rate-limit / temporary server errors (429, 503), waiting longer each time (wait, 2*wait, ...)."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa
            msg = str(e)
            kind = type(e).__name__ + " " + msg
            temporary = any(t in kind for t in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED",
                            "UNAVAILABLE", "INTERNAL", "DEADLINE", "Timeout", "timed out", "Connect",
                            "disconnected", "RemoteProtocolError", "getaddrinfo"))
            if not temporary or "PerDay" in msg or attempt == tries:  # a daily limit will not clear soon
                raise
            time.sleep(wait * attempt)


# ---------- Genre glossary (glossary.json) ----------
GLOSSARY_FILE = Path(__file__).parent / "glossary.json"
_terms_cache = {"mtime": None, "entries": []}


def _load_terms():
    """Entries of glossary.json. The file is read again whenever you save it, so edits need no restart."""
    try:
        mtime = GLOSSARY_FILE.stat().st_mtime
    except OSError:
        return []
    if _terms_cache["mtime"] != mtime:
        try:
            data = json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
            entries = [e for e in data.get("entries", []) if e.get("terms") and e.get("english")]
        except (ValueError, AttributeError):
            print("[glossary] glossary.json is not valid JSON: ignored until fixed")
            entries = []
        _terms_cache.update(mtime=mtime, entries=entries)
    return _terms_cache["entries"]


def _term_line(e) -> str:
    line = f"- {e['terms'][0]} = {e['english']}"
    if e.get("khmer"):
        line += f" | Khmer: {e['khmer']}"
    if e.get("note"):
        line += f" ({e['note']})"
    return line


def term_hints(texts) -> str:
    """Prompt text with the glossary entries that occur in the given spoken lines ('' if none)."""
    blob = "\n".join(t for t in texts if t).lower()
    found = [e for e in _load_terms() if any(t.lower() in blob for t in e["terms"])]
    if not found:
        return ""
    return ("Genre terms found in these lines. Use exactly these meanings and never translate them word for "
            "word:\n" + "\n".join(_term_line(e) for e in found) + "\n")


def term_hints_all(limit: int = 80) -> str:
    """Short list of all glossary terms, for the first listening pass (no transcript exists yet)."""
    entries = _load_terms()[:limit]
    if not entries:
        return ""
    return ("\nGenre terms that may be spoken (idioms, titles, cultivation words). When you hear one, make the "
            "'english' meaning follow this list, not a literal translation:\n"
            + "\n".join(f"- {e['terms'][0]} = {e['english']}" for e in entries) + "\n")


# ---------- Step 0: clean up the video timeline ----------
def _can_copy_video(src: Path) -> bool:
    """True if the picture can be copied as it is: H.264 yuv420p, constant frame rate, even size, starting at 0.
    Copying takes a second or two; re-encoding a whole video takes minutes."""
    try:
        out = run(["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries",
                   "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,start_time",
                   "-of", "json", str(src)])
        v = json.loads(out)["streams"][0]
        num, _, den = v["avg_frame_rate"].partition("/")
        fps = float(num) / float(den or 1)
        rnum, _, rden = v["r_frame_rate"].partition("/")
        rfps = float(rnum) / float(rden or 1)
        return (v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"
                and v["width"] % 2 == 0 and v["height"] % 2 == 0
                and 0 < fps <= 60 and abs(fps - rfps) < 0.01
                and abs(float(v.get("start_time") or 0)) < 0.05
                and src.suffix.lower() in (".mp4", ".mov", ".m4v"))
    except Exception:  # noqa - unsure: re-encode, which is always safe
        return False


def normalize_video(src: Path, out: Path) -> bool:
    """Make a plain MP4 (picture and sound both starting at 0), so the preview and the downloaded file share
    one timeline. A clean H.264 file is only copied (fast); anything else is re-encoded.
    Returns False for audio-only uploads."""
    video = run(["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries",
                 "stream=index", "-of", "csv=p=0", str(src)]).strip()
    if not video:
        return False
    audio = ["-af", "aresample=async=1:first_pts=0", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    if _can_copy_video(src):
        run(["ffmpeg", "-y", "-i", str(src), "-map", "0:V:0", "-map", "0:a:0?", "-c:v", "copy"]
            + audio + [str(out)])
        return True
    run(["ffmpeg", "-y", "-i", str(src), "-map", "0:V:0", "-map", "0:a:0?",
         "-vf", "fps=30:start_time=0,scale=trunc(iw/2)*2:trunc(ih/2)*2",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-threads", "0"]
        + audio + [str(out)])
    return True


# ---------- Step 1: extract audio ----------
def extract_audio(video: Path, out: Path):
    run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-af", "aresample=async=1:first_pts=0",  # keep the same timeline as the video
         "-b:a", "48k", str(out)])


_demucs_lock = threading.Lock()


# ---------- Step 1b: remove vocals (keep music / effects) ----------
def separate_background(video: Path, work: Path) -> bool:
    """Like CapCut's "Remove vocals": uses Demucs to split speech from music/effects and
    saves the speech-free track as work/background.wav. Returns True on success."""
    if MOCK:
        return False
    src = work / "bg_src.wav"
    outdir = work / "sep"
    run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "2", "-ar", "44100",
         "-af", "aresample=async=1:first_pts=0", str(src)])
    jobs = ["-j", str(DEMUCS_JOBS)] if DEMUCS_JOBS > 1 else []  # more CPU cores at once (uses more memory)
    with _demucs_lock:  # one at a time: two together can run out of memory
        run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", DEMUCS_MODEL,
         "--overlap", "0.1",  # a bit faster than the default 0.25
         *jobs, "-o", str(outdir), str(src)])
    result = outdir / DEMUCS_MODEL / src.stem / "no_vocals.wav"
    if not result.exists():
        raise RuntimeError("Demucs finished but no_vocals.wav was not found")
    voice_stem = outdir / DEMUCS_MODEL / src.stem / "vocals.wav"
    if voice_stem.exists():  # speech only: lets "Dub with SRT" check your subtitle times against the real speech
        shutil.copyfile(voice_stem, work / "vocals.part")
        os.replace(work / "vocals.part", work / "vocals.wav")
    shutil.copyfile(result, work / "background.part")
    os.replace(work / "background.part", work / "background.wav")  # never leave half a file
    shutil.rmtree(outdir, ignore_errors=True)
    src.unlink(missing_ok=True)
    return True


# ---------- Step 2: transcribe + translate ----------
PROMPT = """You are a professional transcriber and translator preparing a video for dubbing.
Listen to the audio (it may be in any language). Split the speech into natural segments (one sentence or
short phrase each, roughly 2-10 seconds). For every segment return:
- start, end: seconds (float) in the audio
- speaker: "Speaker 1", "Speaker 2", ... (consistent per voice)
- original: the exact transcript in the spoken language
- english: a clear, natural, ACCURATE English translation. Keep the full meaning, who does what to whom,
  names, titles, numbers and tone. Translate idioms and set phrases (for example 旁门左道) by their meaning.
  Spell personal names the same way every time (pinyin for Chinese names). No notes, no brackets.
  If the speech is already English, copy it.
Rules:
- Transcribe EVERY spoken word. Never skip, merge or summarise speech.
- Each segment must be at most 10 seconds. Split longer speech at natural pauses.
- Segments must cover all the speech in the audio, from the first word to the last.
Ignore music and silence. Return JSON only: a list of objects with those keys."""


CHUNK_SECONDS = int(os.environ.get("CHUNK_SECONDS", "30"))  # audio is sent to Gemini in short pieces
TRANSCRIBE_WORKERS = int(os.environ.get("TRANSCRIBE_WORKERS", "5"))  # pieces sent to Gemini at once
MAX_SEGMENT = 14.0  # a longer segment probably means Gemini skipped speech; it gets redone


def _gemini_segments(chunk: Path, target_lang: str, length: float, strict: bool = False):
    """Transcribe one audio piece and give its English meaning. Times are relative to the start of the piece.
    The (small) mp3 is sent inside the request: no upload and no waiting for the file to become active."""
    from google.genai import types
    client = _client()
    audio = types.Part.from_bytes(data=chunk.read_bytes(), mime_type="audio/mp3")
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "start": {"type": "NUMBER"}, "end": {"type": "NUMBER"},
        "speaker": {"type": "STRING"}, "original": {"type": "STRING"},
        "english": {"type": "STRING"}},
        "required": ["start", "end", "speaker", "original", "english"]}}
    prompt = (PROMPT + term_hints_all()
              + f"\nThis audio is exactly {length:.0f} seconds long. "
                f"Every start and end time must be between 0 and {length:.0f}.")
    if strict:
        prompt += ("\nThis short audio contains several sentences. Return one segment per sentence "
                   "or short phrase, each at most 6 seconds, and do not leave any speech out.")
    for attempt in (1, 2):
        # No temperature set: Gemini 3.x models work best with the default.
        resp = _generate(client, [audio, prompt], types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema), first=LISTEN_MODEL or None)
        try:
            return json.loads(resp.text)
        except ValueError:
            if attempt == 2:
                raise


_used_up = {}  # model -> time its daily quota ran out
_last_model = [None]  # the model that answered last
_models_used = set()  # every model that answered since the last .clear() (shown in the translation report)
# TRANSLATE_NO_LITE=1: never fall back to "lite" models (weaker, they misread idioms). The job then stops with
# a clear message when the better models are out of quota, instead of silently giving a poorer translation.
NO_LITE = os.environ.get("TRANSLATE_NO_LITE", "0") == "1"
# An overloaded model (503) used to be retried for up to 225 s per request, and every stage waited again. Now a model
# gets GEMINI_TRIES tries (waits of GEMINI_WAIT, 2*GEMINI_WAIT seconds) and then the next model is tried.
# GEMINI_LISTEN_MODEL (for example gemini-3.5-flash-lite): model tried first when LISTENING to the audio (about 10 requests
# per 4-minute video). The better models then keep their small free daily quota for the translation steps.
LISTEN_MODEL = os.environ.get("GEMINI_LISTEN_MODEL", "").strip()
GEMINI_TRIES = max(1, int(os.environ.get("GEMINI_TRIES", "3")))
GEMINI_WAIT = float(os.environ.get("GEMINI_WAIT", "5"))
REPAIR = os.environ.get("REPAIR_TRANSCRIPT", "1") == "1"  # fix speech-recognition mistakes before translating


def _generate(client, contents, config, first=None):
    """Ask TEXT_MODEL; if its daily quota is used up, move on to the fallback models."""
    text_only = all(isinstance(c, str) for c in contents)  # False when audio is sent along (the listening step)
    models = list(dict.fromkeys([first or TEXT_MODEL, TEXT_MODEL] + FALLBACK_MODELS))
    for model in models:
        if time.time() - _used_up.get(model, 0) < 3600:  # try it again after an hour
            continue
        # TRANSLATE_NO_LITE only applies to the text steps (translating, reviewing). Listening to the audio may
        # still use a lite model, so a quota problem does not stop the whole job.
        if NO_LITE and text_only and "lite" in model:
            continue
        try:
            reply = _with_retry(lambda: client.models.generate_content(
                model=model, contents=contents, config=config), tries=GEMINI_TRIES, wait=GEMINI_WAIT)
            _last_model[0] = model
            _models_used.add(model)
            return reply
        except Exception as e:  # noqa
            if not any(t in str(e) for t in ("PerDay", "NOT_FOUND", "503", "UNAVAILABLE")):
                raise
            if "PerDay" in str(e) or "NOT_FOUND" in str(e):
                _used_up[model] = time.time()
            reason = " ".join(str(e).split())[:200]
            print(f"[gemini] {model} is not available now ({reason}), trying the next model")
    raise RuntimeError("No Gemini model could answer (tried " + ", ".join(models) + "). The daily free quota "
                       "may be used up, or the service is busy. Press Retry later; finished parts are kept.")


def _speech_onsets(audio: Path):
    """Times (seconds) where sound starts again after a pause."""
    r = subprocess.run(["ffmpeg", "-i", str(audio), "-af", "silencedetect=noise=-35dB:d=0.25",
                        "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return [float(line.split("silence_end:")[1].split()[0])
            for line in r.stderr.splitlines() if "silence_end:" in line]


def snap_to_speech(segments, onsets, reach=0.8):
    """Gemini times are approximate: move each start to a real speech onset close to it."""
    previous = -1.0
    for s in segments:
        near = [t for t in onsets if abs(t - s["start"]) <= reach and previous < t < s["end"] - 0.3]
        if near:
            s["start"] = round(min(near, key=lambda t: abs(t - s["start"])), 3)
        previous = s["start"]
    return segments


def shorten_lines(items, lang: str):
    """items: [{id, original, text, keep}] where keep is the share of the length to aim for.
    One Gemini request. Returns {id: shorter text}."""
    from google.genai import types
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
    prompt = (f"These {lang} dubbing lines take too long to say. Rewrite each in natural spoken {lang}, "
              "shortened to about the share of its current length given in 'keep' (0.7 = 70%). "
              "Keep the meaning of 'original', including names and numbers. No notes, no brackets. "
              "Return JSON only: a list of {id, text}.\n"
              + term_hints([x["original"] for x in items])
              + "Shortening must never drop the meaning of these genre terms.\n"
              + json.dumps(items, ensure_ascii=False))
    resp = _generate(_client(), [prompt], types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=schema))
    return {int(r["id"]): r["text"].strip() for r in json.loads(resp.text)}


def rewrite_for_voice(items, lang: str):
    """Lines the voice could not read. items: [{id, original, text}]. One Gemini request."""
    from google.genai import types
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
    prompt = (f"A {lang} text-to-speech voice could not read these lines. Rewrite each one entirely in "
              f"{lang}, using only the {lang} writing system and basic punctuation. Translate any other "
              "language, write foreign names as they sound, and spell out numbers and symbols as words. "
              "Keep the meaning and keep it short. Return JSON only: a list of {id, text}.\n"
              + json.dumps(items, ensure_ascii=False))
    resp = _generate(_client(), [prompt], types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=schema))
    return {int(r["id"]): r["text"].strip() for r in json.loads(resp.text)}


def _silence_midpoints(audio: Path):
    """Times (seconds) in the middle of pauses, used to cut the audio between words."""
    r = subprocess.run(["ffmpeg", "-i", str(audio), "-af", "silencedetect=noise=-35dB:d=0.4",
                        "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    mids, start = [], None
    for line in r.stderr.splitlines():
        if "silence_start:" in line:
            start = float(line.split("silence_start:")[1].split()[0])
        elif "silence_end:" in line and start is not None:
            end = float(line.split("silence_end:")[1].split()[0])
            mids.append((start + end) / 2)
            start = None
    return mids


def _chunk_plan(audio: Path, total: float):
    """[(start, end), ...] pieces of about CHUNK_SECONDS, cut at pauses where possible."""
    target = CHUNK_SECONDS
    if total <= target * 1.3:
        return [(0.0, total)]
    silences = _silence_midpoints(audio)
    plan, start = [], 0.0
    while total - start > target * 1.3:
        ideal = start + target
        near = [m for m in silences if start + target * 0.6 <= m <= start + target * 1.2]
        end = min(near, key=lambda m: abs(m - ideal)) if near else ideal
        plan.append((start, end))
        start = end
    plan.append((start, total))
    return plan


def _cut(audio: Path, start: float, length: float, out: Path):
    run(["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(audio),
         "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out)])


def _place(raw, offset: float, length: float):
    """Move a piece's segments to absolute time; drop ones Gemini placed past the end of the piece."""
    out = []
    for s in raw:
        start, end = float(s["start"]), float(s["end"])
        if start >= length:
            continue
        start = max(start, 0.0)
        s["start"], s["end"] = start + offset, min(end, length) + offset
        out.append(s)
    return out


def transcribe_translate(audio: Path, target_lang: str, progress=None):
    """Returns segments [{start, end, speaker, original, english, translated=""}] with times in seconds.

    The audio is cut into short pieces at pauses (Gemini skips speech on long audio), segments
    placed beyond the real end of a piece are discarded, and any suspiciously long segment is
    transcribed again on its own.
    """
    if MOCK:
        d = duration(audio)
        n = max(1, int(d // 4))
        step = d / n
        return [{"start": round(i * step, 2), "end": round((i + 1) * step - 0.3, 2),
                 "speaker": "Speaker 1", "original": f"Original sentence {i + 1}.",
                 "english": f"English sentence {i + 1}.",
                 "translated": f"[{target_lang}] Translated sentence {i + 1}."} for i in range(n)]
    from concurrent.futures import ThreadPoolExecutor, as_completed
    total = duration(audio)
    plan = [(a, b) for a, b in _chunk_plan(audio, total) if b - a >= 0.5]

    def do_piece(i, a, b):
        # finished pieces are kept on disk, so Retry does not spend requests on them again
        saved = audio.with_name(f"asr2_{a:.1f}_{b:.1f}.json")  # transcript + English only (no Khmer yet)
        if saved.exists():
            try:
                return json.loads(saved.read_text(encoding="utf-8"))
            except ValueError:
                saved.unlink()
        result = ask_piece(i, a, b)
        saved.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

    def ask_piece(i, a, b):
        length = b - a
        if len(plan) == 1:
            return _place(_gemini_segments(audio, target_lang, length), a, length)
        chunk = audio.with_name(f"chunk_{i}.mp3")
        try:
            _cut(audio, a, length, chunk)
            return _place(_gemini_segments(chunk, target_lang, length), a, length)
        finally:
            chunk.unlink(missing_ok=True)

    def redo_piece(k, s):
        """Transcribe a suspiciously long segment again on its own; None if that fails."""
        a, length = s["start"], min(s["end"], total) - s["start"]
        piece = audio.with_name(f"redo_{k}.mp3")
        try:
            _cut(audio, a, length, piece)
            again = _place(_gemini_segments(piece, target_lang, length, strict=True), a, length)
            return again if len(again) >= 2 else None
        except Exception:  # noqa - keep the original segment if the redo fails
            return None
        finally:
            piece.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, TRANSCRIBE_WORKERS)) as ex:
        # 1) every piece at the same time (results are put back in order)
        futs = {ex.submit(do_piece, i, a, b): i for i, (a, b) in enumerate(plan)}
        results, done = {}, 0
        for f in as_completed(futs):
            results[futs[f]] = f.result()
            done += 1
            if progress:
                progress(done, len(plan))
        segs = [s for i in sorted(results) for s in results[i]]

        # 2) redo segments that are too long (a sign that speech was skipped or merged)
        long_ids = [k for k, s in enumerate(segs) if s["end"] - s["start"] > MAX_SEGMENT]
        redo = {k: ex.submit(redo_piece, k, segs[k]) for k in long_ids}
        fixed = []
        for k, s in enumerate(segs):
            again = redo[k].result() if k in redo else None
            fixed += again if again else [s]
    segs = [s for s in fixed if s["end"] > s["start"] and (s.get("original") or "").strip()]
    for s in segs:
        s.setdefault("english", s["original"])
        s["translated"] = ""  # made by refine_translation (one dedicated Khmer pass)
    segs.sort(key=lambda s: s["start"])
    return snap_to_speech(segs, _speech_onsets(audio))


_ID_TEXT_SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
TRANSLATE_WORKERS = max(1, int(os.environ.get("TRANSLATE_WORKERS", "4")))  # text batches sent at once
VERIFY = os.environ.get("VERIFY_TRANSLATION", "1") == "1"

KHMER_STYLE = (
    "KHMER STYLE (important):\n"
    "- Natural SPOKEN Khmer, as a native voice-over artist in a Khmer-dubbed film or video would say it. "
    "Not stiff literary Khmer and not word-for-word English or Chinese word order: rebuild each sentence the "
    "way a Cambodian would say it.\n"
    "- Choose pronouns and politeness from the relationship and tone (ខ្ញុំ, អ្នក, បង, អូន, ប្អូន, លោក, "
    "អ្នកស្រី, ពូ, មីង, ក្មួយ, គាត់, នាង, វា ...) and keep each speaker's way of addressing others "
    "consistent. Do not use royal/monk vocabulary for ordinary people.\n"
    "- Spell out every number, date, time, money amount, percentage and unit in Khmer WORDS. "
    "Never use digits (0-9, ០-៩) or Latin letters: the voice cannot read them.\n"
    "- Names, brands and foreign terms: write them in Khmer script following the glossary; use a common "
    "Khmer word when one exists.\n"
    "- Punctuation: end each sentence with ។ and each question with ? ; commas sparingly. "
    "No quotes, brackets, emoji, ellipsis or notes.\n"
    "- Khmer needs more syllables than English or Chinese, so choose short, common words and drop filler, "
    "but never drop meaning, names or numbers.\n"
    "- Use only Khmer characters. Never write Thai, Lao, Chinese or any other script.\n")


def _ask_ids(prompt: str, first=None):
    from google.genai import types
    resp = _generate(_client(), [prompt], types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=_ID_TEXT_SCHEMA), first=first)
    return {int(r["id"]): r["text"].strip() for r in json.loads(resp.text)}


def _batches(n: int, size: int):
    return [range(b, min(n, b + size)) for b in range(0, n, size)]


def repair_transcript(segments, notes: str = ""):
    """Fix speech-recognition mistakes before translating. Each 30-second piece was heard on its own, so a
    word that sounds like another (for Chinese: 反体 for 废体, 和干 for 何干) is often written wrongly and then
    translated wrongly. Here the model reads the whole transcript with its neighbouring lines, the story notes and
    the glossary, and corrects only clear mistakes. The text first heard is kept in s["heard"].
    Batches run in parallel. Returns the ids that were corrected."""
    if MOCK or not segments or not REPAIR:
        return []
    import difflib
    from concurrent.futures import ThreadPoolExecutor
    from google.genai import types
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "original": {"type": "STRING"}, "english": {"type": "STRING"}},
        "required": ["id", "original", "english"]}}
    changed = []

    def do(batch):
        items = [{"id": i, "original": segments[i]["original"], "english": segments[i].get("english", "")}
                 for i in batch]
        before = [{"original": segments[j]["original"]} for j in range(max(0, batch[0] - 4), batch[0])]
        after = [{"original": segments[j]["original"]}
                 for j in range(batch[-1] + 1, min(len(segments), batch[-1] + 4))]
        prompt = (
            "You are a proofreader of speech-recognition output for a video (it may be a fantasy or cultivation "
            "story). The text was recognised from audio in short separate pieces, so words that SOUND ALIKE are "
            "sometimes written wrongly (for Chinese: the wrong character with the same pinyin, e.g. 反体 instead "
            "of 废体, 和干 instead of 何干). Find lines that make no sense or do not fit the story, and correct "
            "ONLY clear recognition mistakes, using the lines around them, the story notes and the genre terms. "
            "Do not rewrite style, do not add or remove ideas, and leave correct lines exactly as they are. "
            "Return ONLY the lines you changed, each with the corrected 'original' (same language as the input) "
            "and a corrected, accurate 'english' meaning. Return [] if nothing needs fixing.\n"
            f"Story notes (may be empty): {notes.strip() or '(none)'}\n"
            + term_hints([x["original"] for x in items])
            + "Lines before (context only): " + json.dumps(before, ensure_ascii=False) + "\n"
            + "Lines after (context only): " + json.dumps(after, ensure_ascii=False) + "\n"
            + "Lines to check: " + json.dumps(items, ensure_ascii=False) + "\n"
            "Return JSON only: a list of {id, original, english}.")
        resp = _generate(_client(), [prompt], types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema), first=TRANSLATE_MODEL or None)
        for r in json.loads(resp.text):
            i, new = int(r["id"]), (r.get("original") or "").strip()
            old = segments[i]["original"] if i in batch else ""
            # only small corrections are accepted: a big rewrite means the model changed the meaning
            if old and new and new != old and difflib.SequenceMatcher(None, old, new).ratio() >= 0.6:
                segments[i].setdefault("heard", old)
                segments[i]["original"] = new
                if (r.get("english") or "").strip():
                    segments[i]["english"] = r["english"].strip()
                changed.append(i)

    with ThreadPoolExecutor(max_workers=TRANSLATE_WORKERS) as ex:
        list(ex.map(do, _batches(len(segments), 40)))
    return sorted(changed)


def english_pass(segments, notes: str = ""):
    """Fills in the English meaning of lines that do not have it yet (a fresh transcription already has it;
    this runs after "Translate again", which clears it so new story notes are used). Batches run in parallel."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [i for i, s in enumerate(segments) if not s.get("english")]
    if not todo:
        return

    def do(batch):
        items = [{"id": i, "speaker": segments[i]["speaker"], "original": segments[i]["original"]} for i in batch]
        near = range(max(0, batch[0] - 4), batch[0])
        before = [{"original": segments[j]["original"]} for j in near]
        prompt = ("You are an expert translator. Translate each line of this transcript into clear, natural, "
                  "ACCURATE English. Keep the full meaning, who does what to whom, titles, numbers and tone; "
                  "never summarise or invent. The transcript comes from speech recognition, so fix obvious "
                  "mistakes using the surrounding lines and the notes. Translate idioms and set phrases by "
                  "their meaning. Write personal names consistently (pinyin for Chinese names). "
                  f"Story notes (may be empty): {notes.strip() or '(none)'}\n"
                  + term_hints([x["original"] for x in items]) +
                  "Earlier lines, for context only: " + json.dumps(before, ensure_ascii=False) + "\n"
                  "Lines: " + json.dumps(items, ensure_ascii=False) + "\n"
                  "Return JSON only: a list of {id, text}.")
        for i, text in _ask_ids(prompt, first=TRANSLATE_MODEL or None).items():
            if i in batch and text:
                segments[i]["english"] = text

    batches = [b for b in _batches(len(segments), 40) if any(i in todo for i in b)]
    with ThreadPoolExecutor(max_workers=TRANSLATE_WORKERS) as ex:
        list(ex.map(do, batches))


def build_glossary(segments, notes: str = ""):
    """One request that decides, once for the whole video, how every name and term is written in Khmer.
    Translation batches run in parallel, so without this the same name could be spelled differently."""
    from google.genai import types
    text = "\n".join(f"{s.get('english') or s['original']}" for s in segments)[:20000]
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "english": {"type": "STRING"}, "khmer": {"type": "STRING"}}, "required": ["english", "khmer"]}}
    prompt = ("List the personal names, place names, organisations, brands, titles and recurring special terms "
              "in this transcript (at most 60). For each give 'english' (as written in the transcript) and "
              "'khmer': how it is best written in Khmer script and said aloud by a Khmer speaker "
              "(transliterate names by sound; use the usual Khmer word for titles and terms, e.g. a captain, "
              "a sect). Use the story notes when they say how a name should be handled. "
              f"Story notes (may be empty): {(notes or '').strip() or '(none)'}\n"
              "Return JSON only: a list of {english, khmer}.\nTranscript:\n" + text)
    try:
        resp = _generate(_client(), [prompt], types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema), first=TRANSLATE_MODEL or None)
        found = [g for g in json.loads(resp.text) if g.get("english") and g.get("khmer")
                 and not foreign_script(g["khmer"], "Khmer")]
        # your own fixed Khmer wordings from glossary.json come first and win over Gemini's suggestions
        spoken = "\n".join(s["original"] for s in segments).lower()
        fixed = [{"english": e["english"], "khmer": e["khmer"]} for e in _load_terms()
                 if e.get("khmer") and any(t.lower() in spoken for t in e["terms"])]
        return fixed + found
    except Exception:  # noqa - the translation still works without a glossary
        import traceback
        traceback.print_exc()
        return []


def refine_translation(segments, lang: str, notes: str = ""):
    """Translate the whole transcript into Khmer as text, with context.

    Gemini listens to the audio only to transcribe it and give the English meaning (it is strongest there).
    This one dedicated pass then writes the Khmer from the verified English plus the original, seeing the
    lines before and after each batch, a Khmer style guide, a shared name glossary, the story notes and the
    time each line has. Batches run in parallel. A line that fails keeps whatever text it had.
    """
    if MOCK or not segments:
        return segments
    from concurrent.futures import ThreadPoolExecutor
    try:
        repair_transcript(segments, notes)
    except Exception:  # noqa - optional step: translate the text as it was heard
        import traceback
        traceback.print_exc()
    try:
        english_pass(segments, notes)
    except Exception:  # noqa - without English it still translates from the original
        import traceback
        traceback.print_exc()
    glossary = build_glossary(segments, notes)

    def do(batch):
        items = [{"id": i, "speaker": segments[i]["speaker"],
                  "seconds": round(segments[i]["end"] - segments[i]["start"], 1),
                  "original": segments[i]["original"], "english": segments[i].get("english", "")}
                 for i in batch]
        before = [{"english": segments[j].get("english", "")} for j in range(max(0, batch[0] - 4), batch[0])]
        after = [{"english": segments[j].get("english", "")}
                 for j in range(batch[-1] + 1, min(len(segments), batch[-1] + 3))]
        prompt = (
            f"You are an expert English-to-{lang} dubbing translator. Translate every line of this transcript into "
            f"natural, spoken {lang}{SCRIPT_NOTE.get(lang, '')}.\n"
            "- 'english' is a verified, accurate meaning of the line: express THAT meaning. Use 'original' only to "
            "check names, tone and who is speaking.\n"
            "- Be FAITHFUL: keep the full meaning, who does what to whom, titles, numbers and tone. "
            "Do not summarise, soften, generalise or invent anything. Do not shorten for timing: a later step "
            "speeds up or trims lines that are too long. Only when a line is far too long for its 'seconds' "
            "(about 4 Khmer syllables per second is comfortable), choose more compact wording.\n"
            "- Short exclamations, insults and replies stay short and keep their force.\n"
            "- Each line is part of one story: keep the same names, titles and terms in every line and use the "
            "lines before and after to resolve what 'he', 'it' or 'that' refers to.\n"
            + KHMER_STYLE +
            "- Glossary (always use these Khmer spellings): " + json.dumps(glossary, ensure_ascii=False) + "\n"
            f"- Story notes from the user (may be empty): {notes.strip() or '(none)'}\n"
            + term_hints([x["original"] for x in items]) +
            "  (When a term has a Khmer wording above, use it exactly. When it has none, express its English "
            "meaning in natural Khmer; keep its force, e.g. an exclamation stays an exclamation.)\n"
            "- Lines before this batch (context only, do not return): " + json.dumps(before, ensure_ascii=False) + "\n"
            "- Lines after this batch (context only, do not return): " + json.dumps(after, ensure_ascii=False) + "\n"
            "Lines to translate: " + json.dumps(items, ensure_ascii=False) + "\n"
            "Return JSON only: a list of {id, text} with one entry per line, using the same ids.")
        got = _ask_ids(prompt, first=TRANSLATE_MODEL or None)
        for i in batch:
            if got.get(i):
                segments[i]["translated"] = got[i]

    with ThreadPoolExecutor(max_workers=TRANSLATE_WORKERS) as ex:
        list(ex.map(do, _batches(len(segments), 30)))
    return segments


def verify_translation(segments, lang: str):
    """Review pass: a strict bilingual reviewer compares every Khmer line with the original speech text and
    its English meaning, and rewrites the lines that lost, changed or invented meaning (for example an idiom
    that was misread) or that sound unnatural. Batches run in parallel. Returns the ids it corrected."""
    if MOCK or not segments or not VERIFY:
        return []
    from concurrent.futures import ThreadPoolExecutor
    from google.genai import types
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "ok": {"type": "BOOLEAN"}, "text": {"type": "STRING"}},
        "required": ["id", "ok"]}}
    changed = []

    def do(batch):
        items = [{"id": i, "original": segments[i]["original"], "english": segments[i].get("english", ""),
                  "translation": segments[i]["translated"]} for i in batch]
        prompt = (f"You are a strict native {lang} reviewer of {lang} dubbing. For each line compare "
                  "'translation' with 'original' (the spoken line) and 'english' (its meaning). Set ok=true when "
                  "the translation keeps the full meaning (who does what to whom, names, titles, numbers, tone) "
                  f"AND is natural spoken {lang} that a native listener would accept. "
                  "Set ok=false when meaning is wrong, missing or invented, an idiom or title was misread, "
                  f"the wording is clumsy or word-for-word, or it contains digits, Latin letters or another script; "
                  f"then give a corrected line in 'text'. Corrected lines must be natural spoken {lang}"
                  f"{SCRIPT_NOTE.get(lang, '')}, only in that language, numbers written as words, with no "
                  "brackets or notes, and not longer than the line they replace unless meaning requires it. "
                  "For ok=true leave 'text' empty. Return JSON only: a list of {id, ok, text}.\n"
                  + term_hints([x["original"] for x in items])
                  + "A translation that misses the meaning of one of these genre terms is wrong (ok=false).\n"
                  + json.dumps(items, ensure_ascii=False))
        resp = _generate(_client(), [prompt], types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema), first=TRANSLATE_MODEL or None)
        for r in json.loads(resp.text):
            i, text = int(r["id"]), (r.get("text") or "").strip()
            if (i in batch and r.get("ok") is False and text and text != segments[i]["translated"]
                    and not bad_translation(text, lang)):
                segments[i]["translated"] = text
                changed.append(i)

    with ThreadPoolExecutor(max_workers=TRANSLATE_WORKERS) as ex:
        list(ex.map(do, _batches(len(segments), 30)))
    return sorted(changed)


# Writing systems, to catch translations written in the wrong language (Gemini sometimes answers a
# short Khmer line in Thai, and the Khmer voice cannot read Thai). Latin letters and digits are flagged too.
SCRIPT_RANGES = {"Khmer": [(0x1780, 0x17FF), (0x19E0, 0x19FF)]}
SCRIPT_NOTE = {"Khmer": " using the Khmer script (ខ្មែរ)"}


_ALL_SCRIPTS = {  # every writing system we can recognise (Latin is ignored: names may be written in it)
    "khmer": [(0x1780, 0x17FF), (0x19E0, 0x19FF)], "thai": [(0x0E00, 0x0E7F)], "lao": [(0x0E80, 0x0EFF)],
    "myanmar": [(0x1000, 0x109F)], "han": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
    "kana": [(0x3040, 0x30FF)], "hangul": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)],
    "devanagari": [(0x0900, 0x097F)], "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "cyrillic": [(0x0400, 0x04FF)],
    # The Khmer voice cannot read these, so a Khmer line must not contain them (names and numbers are
    # written in Khmer words/letters instead).
    "latin": [(0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F)], "digits": [(0x30, 0x39), (0xFF10, 0xFF19)],
}
_TARGET_SCRIPTS = {"Khmer": {"khmer"}}
_NOTE_MARKS = set("()[]{}（）［］【】「」『』<>")


def _script_of(code: int):
    for name, ranges in _ALL_SCRIPTS.items():
        if any(a <= code <= b for a, b in ranges):
            return name
    return None


def wrong_language(text: str, lang: str) -> bool:
    """True if the text is mostly written in a different writing system than `lang` uses."""
    ranges = SCRIPT_RANGES.get(lang)
    if not ranges:
        return False
    letters = [ord(c) for c in text if unicodedata.category(c)[0] in "LM"]  # letters and vowel signs
    if not letters:
        return False
    inside = sum(any(a <= o <= b for a, b in ranges) for o in letters)
    return inside / len(letters) < 0.6


def bad_translation(text: str, lang: str) -> bool:
    """True if a line should not be voiced as it is: wrong language, characters of another writing
    system left in it (e.g. Chinese inside Khmer), or an explanation in brackets."""
    if wrong_language(text, lang):
        return True
    if lang in SCRIPT_RANGES:
        allowed = _TARGET_SCRIPTS.get(lang, set())
        for c in text:
            script = _script_of(ord(c))
            if script and script not in allowed:
                return True
    return any(c in _NOTE_MARKS for c in text)


def foreign_script(text: str, lang: str) -> bool:
    """True if even one character belongs to another writing system (e.g. one Thai word in a Khmer line)."""
    allowed = _TARGET_SCRIPTS.get(lang)
    if not allowed:
        return False
    return any(s and s not in allowed for s in (_script_of(ord(c)) for c in text))


def _add_english(items):
    """Adds the English meaning of each line, a safer bridge when a direct translation keeps going wrong."""
    from google.genai import types
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
    prompt = ("Give the plain English meaning of each line. Return JSON only: a list of {id, text}.\n"
              + json.dumps(items, ensure_ascii=False))
    resp = _generate(_client(), [prompt], types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=schema))
    meaning = {int(r["id"]): r["text"] for r in json.loads(resp.text)}
    for item in items:
        item["english"] = meaning.get(item["id"], "")


def ensure_language(segments, lang: str, ids, rounds: int = 3):
    """Translate again, from the original speech text, every listed line that is in the wrong language.
    Changes the segments in place. Returns the ids that are still wrong after all rounds."""
    from google.genai import types
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
    todo = list(ids)
    for attempt in range(rounds):
        if not todo:
            break
        items = [{"id": i, "original": segments[i]["original"],
                  **({"english": segments[i]["english"]} if segments[i].get("english") else {})} for i in todo]
        if attempt > 0 and not all("english" in x for x in items):  # still wrong: go through the English meaning
            _add_english(items)
        prompt = (f"Translate these dubbing lines into {lang}{SCRIPT_NOTE.get(lang, '')}. Write ONLY in {lang}; "
                  "never use any other language, not even a similar-looking one. 'original' is the spoken line; "
                  "'english', when present, is its meaning. Express idioms and set phrases by their meaning in "
                  "natural spoken words. Never leave original characters and never use brackets or notes. "
                  "Same meaning and tone (short insults stay short insults). "
                  "Return JSON only: a list of {id, text}.\n" + json.dumps(items, ensure_ascii=False))
        # every new attempt asks another model first: one that keeps mixing languages is not asked twice
        models = list(dict.fromkeys([TEXT_MODEL] + FALLBACK_MODELS))
        resp = _generate(_client(), [prompt], types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema), first=models[attempt % len(models)])
        got = {int(r["id"]): r["text"].strip() for r in json.loads(resp.text)}
        for i in todo:
            if got.get(i) and not (foreign_script(got[i], lang) and not foreign_script(segments[i]["translated"], lang)):
                segments[i]["translated"] = got[i]
        todo = [i for i in todo if bad_translation(segments[i]["translated"], lang)]
    if any(foreign_script(segments[i]["translated"], lang) for i in todo):
        _replace_foreign_words(segments, lang, [i for i in todo if foreign_script(segments[i]["translated"], lang)])
        todo = [i for i in todo if bad_translation(segments[i]["translated"], lang)]
    return todo


def _foreign_runs(text: str, lang: str):
    """The pieces of a line that are written in another writing system."""
    allowed, runs, current = _TARGET_SCRIPTS.get(lang, set()), [], ""
    for c in text:
        script = _script_of(ord(c))
        if script and script not in allowed:
            current += c
        elif current:
            runs.append(current)
            current = ""
    return runs + [current] if current else runs


def _replace_foreign_words(segments, lang: str, ids):
    """Last repair: translate only the foreign words and put them back into the line."""
    from google.genai import types
    schema = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "text": {"type": "STRING"}}, "required": ["id", "text"]}}
    items, where = [], []
    for i in ids:
        for word in _foreign_runs(segments[i]["translated"], lang):
            items.append({"id": len(where), "word": word, "inside_line": segments[i]["translated"],
                          "line_meaning": segments[i]["original"]})
            where.append((i, word))
    prompt = (f"Each 'word' does not belong in a {lang} sentence. Give only the {lang} word or phrase"
              f"{SCRIPT_NOTE.get(lang, '')} that should replace it inside 'inside_line'. "
              "Return JSON only: a list of {id, text}.\n" + json.dumps(items, ensure_ascii=False))
    resp = _generate(_client(), [prompt], types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=schema))
    for r in json.loads(resp.text):
        n, new = int(r["id"]), r["text"].strip()
        if 0 <= n < len(where) and new and not foreign_script(new, lang):
            i, word = where[n]
            segments[i]["translated"] = segments[i]["translated"].replace(word, new, 1)


# ---------- Step 3: text to speech ----------
# --- Provider A: Edge voices (free, via the edge-tts package) ---
EDGE_TIMEOUT = float(os.environ.get("EDGE_TIMEOUT", "25"))  # a silent request is abandoned after this
EDGE_TRIES = 5
last_tts_error = [""]  # the latest voice error, shown on the page so a failure is never a mystery


class _Gate:
    """Limits parallel voice requests. Slows to one at a time after a failure, speeds up again
    after a run of successes."""

    def __init__(self, most):
        self.most = self.limit = most
        self.active = self.streak = 0
        self.last = self.pause_until = 0.0
        self.cond = threading.Condition()

    def __enter__(self):
        with self.cond:
            while True:
                now = time.time()
                wait = max(self.pause_until - now, self.last + EDGE_GAP - now)
                if self.active < self.limit and wait <= 0:
                    break
                self.cond.wait(min(wait, 1.0) if wait > 0 else 1.0)
            self.active += 1
            self.last = time.time()

    def __exit__(self, kind, error, tb):
        with self.cond:
            self.active -= 1
            if kind is None:
                self.streak += 1
                if self.streak >= 3 and self.limit < self.most:  # speed up again after just 3 good lines
                    self.limit, self.streak = self.limit + 1, 0
            else:
                # A refused line is usually about that one text, not about load. Slow down gently (half, but never
                # below 2 workers): dropping to 1 made the rest of the video almost serial.
                self.limit, self.streak = max(min(2, self.most), self.limit // 2), 0
                self.pause_until = time.time() + 0.5
            self.cond.notify_all()


_edge_gate = _Gate(TTS_WORKERS)


def _edge_voice(voice: str, lang: str) -> str:
    """The Edge voice id for the chosen voice. Always the same one, so the dub never changes voice."""
    entries = EDGE_VOICES.get(lang) or EDGE_VOICES["Khmer"]
    chosen = next((vid for label, vid in entries if label == voice), None)
    if chosen is None:  # old/unknown name (e.g. "Kore"): pick by gender
        want = "(Male" if voice in LEGACY_MALE else "(Female"
        chosen = next((vid for label, vid in entries if want in label), entries[0][1])
    return chosen


def _tts_edge_once(text: str, voice: str, lang: str, out_wav: Path):
    """Edge TTS -> 24kHz mono wav, retrying with the same voice."""
    import edge_tts
    tmp = out_wav.with_suffix(".mp3")
    last_err = None

    async def go(name):
        await asyncio.wait_for(edge_tts.Communicate(text, name).save(str(tmp)), EDGE_TIMEOUT)

    name = _edge_voice(voice, lang)
    for attempt in range(1, EDGE_TRIES + 1):
        tmp.unlink(missing_ok=True)
        try:
            with _edge_gate:
                asyncio.run(go(name))
                if not tmp.exists() or tmp.stat().st_size == 0:
                    raise RuntimeError("empty audio")
            last_err = None
            break
        except Exception as e:  # noqa
            last_err = e
            if attempt >= 2 and "ConnectionClosedBeforeAudio" in type(e).__name__:
                break  # the voice refuses this exact text: waiting longer will not change that
            if attempt < EDGE_TRIES:
                time.sleep(0.7 * attempt)  # a dropped connection usually works again straight away
    if last_err is not None:
        tmp.unlink(missing_ok=True)
        last_tts_error[0] = f"{type(last_err).__name__}: {str(last_err)[:300]}"
        print(f"[edge-tts] failed on {text[:50]!r}: {last_tts_error[0][:110]}")
        raise RuntimeError(f"Edge TTS failed after retries: {type(last_err).__name__} {last_err}")
    run(["ffmpeg", "-y", "-i", str(tmp), "-ar", str(TTS_RATE), "-ac", "1", str(out_wav)])
    tmp.unlink(missing_ok=True)


def _respell(text: str) -> str:
    """Spellings the Edge Khmer voice cannot read (it closes the connection, e.g. on ព្រះពុទ្ធ), written the way
    they are pronounced. Only used for the voice: the subtitles and your text keep the normal spelling."""
    return text.replace("ទ្ធ", "ត")


def _clauses(text: str):
    import re
    return [p for p in re.split(r"(?<=[។?!])\s*|\s+", text) if any(c.isalnum() for c in p)]


def _join_wavs(paths, out_wav: Path, gap: float = 0.12):
    pcm = b""
    for p in paths:
        with wave.open(str(p), "rb") as w:
            pcm += w.readframes(w.getnframes()) + bytes(int(TTS_RATE * gap) * 2)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TTS_RATE)
        w.writeframes(pcm)


def _tts_edge(text: str, voice: str, lang: str, out_wav: Path):
    """Edge TTS with fallbacks for text the service refuses: first the pronounced spelling, then the line
    voiced clause by clause (each clause also tried with the pronounced spelling)."""
    try:
        return _tts_edge_once(text, voice, lang, out_wav)
    except Exception as first:  # noqa
        alt = _respell(text)
        if alt != text:
            try:
                return _tts_edge_once(alt, voice, lang, out_wav)
            except Exception:  # noqa
                pass
        parts = _clauses(text)
        if len(parts) < 2:
            raise first
        pieces = []
        try:
            for n, part in enumerate(parts):
                piece = out_wav.with_name(f"{out_wav.stem}_part{n}.wav")
                pieces.append(piece)
                try:
                    _tts_edge_once(part, voice, lang, piece)
                except Exception:  # noqa
                    _tts_edge_once(_respell(part), voice, lang, piece)
            _join_wavs(pieces, out_wav)
        except Exception:  # noqa
            raise first
        finally:
            for piece in pieces:
                piece.unlink(missing_ok=True)


# --- Provider B: gTTS (free Google Translate voice; one voice per language) ---
def _tts_gtts(text: str, lang: str, out_wav: Path):
    from gtts import gTTS
    tmp = out_wav.with_suffix(".mp3")
    gTTS(text=text, lang=GTTS_LANG.get(lang, "en")).save(str(tmp))
    run(["ffmpeg", "-y", "-i", str(tmp), "-ar", str(TTS_RATE), "-ac", "1", str(out_wav)])
    tmp.unlink(missing_ok=True)


# --- Provider C: Gemini TTS via REST (free tier is tiny; billing recommended) ---
_gem_lock = threading.Lock()
_gem_last = [0.0]


def _tts_rest(text: str, voice: str) -> bytes:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY (free key at aistudio.google.com)")
    if voice not in GEMINI_VOICES:
        voice = "Kore"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{TTS_MODEL}:generateContent"
    body = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    with _gem_lock:
        wait = GEMINI_TTS_INTERVAL - (time.time() - _gem_last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{e.code} {e.read().decode()[:500]}")
        finally:
            _gem_last[0] = time.time()
    return base64.b64decode(data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])


def tts_segment(text: str, voice: str, out_wav: Path, lang: str = "Khmer"):
    """Write a 24kHz mono wav with the spoken text. Every voiced sentence is cached, so the same
    text with the same voice is never requested twice."""
    if MOCK:
        return _speak(text, voice, out_wav, lang)
    key = hashlib.sha256(f"{TTS_PROVIDER}|{voice}|{lang}|{text}".encode("utf-8")).hexdigest()
    cache = out_wav.parent.parent / "_voice_cache"
    cache.mkdir(exist_ok=True)
    hit = cache / f"{key}.wav"
    if hit.exists():
        shutil.copyfile(hit, out_wav)
        return
    _speak(text, voice, out_wav, lang)
    part = cache / f"{key}.{threading.get_ident()}.part"
    shutil.copyfile(out_wav, part)
    os.replace(part, hit)


def _speak(text: str, voice: str, out_wav: Path, lang: str):
    engine = "edge" if TTS_PROVIDER == "auto" else TTS_PROVIDER  # "auto" never switches voice
    if not MOCK and not any(c.isalnum() for c in text):  # nothing to say: Edge would fail
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(TTS_RATE)
            w.writeframes(bytes(TTS_RATE // 5))
        return
    if MOCK:
        n = int(TTS_RATE * min(6.0, 0.4 + 0.07 * len(text)))
        freq = 220 + (hash(voice) % 200)
        pcm = b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * freq * i / TTS_RATE)))
                       for i in range(n))
    elif engine == "edge":
        _tts_edge(text, voice, lang, out_wav)
        return
    elif engine == "gtts":
        _tts_gtts(text, lang, out_wav)
        return
    else:  # gemini
        pcm = _with_retry(lambda: _tts_rest(text, voice))
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TTS_RATE)
        w.writeframes(pcm)


def fit_to_slot(wav_in: Path, wav_out: Path, slot: float, max_speedup=1.5):
    """Speed up speech that is longer than its slot (never slow down)."""
    d = duration(wav_in)
    ratio = d / slot if slot > 0 else 1.0
    if ratio <= 1.02:
        wav_out.write_bytes(wav_in.read_bytes())
        return d
    ratio = min(ratio, max_speedup)
    run(["ffmpeg", "-y", "-i", str(wav_in), "-filter:a", f"atempo={ratio:.3f}", str(wav_out)])
    return d / ratio


def schedule(segments, work: Path):
    """Fit each line into the time before the next one, and never let two lines play together.
    Sets s["play_at"], used by both the preview and the downloaded video.

    The timing is plain arithmetic. The ffmpeg speed-ups run in parallel, and a line whose speed-up file is
    already up to date (same speed, newer than its voice file) is not made again."""
    from concurrent.futures import ThreadPoolExecutor
    free_at, jobs = 0.0, []
    for i, s in enumerate(segments):
        raw, fit = work / f"seg_{i}.wav", work / f"seg_{i}_fit.wav"
        if not raw.exists():
            continue
        play_at = max(s["start"], free_at)
        until = segments[i + 1]["start"] if i + 1 < len(segments) else s["end"] + 1.0
        slot = max(until - play_at - 0.05, (s["end"] - s["start"]) * 0.7, 0.3)
        spoken = duration(raw)
        ratio = spoken / slot if slot > 0 else 1.0
        speed = 1.0 if ratio <= 1.02 else min(ratio, 1.6)
        s["play_at"] = round(play_at, 3)
        free_at = play_at + spoken / speed + 0.05
        jobs.append((raw, fit, round(speed, 3), s))

    def make(job):
        raw, fit, speed, s = job
        if fit.exists() and s.get("fit_speed") == speed and fit.stat().st_mtime >= raw.stat().st_mtime:
            return
        if speed == 1.0:
            shutil.copyfile(raw, fit)
        else:
            run(["ffmpeg", "-y", "-i", str(raw), "-filter:a", f"atempo={speed:.3f}", str(fit)])
        s["fit_speed"] = speed

    with ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 4))) as ex:
        list(ex.map(make, jobs))


# ---------- Your own subtitles (.srt / .vtt) instead of Gemini ----------
def parse_subtitles(raw: bytes, require_khmer: bool = True):
    """Read an .srt or .vtt file into timed lines for dubbing. No Gemini request is needed: the text is yours.
    Returns [{start, end, speaker, original, english, translated}, ...] sorted by time.
    Raises ValueError with a message for the user when the file cannot be used."""
    import html
    import re
    text = None
    for enc in ("utf-8-sig", "utf-16"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            pass
    if text is None:
        raise ValueError("The subtitle file is not saved as UTF-8 text. Open it in Notepad and Save As > Encoding: UTF-8.")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    stamp = r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
    time_line = re.compile(stamp + r"\s*-->\s*" + stamp)

    def seconds(h, m, s, ms):
        return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000

    lines = []
    for block in re.split(r"\n\s*\n", text.strip()):
        rows = block.split("\n")
        at = next((n for n, row in enumerate(rows) if "-->" in row), None)
        if at is None:
            continue  # the WEBVTT header, notes, or a stray number
        found = time_line.search(rows[at])
        if not found:
            continue
        g = found.groups()
        start, end = seconds(*g[:4]), seconds(*g[4:])
        parts = []
        for row in rows[at + 1:]:
            row = html.unescape(re.sub(r"<[^>]+>|\{\\[^}]*\}", "", row))  # <i>, <font>, {\an8}
            row = re.sub(r"^\s*[-–—]\s+", "", row).strip()  # dialogue dashes
            if row:
                parts.append(row)
        said = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if said:
            lines.append({"start": round(start, 3), "end": round(max(end, start + 0.3), 3), "speaker": "Speaker 1",
                          "original": "", "english": "", "translated": said})
    if not lines:
        raise ValueError("No subtitle lines were found. Use an .srt file (lines with times like 00:00:01,000 --> 00:00:03,500).")
    lines.sort(key=lambda s: s["start"])
    if require_khmer:
        khmer = sum(1 for s in lines if any("ក" <= c <= "៿" for c in s["translated"]))
        if khmer < len(lines) * 0.5:
            raise ValueError(f"Only {khmer} of {len(lines)} subtitle lines contain Khmer. "
                             "Please choose the Khmer subtitle file.")
    return lines


# ---------- Check your subtitle times against the real speech in the video ----------
def speech_regions(audio: Path, work: Path):
    """Find when someone is speaking, without Gemini: [(start, end), ...] in seconds. Works on the video's own sound,
    so it is most exact on the speech-only track (vocals.wav) and still usable on the normal mixed audio."""
    import numpy as np
    tmp = work / "_vad.wav"
    run(["ffmpeg", "-y", "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(tmp)])
    try:
        with wave.open(str(tmp), "rb") as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    finally:
        tmp.unlink(missing_ok=True)
    hop = 320  # 20 ms
    n = len(x) // hop
    if n < 10:
        return []
    db = 20 * np.log10(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-7)
    floor, peak = np.percentile(db, 10), np.percentile(db, 98)
    if peak - floor < 12:  # nearly flat: no clear speech to follow
        return []
    on = db > max(floor + 0.35 * (peak - floor), peak - 30)
    k = np.ones(5) / 5  # smooth out single noisy frames
    on = np.convolve(on.astype(float), k, mode="same") > 0.5
    regions, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            regions.append([start * 0.02, i * 0.02])
            start = None
    if start is not None:
        regions.append([start * 0.02, n * 0.02])
    merged = []
    for r in regions:  # a pause shorter than 0.3 s is still the same sentence
        if merged and r[0] - merged[-1][1] < 0.3:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if b - a >= 0.15]


def sync_times(segments, regions, total: float, apply: bool = True):
    """Compare the subtitle times with the real speech and fix them. Only the TIMES change, never your Khmer text.
    1) find one shift (and a frame-rate stretch such as 25 vs 23.976) that makes the subtitles cover the speech best,
    2) snap each line's start and end to the nearest real start/end of speech (within 1.2 s).
    Returns a report dict: before / after match (%), shift, stretch, snapped lines, checked (False if the video had no clear speech)."""
    import numpy as np
    res = 0.05
    size = int(total / res) + 400
    spoken = sum(b - a for a, b in regions)
    if not regions or spoken < 1.0:
        return {"checked": False}

    def mask(iv):
        m = np.zeros(size, dtype=np.float32)
        for a, b in iv:
            m[max(0, int(a / res)):max(0, min(size, int(b / res) + 1))] = 1.0
        return m

    video = mask(regions)
    base = [(s["start"], s["end"]) for s in segments]
    active = sum(b - a for a, b in base) or 1.0

    def match(iv):
        return float((mask(iv) * video).sum() * res / active)

    before = match(base)
    best = (before, 0.0, 1.0)
    fft = np.fft.rfft(video, size * 2)
    for scale in (1.0, 25 / 23.976, 23.976 / 25, 30 / 29.97, 29.97 / 30, 25 / 24, 24 / 25):
        m = mask([(a * scale, b * scale) for a, b in base])
        corr = np.fft.irfft(np.conj(np.fft.rfft(m, size * 2)) * fft, size * 2)  # corr[k]: video shifted by k
        lo, hi = int(-20 / res), int(20 / res)
        idx = np.arange(lo, hi + 1)
        k = int(np.argmax(corr[idx % (size * 2)]))
        shift = idx[k] * res
        score = float(corr[idx[k] % (size * 2)]) * res / active
        if score > best[0] + 0.02:
            best = (score, shift, scale)
    # a change must be clearly better than leaving the times alone, otherwise keep them
    if best[0] < before + 0.08:
        best = (before, 0.0, 1.0)
    _, shift, scale = best
    # how sure are we that this subtitle file belongs to this video? Two simple signs:
    # sharp = how much better the best shift is than a typical shift (a right file has one clear best fit);
    # hits  = how many line starts land on a real start of speech (a wrong file hits only by chance, about 30%).
    m = mask([(a * scale, b * scale) for a, b in base])
    corr = np.fft.irfft(np.conj(np.fft.rfft(m, size * 2)) * fft, size * 2)
    idx = np.arange(int(-60 / res), int(60 / res) + 1)
    around = corr[idx % (size * 2)] * res / active
    med = float(np.median(around))
    sharp = max(0.0, (best[0] - med) / max(1e-6, 1 - med))
    first = [a for a, _ in regions]
    hits = sum(1 for a, _ in base if min(abs(t - (a * scale + shift)) for t in first) <= 0.7) / len(base)
    verdict = "wrong" if (hits < 0.5 and sharp < 0.45) else ("doubtful" if (hits < 0.65 or sharp < 0.5) else "ok")
    if not apply:
        return {"checked": True, "verdict": verdict, "hits": round(hits * 100), "sharp": round(sharp, 2),
                "before": min(100, round(before * 100)), "shift": round(float(shift), 2)}
    for s in segments:
        s["start"] = round(max(0.0, s["start"] * scale + shift), 3)
        s["end"] = round(max(s["start"] + 0.3, s["end"] * scale + shift), 3)
    starts, ends = [a for a, _ in regions], [b for _, b in regions]
    snapped, last = 0, -1.0
    for s in segments:
        near = [t for t in starts if abs(t - s["start"]) <= 1.2]
        new_start = min(near, key=lambda t: abs(t - s["start"])) if near else s["start"]
        new_start = max(new_start, last + 0.05)
        near_e = [t for t in ends if abs(t - s["end"]) <= 1.2 and t > new_start + 0.3]
        new_end = min(near_e, key=lambda t: abs(t - s["end"])) if near_e else max(s["end"], new_start + 0.3)
        if abs(new_start - s["start"]) > 0.02:
            snapped += 1
        s["start"], s["end"] = round(new_start, 3), round(min(new_end, total), 3)
        last = s["start"]
    after = match([(s["start"], s["end"]) for s in segments])
    return {"checked": True, "before": min(100, round(before * 100)), "after": min(100, round(after * 100)),
            "shift": round(float(shift), 2), "stretch": round(float(scale), 4), "snapped": snapped,
            "verdict": verdict, "hits": round(hits * 100), "sharp": round(sharp, 2)}


# ---------- Step 4: mix + mux ----------
def has_audio(path) -> bool:
    return bool(run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                     "stream=index", "-of", "csv=p=0", str(path)]).strip())


def build_dub_track(clips, length: float, out: Path):
    """Put every dubbed line at its exact start time on one silent track (like the preview).
    numpy does the mixing: a per-sample Python loop took many seconds per video."""
    import numpy as np
    track = np.zeros(int(length * TTS_RATE), dtype=np.int32)
    for s, p in clips:
        with wave.open(str(p), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (TTS_RATE, 1, 2):
                raise RuntimeError(f"{p.name}: expected 24kHz 16-bit mono wav")
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int32)
        first = int(max(0.0, s.get("play_at", s["start"])) * TTS_RATE)
        if first + len(pcm) > len(track):
            track = np.concatenate([track, np.zeros(first + len(pcm) - len(track), dtype=np.int32)])
        track[first:first + len(pcm)] += pcm
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TTS_RATE)
        w.writeframes(np.clip(track, -32768, 32767).astype("<i2").tobytes())


def render(video: Path, segments, work: Path, out: Path, bg_volume=0.0):
    """Build the dubbed audio and mux it into the video.

    bg_volume=0 gives the same sound as the preview: dubbed lines only.
    Above 0, the background is added: work/background.wav (vocals removed) if it exists,
    otherwise the original audio, which still contains the original speech.
    If the audio / dubbing is longer than the video track, the last video frame is held
    so nothing gets cut off (this re-encodes the video; otherwise it is copied untouched).
    """
    clips = [(s, work / f"seg_{i}_fit.wav") for i, s in enumerate(segments)
             if (work / f"seg_{i}_fit.wav").exists()]
    bg_file = work / "background.wav"
    use_bg = bg_file.exists()

    v_dur = stream_duration(video, "v:0") or duration(video)
    a_dur = duration(bg_file) if use_bg else (stream_duration(video, "a:0") or v_dur)
    last_end = max((s.get("play_at", s["start"]) + duration(p) for s, p in clips), default=0.0)
    target = max(v_dur, a_dur, last_end + 0.3)
    pad = target - v_dur

    dub = work / "dub.wav"
    build_dub_track(clips, target, dub)

    cmd = ["ffmpeg", "-y", "-i", str(video), "-i", str(dub)]
    audio_map = "1:a"
    if bg_volume > 0 and (use_bg or has_audio(video)):
        if use_bg:
            cmd += ["-i", str(bg_file)]
        bg_in = "2:a" if use_bg else "0:a:0"
        bg_chain = f"[{bg_in}]aresample=48000:async=1:first_pts=0,volume={bg_volume}[bg];"
        if DUCK_BACKGROUND:
            # the dubbed voice also controls the background level: about -11 dB while it speaks,
            # which hides any speech left over in the background track
            graph = (bg_chain + "[1:a]aresample=48000,asplit=2[dub][side];"
                     "[bg][side]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=400[ducked];"
                     "[ducked][dub]amix=inputs=2:duration=longest:normalize=0,"
                     "alimiter=limit=0.97:level=disabled[aout]")
        else:
            graph = (bg_chain + "[1:a]aresample=48000[dub];"
                     "[bg][dub]amix=inputs=2:duration=longest:normalize=0,"
                     "alimiter=limit=0.97:level=disabled[aout]")
        cmd += ["-filter_complex", graph]
        audio_map = "[aout]"
    cmd += ["-map", "0:v?", "-map", audio_map]
    if pad > 1.0:  # video track is shorter than the audio: hold the last frame
        cmd += ["-vf", f"tpad=stop_mode=clone:stop_duration={pad:.2f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", "copy"]
    run(cmd + ["-t", f"{target:.2f}", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(out)])
    dub.unlink(missing_ok=True)


def make_srt(segments, out: Path, key="translated"):
    def ts(t):
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        return f"{int(h):02}:{int(m):02}:{int(s):02},{int((s % 1) * 1000):03}"
    lines = []
    for i, s in enumerate(segments, 1):
        lines += [str(i), f"{ts(s['start'])} --> {ts(s['end'])}", s[key], ""]
    out.write_text("\n".join(lines), encoding="utf-8")