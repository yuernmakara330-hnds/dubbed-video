"""Checks that everything DubStudio needs is working. Run:  python check.py"""
import asyncio
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

problems = 0


def report(ok, name, help_text=""):
    global problems
    problems += not ok
    print(("OK    " if ok else "FAIL  ") + name + ("" if ok else f"  ->  {help_text}"))


for tool in ("ffmpeg", "ffprobe"):
    report(shutil.which(tool) is not None, tool, "install FFmpeg and add it to PATH")
for module, package in (("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("multipart", "python-multipart"),
                        ("google.genai", "google-genai"), ("edge_tts", "edge-tts"), ("numpy", "numpy"),
                        ("soundfile", "soundfile"), ("demucs.separate", "demucs")):
    try:
        importlib.import_module(module)
        report(True, package)
    except Exception as e:  # noqa
        report(False, package, f"python -m pip install {package}   ({e})")
report(bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")), "Gemini API key",
       "set GEMINI_API_KEY")

with tempfile.TemporaryDirectory() as tmp:
    try:
        import edge_tts
        out = Path(tmp) / "voice.mp3"
        text = "\u179f\u17bd\u179f\u17d2\u178f\u17b8"  # hello in Khmer
        asyncio.run(asyncio.wait_for(edge_tts.Communicate(text, "km-KH-PisethNeural").save(str(out)), 60))
        report(out.stat().st_size > 0, "Khmer voice (Piseth)", "no audio returned")
    except Exception as e:  # noqa
        report(False, "Khmer voice (Piseth)", f"check internet, update edge-tts   ({e})")
    try:
        tone = Path(tmp) / "tone.wav"
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=d=3", "-ac", "2", "-ar", "44100", str(tone)],
                       check=True, capture_output=True)
        print("...   testing speech removal (the first time downloads a model)")
        r = subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
                            "-o", tmp, str(tone)], capture_output=True, text=True, errors="replace")
        report(r.returncode == 0, "Speech removal (Demucs)", r.stderr[-600:])
    except Exception as e:  # noqa
        report(False, "Speech removal (Demucs)", str(e))

print("\nAll good." if not problems else f"\n{problems} problem(s) to fix.")
