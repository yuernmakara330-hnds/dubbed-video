# DubStudio
Dubs videos from any spoken language into Khmer.

## Run
1. Install Python and FFmpeg (ffmpeg and ffprobe must be on your PATH).
2. `pip install -r requirements.txt`
3. Set your key: `export GEMINI_API_KEY=...` (Windows PowerShell: `$env:GEMINI_API_KEY="..."`)
4. Check your setup: `python check.py`
5. `uvicorn main:app`
6. Open http://localhost:8000

## Files
- main.py: web server and dubbing jobs
- pipeline.py: FFmpeg, Demucs, Gemini and text-to-speech steps
- combine.py: joins clips
- static/: home, dubber and combine pages, shared style and save dialog

Projects and combined videos are stored in `data/`.

## Speed settings (environment variables)
- `TTS_WORKERS` (default 8) and `EDGE_TTS_GAP` (default 0.1): how many Khmer voice lines are made at once.
- `TRANSCRIBE_WORKERS` (default 5), `TRANSLATE_WORKERS` (default 4): parallel Gemini requests.
- `VERIFY_TRANSLATION=0`: skip the review pass (faster, slightly less accurate).
- `TIGHTEN=0`: skip shortening of long lines.
- Untick "Keep background sound" on the dub page to skip Demucs, the slowest step (CPU).