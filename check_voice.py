"""Voices the real Khmer lines of your latest project with the SAME code the app uses, and for any line that
still fails, finds out which clause/word the Edge voice refuses.
Run:  python check_voice.py            (latest project)
      python check_voice.py PROJECT_ID (the folder name inside data/)"""
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

import edge_tts
import pipeline as pl

data = Path(__file__).parent / "data"
projects = sorted(data.glob("*/project.json"), key=lambda p: p.stat().st_mtime)
if len(sys.argv) > 1:
    projects = [data / sys.argv[1] / "project.json"]
if not projects or not projects[-1].exists():
    sys.exit("No project found in data/")
proj = json.loads(projects[-1].read_text(encoding="utf-8"))
voice_name = proj.get("voice", "Piseth (Male)")
voice_id = pl._edge_voice(voice_name, "Khmer")
print("Project:", projects[-1].parent.name, "| voice:", voice_name, "| lines:", len(proj["segments"]), "\n")


async def raw(text, out):
    await asyncio.wait_for(edge_tts.Communicate(text, voice_id).save(str(out)), 60)


def raw_ok(text, tmp):
    try:
        asyncio.run(raw(text, Path(tmp) / "x.mp3"))
        return True
    except Exception:  # noqa
        return False


failed = []
with tempfile.TemporaryDirectory() as tmp:
    for i, s in enumerate(proj["segments"]):
        out = Path(tmp) / f"{i}.wav"
        t0 = time.time()
        try:
            pl._tts_edge(s["translated"], voice_name, "Khmer", out)
            print(f"line {i + 1:>2}: OK   ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa
            failed.append(i)
            print(f"line {i + 1:>2}: FAILED even with the app's fallbacks: {type(e).__name__}")
    for i in failed:
        text = proj["segments"][i]["translated"]
        print(f"\n--- Diagnosing line {i + 1}: {text}")
        print("   whole line, 3 more tries:", [raw_ok(text, tmp) for _ in range(3)])
        for part in pl._clauses(text):
            print(f"   {'OK    ' if raw_ok(part, tmp) else 'REFUSED'}  {part}")

print("\nEvery line can be voiced. Press Retry in the app." if not failed else
      f"\n{len(failed)} line(s) still fail. Send me everything above this line.")