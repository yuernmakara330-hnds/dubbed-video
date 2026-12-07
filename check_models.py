"""Shows which Gemini models your API key can really use, and why the others fail.
Run:  python check_models.py      (set GEMINI_API_KEY first)
It sends one tiny request to every model DubStudio may use (a few tokens each, so it costs almost nothing)."""
import os
import sys
import time

import pipeline as pl

key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not key:
    sys.exit("Set GEMINI_API_KEY first.")

from google import genai
from google.genai import types

client = genai.Client(api_key=key)

print("Models your key can see that support generateContent (names containing 'gemini'):")
try:
    names = sorted(m.name.replace("models/", "") for m in client.models.list()
                   if "generateContent" in (getattr(m, "supported_actions", None) or [])
                   and "gemini" in m.name and "tts" not in m.name and "image" not in m.name)
    print("  " + (", ".join(names) or "(none)"))
except Exception as e:  # noqa
    names = []
    print("  could not list models:", " ".join(str(e).split())[:200])

skip = ("image", "tts", "banana", "embedding", "live", "audio")
chain = [n for n in names if not any(w in n for w in skip)]
for m in [pl.TEXT_MODEL] + pl.FALLBACK_MODELS + ([pl.TRANSLATE_MODEL] if pl.TRANSLATE_MODEL else []):
    if m and m not in chain:
        chain.append(m)
print(f"\nTesting {len(chain)} models with one tiny request each (Khmer translation of 'Hello, friend'):")
working = []
for model in chain:
    t = time.time()
    try:
        r = client.models.generate_content(
            model=model, contents="Translate to Khmer, answer with the Khmer only: Hello, friend.",
            config=types.GenerateContentConfig(max_output_tokens=200))
        print(f"  OK       {model:32s} {time.time() - t:4.1f}s  -> {(r.text or '').strip()[:50]}")
        working.append(model)
    except Exception as e:  # noqa
        msg = " ".join(str(e).split())
        kind = ("NOT FOUND (this model name does not exist for your key)" if "NOT_FOUND" in msg or "404" in msg
                else "QUOTA (daily limit used up, or 0 on the free tier)" if "PerDay" in msg or "RESOURCE_EXHAUSTED" in msg or "429" in msg
                else "OTHER")
        print(f"  FAILED   {model:32s} {kind}\n           {msg[:200]}")

good = [m for m in working if "lite" not in m]
print("\nWorking models that are NOT lite:", ", ".join(good) or "(none: only lite models have quota today)")
print("Working lite models:", ", ".join(m for m in working if "lite" in m) or "(none)")
print("\nSend this whole output to Claude.")