// ---------- save dialog ----------
async function saveAs(url, name, type, ext, status) {
  if (!window.showSaveFilePicker) {          // Firefox / Safari: normal download
    const a = document.createElement('a'); a.href = url; a.download = name; a.click();
    status('This browser saves to its Downloads folder. Use Chrome or Edge to choose the folder.'); return;
  }
  try {
    const handle = await showSaveFilePicker({ id: 'dubstudio', suggestedName: name, types: [{ accept: { [type]: [ext] } }] });
    const r = await fetch(url);
    if (!r.ok) throw new Error(await r.text());
    status('Saving… keep this page open');
    await r.body.pipeTo(await handle.createWritable());   // streams, so big files are fine
    status('Saved ✓ ' + handle.name);
  } catch (e) { status(e.name === 'AbortError' ? '' : 'Save failed: ' + e.message); }
}
