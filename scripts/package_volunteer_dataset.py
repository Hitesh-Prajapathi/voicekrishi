"""Export consented volunteer audio and deterministic waveform augmentations."""
import hashlib
import io
import json
import wave
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from train_kws import (ROOT, VOL_ROOT, CMD_SAMPLES, WAKE_SAMPLES,
                       augment_waveforms, extract_active_window, load_pcm16)

out = ROOT / "submission/VoiceKrishi-volunteer-dataset.zip"
out.parent.mkdir(parents=True, exist_ok=True)
manifest = []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(VOL_ROOT.glob("*/*/manifest.json")):
        session = json.loads(path.read_text())
        if session.get("consent") != "voicekrishi-research-v1":
            raise ValueError(f"Missing expected consent marker in {path}")
        speaker = session["speaker"]
        prefix = f"{speaker}/{session['session']}"
        restored = {key: session.get(key) for key in ("speaker", "session", "consent", "mic_reported", "environment")}
        restored["clips"] = [{key: row[key] for key in ("file", "label")} for row in session["clips"]]
        archive.writestr(f"original/{prefix}/manifest.json", json.dumps(restored, indent=2))
        for row in session["clips"]:
            name, label = row["file"], row["label"]
            source = f"original/{prefix}/{name}"
            archive.write(path.parent / name, source)
            common = dict(speaker=speaker, session=session["session"], label=label, source=source,
                          microphone=session.get("mic_reported"), environment=session.get("environment"))
            manifest.append(dict(common, kind="original", file=source))
            pcm = load_pcm16(path.parent / name)
            for task, size, positives, seed in [
                ("command", CMD_SAMPLES, ("start", "stop"), 424242),
                ("wake", WAKE_SAMPLES, ("wake",), 989898),
            ]:
                digest = hashlib.sha256(f"{seed}:{prefix}:{name}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
                window = extract_active_window(pcm, size)
                variants = augment_waveforms(window, size, rng, 14 if label in positives else 4)
                for index, samples in enumerate(variants[1:], 1):
                    destination = f"augmented/{task}/{prefix}/{Path(name).stem}-{index:02}.wav"
                    buffer = io.BytesIO()
                    with wave.open(buffer, "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        wav.writeframes(np.rint(samples).astype("<i2").tobytes())
                    archive.writestr(destination, buffer.getvalue())
                    manifest.append(dict(common, task=task, kind="augmented", file=destination))
    archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    archive.writestr("README.md", """# VoiceKrishi volunteer dataset

Private coursework evaluation. The original folder contains prepared volunteer
WAVs. Augmented samples are regenerated with the training waveform augmentor and
file-specific seeds for this archive. They represent the same augmentation policy
as training. The archive omits public recordings and standalone synthetic noise.
The manifest preserves each derivative's speaker, session, original file and task.
Copy the contents of original/ into data/prepared/volunteers/ to reproduce training.
Split by speaker before selecting augmentation. Test with originals only.
Audio identifies speakers even when filenames use pseudonyms. Use the course's
restricted submission channel. Do not publish these recordings in the Git repo.
""")
with zipfile.ZipFile(out) as archive:
    assert archive.testzip() is None
print(Counter(row.get("task", row["kind"]) for row in manifest))
