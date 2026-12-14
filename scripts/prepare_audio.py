"""Convert public pilot clips or volunteer ZIPs into mono 16 kHz PCM WAVs."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import tempfile
import wave
import zipfile
from pathlib import Path
from uuid import UUID

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/prepared"


def convert(raw, path):
    with wave.open(io.BytesIO(raw)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        if w.getsampwidth() != 2 or not 8000 <= rate <= 192000 or channels not in (1, 2):
            raise ValueError("Expected a mono/stereo 16-bit PCM WAV")
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if samples.size != w.getnframes() * channels or not samples.size:
            raise ValueError("Missing audio frames")
    mono = samples.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        gcd = math.gcd(16000, rate)
        mono = resample_poly(mono, 16000 // gcd, rate // gcd)
    pcm = np.clip(np.rint(mono), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())
    return {"frames_16k": len(pcm), "seconds_16k": len(pcm) / 16000,
            "peak_16k": int(np.abs(pcm.astype("i4")).max()), "source_rate_hz": rate}


def write_session(dest, clips, fingerprint, metadata):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        existing = json.loads((dest / "manifest.json").read_text())
        if existing["source_sha256"] != fingerprint:
            raise ValueError("This session ID already exists with different source data")
        print("Already prepared:", dest)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "session"
        stage.mkdir()
        records = []
        for name, raw, record in clips:
            records.append({**record, "file": name, **convert(raw, stage / name)})
        manifest = {**metadata, "source_sha256": fingerprint, "clips": records}
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        stage.rename(dest)
    print(f"Prepared {len(records)} WAVs in {dest}")


def volunteer(path):
    if path.stat().st_size > 24_000_000:
        raise ValueError("Unexpected ZIP size")
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        names = {i.filename for i in infos}
        if len(infos) > 9 or len(names) != len(infos) or sum(i.file_size for i in infos) > 24_000_000:
            raise ValueError("Unexpected session members or size")
        if z.getinfo("manifest.json").file_size > 20000:
            raise ValueError("Unexpected manifest size")
        meta = json.loads(z.read("manifest.json"))
        if meta["schema"] != 1 or meta["consent"] != "voicekrishi-research-v1":
            raise ValueError("Unsupported session or missing consent")
        speaker, session = meta["speaker"], str(UUID(meta["session"]))
        if not re.fullmatch(r"[0-9a-f]{8}", speaker):
            raise ValueError("Invalid speaker code")
        items = meta["clips"]
        if not 1 <= len(items) <= 8 or len(items) + 1 != len(infos):
            raise ValueError("Incorrect number of clips")
        clips = []
        for i, item in enumerate(items, start=1):
            name = f"take-{i:02d}.wav"
            if item["name"] != name or item["label"] not in {"wake","start","stop","unknown"}:
                raise ValueError("Unexpected filename or label")
            clips.append((name, z.read(name), item))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    write_session(OUT / "volunteers" / speaker / session, clips, digest,
                  {k:v for k,v in meta.items() if k != "clips"})


def public():
    base = ROOT / "data/public"
    manifest = base / "manifest.csv"
    with manifest.open() as handle:
        rows = list(csv.DictReader(handle))
    clips = []
    for i, r in enumerate(rows):
        raw = (base / r["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["sha256"]:
            raise ValueError(f"Source hash mismatch: {r['path']}")
        clips.append((f"clip-{i+1:03d}.wav", raw, r))
    write_session(OUT / "public_pilot", clips, hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  {"role":"candidate_unknown", "review":"Screen and listen before use"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zips", type=Path, nargs="*")
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    if not args.zips and not args.public:
        parser.error("Provide --public or volunteer ZIP files")
    if args.public:
        public()
    for path in args.zips:
        volunteer(path)
