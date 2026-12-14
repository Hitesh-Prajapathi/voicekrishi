"""Fetch a small reproducible pilot via ZIP byte ranges. Run from any directory."""
import csv
import hashlib
import io
import os
import random
import re
import subprocess
import wave
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data/public"
SLR = "https://openslr.trmal.net/resources/79"
GOOGLE = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"


def curl(url, *args):
    return subprocess.check_output(["curl", "-4", "-fsSL", "--retry", "3", "--connect-timeout",
                                    "12", "--max-time", "90", *args, url])


class RemoteZip(io.RawIOBase):
    """Supply seekable range reads to zipfile without downloading a whole corpus."""
    def __init__(self, url):
        self.url = url
        headers = curl(url, "-I").decode()
        self.size = int(re.findall(r"(?im)^content-length:\s*(\d+)", headers)[-1])
        self.pos = 0
        self.start = -1
        self.block = b""

    def tell(self):
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        self.pos = [0, self.pos, self.size][whence] + offset
        if self.pos < 0:
            raise OSError("Negative seek")
        return self.pos

    def seekable(self):
        return True

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        if self.pos >= end:
            return b""
        if self.pos < self.start or end > self.start + len(self.block):
            self.start = self.pos
            stop = min(self.size, max(end, self.pos + 262144))
            self.block = curl(self.url, "--range", f"{self.pos}-{stop-1}",
                              "--max-filesize", str(stop-self.pos))
            if len(self.block) != stop - self.pos:
                raise ValueError("Archive host did not return requested byte range")
        result = self.block[self.pos-self.start:end-self.start]
        self.pos = end
        return result


def collect(source, url, transcripts=None):
    folder = ROOT / source
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(RemoteZip(url)) as archive:
        candidates = sorted(n for n in archive.namelist() if n.endswith(".wav") and "__MACOSX" not in n)
        random.Random(2548525).shuffle(candidates)
        seen = set()
        for member in candidates:
            stem = Path(member).stem
            if transcripts is None:
                group = Path(member).parent.name
                if group not in {"up", "down", "left", "right", "yes", "no", "go", "stop"}:
                    continue
                transcript, speaker = group, stem.split("_nohash_")[0]
            else:
                transcript = transcripts.get(stem, "")
                if not transcript or any(x in transcript for x in ("ನೀರು", "ನೀರ", "ನಿಲ್ಲಿಸ", "ಬಿಡು", "ಕೃಷಿ")):
                    continue
                speaker = "_".join(stem.split("_")[:2])
                group = speaker
            if group in seen:
                continue
            seen.add(group)
            name = f"{group}-{stem}.wav" if transcripts is None else stem + ".wav"
            path = folder / name
            meta = archive.getinfo(member)
            if not path.exists() or zlib.crc32(path.read_bytes()) != meta.CRC:
                raw = archive.read(member)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(path)
            with wave.open(str(path)) as w:
                rate, frames = w.getframerate(), w.getnframes()
            rows.append([source, str(path.relative_to(ROOT)), speaker, transcript, url,
                         member, rate, frames, hashlib.sha256(path.read_bytes()).hexdigest(),
                         "candidate_unknown", "CC BY-SA 4.0" if transcripts is not None else "CC BY 4.0"])
            if len(rows) >= (8 if transcripts is None else 10):
                break
    if not rows:
        raise RuntimeError(f"No matched audio in {source}")
    print(f"{source}: {len(rows)} WAV files", flush=True)
    return rows


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    headers = ["source", "path", "speaker_id", "transcript", "archive_url", "archive_member",
               "sample_rate", "frames", "sha256", "role", "license"]
    for subset in ("female", "male"):
        index = curl(f"{SLR}/line_index_{subset}.tsv").decode("utf-8-sig")
        transcripts = dict(line.split("\t", 1) for line in index.splitlines() if "\t" in line)
        rows += collect("slr79_" + subset, f"{SLR}/kn_in_{subset}.zip", transcripts)
    rows += collect("mini_speech_commands", GOOGLE)
    tmp = ROOT / "manifest.tmp"
    with tmp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)
    tmp.replace(ROOT / "manifest.csv")


if __name__ == "__main__":
    main()
