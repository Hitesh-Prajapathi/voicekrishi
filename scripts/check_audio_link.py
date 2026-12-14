"""Exercise the clip upload contract on localhost before an ESP32 is available."""
import argparse
import hashlib
import json
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, urlopen

PATH = "/v1/clip-check"
SIZE = 2 * 16000 * 2
TYPE = "application/octet-stream"


class Receiver(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != PATH:
            return self.send_error(404)
        if self.headers.get("Content-Type") != TYPE or self.headers.get("Content-Length") != str(SIZE):
            return self.send_error(400, "Expected exactly two seconds of mono PCM16LE at 16 kHz")
        self.connection.settimeout(4)
        raw = self.rfile.read(SIZE)
        if len(raw) != SIZE:
            return self.send_error(400, "Incomplete body")
        payload = json.dumps({"bytes":len(raw), "sha256":hashlib.sha256(raw).hexdigest()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def fixture(path):
    with wave.open(path, "rb") as w:
        if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (16000, 2, 1):
            raise ValueError("Use a prepared mono PCM16 16 kHz WAV")
        # Fixed-length transfer fixture only; full utterances are preserved in data/prepared.
        raw = w.readframes(32000)
    return raw.ljust(SIZE, b"\0")


def check(url, path):
    raw = fixture(path)
    req = Request(url.rstrip("/") + PATH, data=raw, headers={"Content-Type":TYPE}, method="POST")
    with urlopen(req, timeout=6) as reply:
        result = json.load(reply)
    if result != {"bytes":SIZE, "sha256":hashlib.sha256(raw).hexdigest()}:
        raise RuntimeError("Received byte count or checksum differed")
    print("Verified", SIZE, "bytes,", result["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    server = sub.add_parser("serve")
    server.add_argument("--port", type=int, default=8765)
    sender = sub.add_parser("send")
    sender.add_argument("wav")
    sender.add_argument("--url", default="http://127.0.0.1:8765")
    a = p.parse_args()
    if a.action == "serve":
        with HTTPServer(("127.0.0.1", a.port), Receiver) as http:
            print(f"Listening on localhost:{a.port}", flush=True)
            http.serve_forever()
    else:
        check(a.url, a.wav)
