"""Test VoiceKrishi KWS models on ESP32 via USB Serial or Wi-Fi AP, from WAVs or live Mac microphone."""
from __future__ import annotations

import argparse
import http.client
import json
import re
from collections import deque
from threading import Lock
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import serial
import sounddevice as sd
import tensorflow as tf

from kws_features import (
    CMD_HOP,
    CMD_SAMPLES,
    SAMPLE_RATE,
    WAKE_HOP,
    WAKE_SAMPLES,
    compute_log_mel,
    extract_active_window,
    load_pcm16,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def load_host_interpreter(name: str):
    cfg = json.loads((MODELS_DIR / "model_config.json").read_text())[name]
    tfl = (MODELS_DIR / f"{name}_int8.tflite").read_bytes()
    interp = tf.lite.Interpreter(model_content=tfl)
    interp.allocate_tensors()
    return interp, cfg


def host_infer(interp, cfg: dict, pcm_win: np.ndarray, hop: int):
    mel = compute_log_mel(pcm_win, cfg["target_samples"], hop)
    norm = (mel - cfg["mean"]) / cfg["std"]
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    q = np.clip(np.round(norm / cfg["input_scale"]) + cfg["input_zero_point"], -128, 127).astype(np.int8)
    interp.set_tensor(in_det["index"], q[None, ..., None])
    interp.invoke()
    out_q = interp.get_tensor(out_det["index"])[0].astype(np.float32)
    probs = (out_q - cfg["output_zero_point"]) * cfg["output_scale"]
    return probs, q.reshape(-1)


def open_serial(port: str, baud: int = 460800) -> serial.Serial:
    ser = serial.Serial(port, baudrate=baud, timeout=0.4)
    deadline = time.time() + 6.0
    time.sleep(0.5)
    ser.reset_input_buffer()
    while time.time() < deadline:
        ser.write(b"PING\n")
        ser.flush()
        for _ in range(3):
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line.startswith("PONG"):
                print("ESP32:", line)
                ser.timeout = 4.0
                time.sleep(0.05)
                ser.reset_input_buffer()
                return ser
        time.sleep(0.2)
    ser.close()
    raise RuntimeError(f"ESP32 did not answer PING on {port} at {baud} baud")


def usb_infer(ser: serial.Serial, pcm_win: np.ndarray, debug_mel: bool = False):
    pcm16 = np.clip(np.rint(pcm_win), -32768, 32767).astype("<i2").tobytes()
    hdr = f"{'PCM_DBG' if debug_mel else 'PCM'} {len(pcm16)}\n".encode()
    t0 = time.perf_counter()
    ack = ""
    for attempt in range(2):
        ser.reset_input_buffer()
        ser.write(hdr)
        ser.flush()
        for _ in range(4):
            ack = ser.readline().decode("utf-8", errors="replace").strip()
            if ack == "READY_RX":
                break
        if ack == "READY_RX":
            break
        # Re-sync if a stray byte or board reset occurred
        time.sleep(0.4)
        ser.reset_input_buffer()
        ser.write(b"PING\n")
        ser.readline()
    if ack != "READY_RX":
        raise RuntimeError(f"Expected READY_RX, got {ack!r}")
    for i in range(0, len(pcm16), 1024):
        ser.write(pcm16[i : i + 1024])
        time.sleep(0.002)
    ser.flush()
    mel0 = None
    while True:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if not line:
            raise TimeoutError("Timed out waiting for RESULT from ESP32")
        if line.startswith("MEL0="):
            mel0 = [int(x) for x in line[5:].split(",")]
        elif line.startswith("ERR ") or line.startswith("RESULT class=error"):
            raise RuntimeError(f"ESP32 inference failed: {line}")
        elif line.startswith("RESULT "):
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return line, dt_ms, mel0


def wifi_infer(url: str, pcm_win: np.ndarray):
    pcm16 = np.clip(np.rint(pcm_win), -32768, 32767).astype("<i2").tobytes()
    parsed = urlparse(url)
    host = parsed.hostname or "192.168.4.1"
    port = parsed.port or 80
    conn = http.client.HTTPConnection(host, port, timeout=5)
    t0 = time.perf_counter()
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.request(
            "POST",
            "/v1/infer",
            body=pcm16,
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(pcm16))},
        )
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {body.decode('utf-8', errors='replace')}")
        res = json.loads(body)
    finally:
        conn.close()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return res, dt_ms


def record_mic_clip(max_seconds: float = 4.5) -> np.ndarray:
    """Capture up to max_seconds from system mic, stopping early after speech + trailing silence."""
    block = int(0.10 * SAMPLE_RATE)  # 100 ms blocks
    max_blocks = max(1, int(max_seconds / 0.10))
    chunks: list[np.ndarray] = []
    speech_seen = False
    quiet_blocks = 0
    noise_floor = 250.0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=block) as stream:
        for idx in range(max_blocks):
            blk, _ = stream.read(block)
            x = blk[:, 0].astype(np.float32)
            chunks.append(x)
            rms = float(np.sqrt(np.mean(x ** 2)))
            if idx < 3 and not speech_seen:
                noise_floor = max(noise_floor, rms * 2.2)
            if rms > max(noise_floor, 380.0):
                speech_seen = True
                quiet_blocks = 0
            elif speech_seen:
                quiet_blocks += 1
                if len(chunks) >= 12 and quiet_blocks >= 4:  # >=1.2s total and 0.4s silence
                    break
    return np.concatenate(chunks)


def run_wav_mode(args, cmd_interp, cmd_cfg):
    ser = open_serial(args.port, args.baud) if args.mode == "usb" else None
    try:
        for path in args.wavs:
            pcm = load_pcm16(path)
            win = extract_active_window(pcm, CMD_SAMPLES)
            host_probs, host_q = host_infer(cmd_interp, cmd_cfg, win, CMD_HOP)
            host_cls = cmd_cfg["labels"][int(np.argmax(host_probs))]
            if args.mode == "usb":
                line, dt_ms, mel0 = usb_infer(ser, win, debug_mel=args.parity)
                print(f"{Path(path).name}: host={host_cls} ({host_probs.round(3).tolist()}) | esp32_usb={line} | usb_rtt={dt_ms:.1f}ms")
                if args.parity and mel0 is not None:
                    diff = np.abs(np.array(mel0) - host_q[:10].astype(int)).max()
                    print(f"  MEL0 host={host_q[:10].tolist()} esp32={mel0} max_abs_diff={diff}")
            else:
                res, dt_ms = wifi_infer(args.url, win)
                print(f"{Path(path).name}: host={host_cls} ({host_probs.round(3).tolist()}) | esp32_wifi={res} | http_rtt={dt_ms:.1f}ms")
    finally:
        if ser is not None:
            ser.close()


class SpeechEndpoint:
    """Segment 100 ms microphone blocks before asking the board to classify."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.pre_roll = deque(maxlen=2)
        self.phrase = []
        self.voiced = 0
        self.quiet = 0

    def feed(self, block):
        samples = block.astype(np.float32)
        voiced = np.sqrt(np.mean(samples ** 2)) >= 380
        if not self.phrase and not voiced:
            self.pre_roll.append(block)
            return None
        if not self.phrase:
            self.phrase.extend(self.pre_roll)
        if len(self.phrase) < 31:
            self.phrase.append(block)
        self.voiced += int(voiced)
        self.quiet = 0 if voiced else self.quiet + 1
        if self.quiet < 3:
            return None
        # Skip brief clicks and sustained sound. Keep the pre-roll and first
        # quiet block so short commands retain their initial and final sounds.
        result = None
        if self.voiced >= 2 and len(self.phrase) < 31:
            result = np.concatenate(self.phrase[:-2])
        self.reset()
        return result


def run_stream_mode(args):
    """Keep the mic open and submit one request per completed speech segment."""
    block_samples = SAMPLE_RATE // 10
    endpoint = SpeechEndpoint()
    pending = deque(maxlen=1)
    lock = Lock()
    wake_interp, wake_cfg = load_host_interpreter("wake") if args.wake else (None, None)
    armed_until = None
    accept_after = 0.0

    def capture(indata, frames, time_info, status):
        if status.input_overflow:
            endpoint.reset()
        utterance = endpoint.feed(indata[:, 0].copy())
        if utterance is not None:
            with lock:
                pending.append((time.monotonic(), utterance))

    ser = open_serial(args.port, args.baud) if args.mode == "usb" else None
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                            blocksize=block_samples, callback=capture) as stream:
            prompt = 'Say "VoiceKrishi" first.' if args.wake else "Say a Kannada command."
            print(f"Listening on {sd.query_devices(stream.device)['name']}. "
                  f"{prompt} Ctrl-C to stop.", flush=True)
            while True:
                with lock:
                    segment = pending.popleft() if pending else None
                now = time.monotonic()
                if armed_until is not None and now > armed_until:
                    armed_until = None
                    print('Command window expired. Say "VoiceKrishi" again.', flush=True)
                if segment is None:
                    time.sleep(0.03)
                    continue
                captured_at, pcm = segment
                if captured_at < accept_after:
                    continue
                if args.wake and armed_until is None:
                    wake_window = extract_active_window(pcm, WAKE_SAMPLES)
                    scores, _ = host_infer(wake_interp, wake_cfg, wake_window, WAKE_HOP)
                    if scores[wake_cfg["labels"].index("wake")] >= 0.85:
                        armed_until = now + args.seconds
                        print("WAKE DETECTED. Say one Kannada command.", flush=True)
                    continue
                armed_until = None
                window = extract_active_window(pcm, CMD_SAMPLES)
                if ser is not None:
                    try:
                        line, elapsed, _ = usb_infer(ser, window)
                    except (RuntimeError, TimeoutError) as error:
                        print(f"USB transfer failed. Repeat the command when ready: {error}", flush=True)
                        ser.close()
                        ser = open_serial(args.port, args.baud)
                        accept_after = time.monotonic()
                        continue
                    result = dict(re.findall(r"(\w+)=([^ ]+)", line))
                    label = result["class"]
                    score = dict(zip(("start", "stop", "other"), result["scores"].split(",")))[label]
                else:
                    result, elapsed = wifi_infer(args.url, window)
                    label = result["class"]
                    score = result["scores"][label]
                if args.wake:
                    accept_after = time.monotonic()
                if label in {"start", "stop"}:
                    print(f"DETECTED {label.upper()}  score={float(score):.3f}  "
                          f"LED={result['led']}  ESP32 reply={elapsed:.0f} ms", flush=True)
                else:
                    print(f"NO COMMAND  score={float(score):.3f}  LED={result['led']}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if ser is not None:
            ser.close()


def run_mic_mode(args, cmd_interp, cmd_cfg, wake_interp, wake_cfg):
    ser = open_serial(args.port, args.baud) if args.mode == "usb" else None
    print("\nSystem microphone ready:", sd.query_devices(kind="input")["name"])
    try:
        while True:
            if args.wake:
                print("\n[LISTENING FOR WAKE: 'VoiceKrishi' ... Ctrl-C to stop]", flush=True)
                ring = np.zeros(WAKE_SAMPLES, dtype=np.float32)
                hop_samples = int(0.25 * SAMPLE_RATE)  # evaluate every 250 ms
                streak = 0
                with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=hop_samples) as stream:
                    while True:
                        blk, _ = stream.read(hop_samples)
                        chunk = blk[:, 0].astype(np.float32)
                        ring = np.concatenate([ring[len(chunk):], chunk])
                        peak = float(np.max(np.abs(ring)))
                        rms = float(np.sqrt(np.mean(ring ** 2)))
                        if peak < 1200.0 or rms < 260.0:
                            streak = 0
                            continue
                        w_probs, _ = host_infer(wake_interp, wake_cfg, ring, WAKE_HOP)
                        if w_probs[0] >= 0.85:
                            streak += 1
                            if streak >= 2:
                                print(f"\n>>> WAKE DETECTED (score={w_probs[0]:.3f})! Speak command within {args.seconds:.1f}s...", flush=True)
                                break
                        else:
                            streak = 0
            else:
                input(f"\nPress Enter to record {args.seconds:.1f}s command (Ctrl-C to quit)...")
                print("Recording NOW...", flush=True)

            raw = record_mic_clip(args.seconds)
            win = extract_active_window(raw, CMD_SAMPLES)
            host_probs, _ = host_infer(cmd_interp, cmd_cfg, win, CMD_HOP)
            host_cls = cmd_cfg["labels"][int(np.argmax(host_probs))]
            if args.mode == "usb":
                line, dt_ms, _ = usb_infer(ser, win)
                print(f"Host={host_cls} {host_probs.round(3).tolist()} | ESP32 USB: {line} ({dt_ms:.1f} ms)")
            else:
                res, dt_ms = wifi_infer(args.url, win)
                print(f"Host={host_cls} {host_probs.round(3).tolist()} | ESP32 Wi-Fi: {res} (HTTP RTT {dt_ms:.1f} ms)")
            if args.once:
                break
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if ser is not None:
            ser.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["usb", "wifi"], default="usb")
    p.add_argument("--port", default="/dev/cu.usbserial-0001")
    p.add_argument("--baud", type=int, default=460800)
    p.add_argument("--url", default="http://192.168.4.1")
    p.add_argument("--wavs", nargs="*", help="Test prepared WAV files instead of live mic")
    p.add_argument("--parity", action="store_true", help="Print first 10 int8 mel bins for Python vs ESP32 parity")
    p.add_argument("--wake", action="store_true", help="Require the VoiceKrishi wake phrase before one command")
    p.add_argument("--seconds", type=float, default=4.5, help="Max capture window (4-5s) after wake/trigger")
    p.add_argument("--stream", action="store_true", help="Listen continuously and classify each completed utterance")
    p.add_argument("--once", action="store_true", help="Exit after one mic trial")
    args = p.parse_args()

    if args.stream:
        if args.wavs is not None or args.once or args.parity:
            p.error("--stream cannot be combined with --wavs, --once, or --parity")
        run_stream_mode(args)
        return

    cmd_interp, cmd_cfg = load_host_interpreter("command")
    wake_interp, wake_cfg = load_host_interpreter("wake") if args.wake else (None, None)
    if args.wavs:
        run_wav_mode(args, cmd_interp, cmd_cfg)
    else:
        run_mic_mode(args, cmd_interp, cmd_cfg, wake_interp, wake_cfg)


if __name__ == "__main__":
    main()
