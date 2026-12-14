"""Train and export quantized int8 CNNs for VoiceKrishi (phone wake + ESP32 command)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from scipy.signal import butter, resample_poly, sosfilt
from sklearn.metrics import confusion_matrix

from kws_features import (
    CMD_HOP,
    CMD_SAMPLES,
    N_FRAMES,
    N_MELS,
    PEAK_GATE,
    SAMPLE_RATE,
    WAKE_HOP,
    WAKE_SAMPLES,
    compute_log_mel,
    extract_active_window,
    load_pcm16,
)

ROOT = Path(__file__).resolve().parents[1]
VOL_ROOT = ROOT / "data/prepared/volunteers"
PUB_ROOT = ROOT / "data/prepared/public_pilot"
MODELS_DIR = ROOT / "models"
FW_COMMON = ROOT / "firmware/common"
FW_NODE = ROOT / "firmware/voicekrishi_node"


def set_seeds(seed: int = 2548525) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_dataset(target_len: int, hop: int, task: str):
    """Load all volunteer clips and public pilot clips (no headset/environment filtering)."""
    items = []  # (pcm_window, label, speaker_group, is_volunteer)
    for mpath in sorted(VOL_ROOT.glob("*/*/manifest.json")):
        meta = json.loads(mpath.read_text())
        spk = meta.get("speaker") or mpath.parts[-3]
        for clip in meta["clips"]:
            pcm = load_pcm16(mpath.parent / clip["file"])
            raw_lbl = clip["label"]
            if task == "command":
                lbl = raw_lbl if raw_lbl in ("start", "stop") else "other"
            else:
                lbl = "wake" if raw_lbl == "wake" else "other"
            items.append((extract_active_window(pcm, target_len), lbl, spk, True))

    for wav in sorted(PUB_ROOT.glob("clip-*.wav")):
        pcm = load_pcm16(wav)
        if len(pcm) >= int(target_len * 1.8):
            mid = len(pcm) // 2
            chunks = [extract_active_window(pcm[:mid], target_len),
                      extract_active_window(pcm[mid:], target_len)]
        else:
            chunks = [extract_active_window(pcm, target_len)]
        for idx, chunk in enumerate(chunks):
            items.append((chunk, "other", f"public_{wav.stem}_{idx}", False))

    return items


def augment_waveforms(pcm: np.ndarray, target_len: int, rng: np.random.Generator, copies: int) -> list[np.ndarray]:
    """Generate realistic speech augmentations (shift, speed, gain, mild noise)."""
    out = [pcm]
    for _ in range(copies):
        x = pcm.copy()
        # Time stretch / speed perturbation (~0.92x - 1.08x)
        if rng.random() < 0.7:
            up = int(rng.integers(92, 109))
            x = resample_poly(x, up, 100).astype(np.float32)
            if len(x) < target_len:
                pad = target_len - len(x)
                left = int(rng.integers(0, pad + 1))
                x = np.pad(x, (left, pad - left))
            elif len(x) > target_len:
                start = int(rng.integers(0, len(x) - target_len + 1))
                x = x[start : start + target_len]
        # Time shift up to +-180 ms
        shift = int(rng.integers(-2880, 2881))
        if shift > 0:
            x = np.pad(x[:-shift], (shift, 0))
        elif shift < 0:
            x = np.pad(x[-shift:], (0, -shift))
        # Gain scaling
        x = x * float(rng.uniform(0.55, 1.35))
        # Mild additive noise (SNR ~14-30 dB relative to speech RMS)
        rms = float(np.sqrt(np.mean(x ** 2)))
        if rms > 20.0 and rng.random() < 0.8:
            snr_db = float(rng.uniform(14.0, 30.0))
            noise_std = rms / (10.0 ** (snr_db / 20.0))
            x = x + rng.normal(0.0, noise_std, size=target_len).astype(np.float32)
        out.append(np.clip(x, -32768.0, 32767.0).astype(np.float32))
    return out


def make_silence_samples(n_samples: int, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Create quiet ambient/mic-floor noise examples below PEAK_GATE for 'other'."""
    arr = []
    for _ in range(n_samples):
        amp = float(rng.uniform(5.0, PEAK_GATE * 0.55))
        noise = rng.normal(0.0, amp / 3.5, size=target_len).astype(np.float32)
        arr.append(np.clip(noise, -PEAK_GATE * 0.8, PEAK_GATE * 0.8))
    return np.asarray(arr, dtype=np.float32)


def make_nonspeech_negatives(n_samples: int, target_len: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Generate loud non-speech negatives (hand rubbing, friction, white/pink noise, taps, hum)."""
    out = []
    t = np.arange(target_len, dtype=np.float32) / SAMPLE_RATE
    for i in range(n_samples):
        kind = i % 5
        w = rng.normal(0.0, 1.0, size=target_len).astype(np.float32)
        if kind == 0:
            # Hand rubbing / cloth friction: modulated bandpass/highpass noise bursts
            lo = float(rng.uniform(250.0, 1400.0))
            hi = float(rng.uniform(max(lo + 800.0, 2200.0), 7200.0))
            sos = butter(3, [lo / 8000.0, hi / 8000.0], btype="band", output="sos")
            sig = sosfilt(sos, w).astype(np.float32)
            rate = float(rng.uniform(1.5, 6.5))
            phase = float(rng.uniform(0.0, 2 * np.pi))
            env = (0.2 + 0.8 * (0.5 * (1.0 + np.sin(2 * np.pi * rate * t + phase))) ** 2).astype(np.float32)
            sig = sig * env
        elif kind == 1:
            # Pink/brown broadband noise with random window envelope
            sos = butter(2, float(rng.uniform(600.0, 5000.0)) / 8000.0, btype="low", output="sos")
            sig = sosfilt(sos, w).astype(np.float32)
            if rng.random() < 0.5:
                c = float(rng.uniform(0.2, 0.8)) * (target_len / SAMPLE_RATE)
                width = float(rng.uniform(0.15, 0.5))
                sig = sig * np.exp(-0.5 * ((t - c) / width) ** 2).astype(np.float32)
        elif kind == 2:
            # Pure broadband white noise / hissing
            sig = w
        elif kind == 3:
            # Impulsive taps / knocks / claps
            sig = w * 0.05
            for _ in range(int(rng.integers(1, 6))):
                idx = int(rng.integers(0, max(1, target_len - 1600)))
                decay = np.exp(-np.arange(1600, dtype=np.float32) / float(rng.uniform(80.0, 400.0)))
                sig[idx : idx + 1600] += rng.normal(0.0, 1.0, 1600).astype(np.float32) * decay * 4.0
        else:
            # Motor / pump hum harmonics + rumble
            f0 = float(rng.uniform(45.0, 180.0))
            sig = (0.6 * np.sin(2 * np.pi * f0 * t) + 0.3 * np.sin(4 * np.pi * f0 * t) + 0.35 * w).astype(np.float32)

        mx = float(np.max(np.abs(sig))) + 1e-6
        target_peak = float(rng.uniform(1400.0, 24000.0))
        out.append(np.clip(sig * (target_peak / mx), -32768.0, 32767.0).astype(np.float32))
    return out


def spec_augment(feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light SpecAugment on normalized (N, 49, 40) spectrograms."""
    out = feats.copy()
    for i in range(len(out)):
        if rng.random() < 0.5:
            t_w = int(rng.integers(1, 5))
            t0 = int(rng.integers(0, N_FRAMES - t_w + 1))
            out[i, t0 : t0 + t_w, :] = 0.0
        if rng.random() < 0.5:
            f_w = int(rng.integers(1, 5))
            f0 = int(rng.integers(0, N_MELS - f_w + 1))
            out[i, :, f0 : f0 + f_w] = 0.0
    return out


def build_cnn(num_classes: int) -> tf.keras.Model:
    """Compact DS-CNN using only TFLite Micro basic ops: Conv2D, DWConv2D, MaxPool2D, Reshape, FC, Softmax."""
    inputs = tf.keras.Input(shape=(N_FRAMES, N_MELS, 1), name="mel_input")
    x = tf.keras.layers.Conv2D(16, (3, 3), padding="same", use_bias=True, activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)  # (24, 20, 16)
    x = tf.keras.layers.DepthwiseConv2D((3, 3), padding="same", use_bias=True, activation="relu")(x)
    x = tf.keras.layers.Conv2D(24, (1, 1), padding="same", use_bias=True, activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)  # (12, 10, 24)
    x = tf.keras.layers.DepthwiseConv2D((3, 3), padding="same", use_bias=True, activation="relu")(x)
    x = tf.keras.layers.Conv2D(32, (1, 1), padding="same", use_bias=True, activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)  # (6, 5, 32)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)  # (3, 2, 32) -> 192
    x = tf.keras.layers.Reshape((192,))(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def prepare_train_arrays(train_items, label_map, target_len, hop, rng, copies_per_pos=10, copies_per_other=3):
    x_list, y_list = [], []
    for pcm, lbl, _, _ in train_items:
        is_pos = lbl != "other"
        copies = copies_per_pos if is_pos else copies_per_other
        for aug in augment_waveforms(pcm, target_len, rng, copies):
            x_list.append(compute_log_mel(aug, target_len, hop))
            y_list.append(label_map[lbl])
    for sil in make_silence_samples(24, target_len, rng):
        x_list.append(compute_log_mel(sil, target_len, hop))
        y_list.append(label_map["other"])
    for neg in make_nonspeech_negatives(140, target_len, rng):
        x_list.append(compute_log_mel(neg, target_len, hop))
        y_list.append(label_map["other"])
    x = np.stack(x_list)
    y = np.array(y_list, dtype=np.int32)
    return x, y


def convert_int8(model: tf.keras.Model, rep_x: np.ndarray) -> bytes:
    """Convert Keras model to full-integer int8 TFLite flatbuffer."""
    def rep_gen():
        idx = np.linspace(0, len(rep_x) - 1, min(180, len(rep_x)), dtype=int)
        for i in idx:
            yield [rep_x[i : i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def run_tflite_int8(tflite_bytes: bytes, x_norm: np.ndarray):
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    preds = []
    for sample in x_norm:
        q = np.clip(np.round(sample / in_scale) + in_zp, -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], q[None, ..., None])
        interp.invoke()
        out_q = interp.get_tensor(out_det["index"])[0].astype(np.float32)
        probs = (out_q - out_zp) * out_scale
        preds.append(probs)
    return np.stack(preds), (float(in_scale), int(in_zp)), (float(out_scale), int(out_zp))


def evaluate_speaker_cv(task: str, labels: list[str], target_len: int, hop: int, epochs: int = 32):
    items = load_dataset(target_len, hop, task)
    label_map = {l: i for i, l in enumerate(labels)}
    speakers = sorted({spk for _, _, spk, is_vol in items if is_vol})
    rng = np.random.default_rng(2548525)

    y_true_all, y_pred_float_all, y_pred_int8_all = [], [], []
    print(f"\n=== {task.upper()} Leave-One-Speaker-Out CV ({len(speakers)} speakers) ===")
    for held in speakers:
        train_items = [it for it in items if it[2] != held]
        val_items = [it for it in items if it[2] == held]

        x_tr_raw, y_tr = prepare_train_arrays(train_items, label_map, target_len, hop, rng,
                                              copies_per_pos=10, copies_per_other=3)
        mean = float(x_tr_raw.mean())
        std = float(x_tr_raw.std() + 1e-6)
        x_tr = spec_augment((x_tr_raw - mean) / std, rng)[..., None]

        counts = np.bincount(y_tr, minlength=len(labels))
        cw = {i: float(len(y_tr) / (len(labels) * max(1, counts[i]))) for i in range(len(labels))}

        tf.keras.backend.clear_session()
        model = build_cnn(len(labels))
        model.fit(x_tr, y_tr, batch_size=32, epochs=epochs, class_weight=cw, verbose=0, shuffle=True)

        x_val_raw = np.stack([compute_log_mel(pcm, target_len, hop) for pcm, _, _, _ in val_items])
        x_val = (x_val_raw - mean) / std
        y_val = np.array([label_map[lbl] for _, lbl, _, _ in val_items])

        p_float = model.predict(x_val[..., None], verbose=0)
        tfl_int8 = convert_int8(model, x_tr)
        p_int8, _, _ = run_tflite_int8(tfl_int8, x_val)

        y_true_all.extend(y_val.tolist())
        y_pred_float_all.extend(np.argmax(p_float, axis=1).tolist())
        y_pred_int8_all.extend(np.argmax(p_int8, axis=1).tolist())

    cm_f = confusion_matrix(y_true_all, y_pred_float_all, labels=list(range(len(labels))))
    cm_i = confusion_matrix(y_true_all, y_pred_int8_all, labels=list(range(len(labels))))
    acc_f = np.mean(np.array(y_true_all) == np.array(y_pred_float_all))
    acc_i = np.mean(np.array(y_true_all) == np.array(y_pred_int8_all))
    parity = np.mean(np.array(y_pred_float_all) == np.array(y_pred_int8_all))
    print(f"Labels: {labels}")
    print(f"CV Float Acc: {acc_f:.3f} | CV Int8 Acc: {acc_i:.3f} | Float/Int8 Parity: {parity:.3f}")
    print("CV Int8 Confusion Matrix (rows=true, cols=pred):")
    print(cm_i)
    return float(acc_i), cm_i.tolist()


def train_and_export(task: str, labels: list[str], target_len: int, hop: int, epochs: int = 38):
    items = load_dataset(target_len, hop, task)
    label_map = {l: i for i, l in enumerate(labels)}
    rng = np.random.default_rng(424242 if task == "command" else 989898)

    x_tr_raw, y_tr = prepare_train_arrays(items, label_map, target_len, hop, rng,
                                          copies_per_pos=14, copies_per_other=4)
    mean = float(x_tr_raw.mean())
    std = float(x_tr_raw.std() + 1e-6)
    x_tr = spec_augment((x_tr_raw - mean) / std, rng)[..., None]

    counts = np.bincount(y_tr, minlength=len(labels))
    cw = {i: float(len(y_tr) / (len(labels) * max(1, counts[i]))) for i in range(len(labels))}

    tf.keras.backend.clear_session()
    model = build_cnn(len(labels))
    model.fit(x_tr, y_tr, batch_size=32, epochs=epochs, class_weight=cw, verbose=0, shuffle=True)

    # Evaluate on original unaugmented clips + silence check
    x_orig_raw = np.stack([compute_log_mel(pcm, target_len, hop) for pcm, _, _, _ in items])
    x_orig = (x_orig_raw - mean) / std
    y_orig = np.array([label_map[lbl] for _, lbl, _, _ in items])

    p_float = model.predict(x_orig[..., None], verbose=0)
    tfl_int8 = convert_int8(model, x_tr)
    conv_float = tf.lite.TFLiteConverter.from_keras_model(model)
    tfl_float = conv_float.convert()

    p_int8, in_q, out_q = run_tflite_int8(tfl_int8, x_orig)
    acc_f = float(np.mean(np.argmax(p_float, axis=1) == y_orig))
    acc_i = float(np.mean(np.argmax(p_int8, axis=1) == y_orig))
    parity = float(np.mean(np.argmax(p_float, axis=1) == np.argmax(p_int8, axis=1)))
    cm_i = confusion_matrix(y_orig, np.argmax(p_int8, axis=1), labels=list(range(len(labels))))

    # Verify silence and loud non-speech noise do not trigger positive classes
    sil = make_silence_samples(20, target_len, rng)
    x_sil = (np.stack([compute_log_mel(s, target_len, hop) for s in sil]) - mean) / std
    p_sil, _, _ = run_tflite_int8(tfl_int8, x_sil)
    sil_other_rate = float(np.mean(np.argmax(p_sil, axis=1) == label_map["other"]))

    adv_rng = np.random.default_rng(777777)
    adv = make_nonspeech_negatives(60, target_len, adv_rng)
    x_adv = (np.stack([compute_log_mel(s, target_len, hop) for s in adv]) - mean) / std
    p_adv, _, _ = run_tflite_int8(tfl_int8, x_adv)
    adv_other_rate = float(np.mean(np.argmax(p_adv, axis=1) == label_map["other"]))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / f"{task}_int8.tflite").write_bytes(tfl_int8)
    (MODELS_DIR / f"{task}_float.tflite").write_bytes(tfl_float)

    print(f"\n=== FINAL {task.upper()} MODEL EXPORT ===")
    print(f"Params: {model.count_params()} | Int8 size: {len(tfl_int8)} bytes | Float size: {len(tfl_float)} bytes")
    print(f"Train-set unaugmented Float Acc: {acc_f:.3f} | Int8 Acc: {acc_i:.3f} | Parity: {parity:.3f} | Silence->other: {sil_other_rate:.3f} | NonSpeech->other: {adv_other_rate:.3f}")
    print("Unaugmented Confusion Matrix (int8):")
    print(cm_i)

    return {
        "labels": labels,
        "target_samples": target_len,
        "hop_samples": hop,
        "n_frames": N_FRAMES,
        "n_mels": N_MELS,
        "mean": mean,
        "std": std,
        "input_scale": in_q[0],
        "input_zero_point": in_q[1],
        "output_scale": out_q[0],
        "output_zero_point": out_q[1],
        "model_bytes": len(tfl_int8),
        "param_count": int(model.count_params()),
        "orig_int8_acc": acc_i,
        "orig_parity": parity,
        "silence_other_rate": sil_other_rate,
        "nonspeech_other_rate": adv_other_rate,
    }, tfl_int8


def write_esp32_header(cmd_cfg: dict, cmd_tflite: bytes) -> None:
    FW_COMMON.mkdir(parents=True, exist_ok=True)
    hex_bytes = ", ".join(f"0x{b:02x}" for b in cmd_tflite)
    wrapped = []
    tokens = hex_bytes.split(", ")
    for i in range(0, len(tokens), 16):
        wrapped.append("  " + ", ".join(tokens[i : i + 16]))
    arr_body = ",\n".join(wrapped)

    header = f"""// Auto-generated by scripts/train_kws.py. Do not edit by hand.
#pragma once
#include <stdint.h>

namespace voicekrishi {{
constexpr int kSampleRate = {SAMPLE_RATE};
constexpr int kCmdSamples = {cmd_cfg["target_samples"]};
constexpr int kCmdHop = {cmd_cfg["hop_samples"]};
constexpr int kNumFrames = {cmd_cfg["n_frames"]};
constexpr int kNumMels = {cmd_cfg["n_mels"]};
constexpr int kNumClasses = {len(cmd_cfg["labels"])};
constexpr float kFeatureMean = {cmd_cfg["mean"]:.8f}f;
constexpr float kFeatureStd = {cmd_cfg["std"]:.8f}f;
constexpr float kInputScale = {cmd_cfg["input_scale"]:.10f}f;
constexpr int kInputZeroPoint = {cmd_cfg["input_zero_point"]};
constexpr float kOutputScale = {cmd_cfg["output_scale"]:.10f}f;
constexpr int kOutputZeroPoint = {cmd_cfg["output_zero_point"]};
inline const char* const kClassNames[kNumClasses] = {{"start", "stop", "other"}};

alignas(16) const unsigned char g_command_model[] = {{
{arr_body}
}};
constexpr unsigned int g_command_model_len = {len(cmd_tflite)};
}}  // namespace voicekrishi
"""
    for directory in (FW_COMMON, FW_NODE):
        path = directory / "command_model_data.h"
        path.write_text(header)
        print(f"Wrote {path}")


def main() -> None:
    set_seeds()
    cmd_cv_acc, cmd_cv_cm = evaluate_speaker_cv("command", ["start", "stop", "other"], CMD_SAMPLES, CMD_HOP)
    wake_cv_acc, wake_cv_cm = evaluate_speaker_cv("wake", ["wake", "other"], WAKE_SAMPLES, WAKE_HOP)

    cmd_cfg, cmd_tflite = train_and_export("command", ["start", "stop", "other"], CMD_SAMPLES, CMD_HOP)
    wake_cfg, _ = train_and_export("wake", ["wake", "other"], WAKE_SAMPLES, WAKE_HOP)

    cmd_cfg["cv_int8_acc"] = cmd_cv_acc
    cmd_cfg["cv_int8_cm"] = cmd_cv_cm
    wake_cfg["cv_int8_acc"] = wake_cv_acc
    wake_cfg["cv_int8_cm"] = wake_cv_cm

    (MODELS_DIR / "model_config.json").write_text(
        json.dumps({"command": cmd_cfg, "wake": wake_cfg}, indent=2)
    )
    write_esp32_header(cmd_cfg, cmd_tflite)


if __name__ == "__main__":
    main()
