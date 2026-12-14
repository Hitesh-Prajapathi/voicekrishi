"""Benchmark saved command exports and run a paired speaker-group experiment."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

from train_kws import (ROOT, build_cnn, convert_int8, load_dataset, prepare_train_arrays,
                       set_seeds, spec_augment, CMD_SAMPLES, CMD_HOP, compute_log_mel)

LABELS = ["start", "stop", "other"]


def measure(model, features, repeats):
    interpreter = tf.lite.Interpreter(model_content=model, num_threads=1)
    interpreter.allocate_tensors()
    src = interpreter.get_input_details()[0]
    dst = interpreter.get_output_details()[0]
    inputs = features[..., None].astype(src["dtype"])
    if src["dtype"] == np.int8:
        scale, zero = src["quantization"]
        inputs = np.clip(np.rint(features[..., None] / scale) + zero, -128, 127).astype(np.int8)
    for sample in inputs[:10]:
        interpreter.set_tensor(src["index"], sample[None])
        interpreter.invoke()
    latency, prediction = [], []
    for repeat in range(repeats):
        for sample in inputs:
            interpreter.set_tensor(src["index"], sample[None])
            start = time.perf_counter_ns()
            interpreter.invoke()
            latency.append((time.perf_counter_ns() - start) / 1e6)
            if repeat == 0:
                prediction.append(int(interpreter.get_tensor(dst["index"]).argmax()))
    return prediction, latency


def summary(y, predictions, latency):
    return dict(correct=int(np.sum(np.asarray(y) == predictions)), count=len(y),
                median_ms=float(np.median(latency)), p95_ms=float(np.percentile(latency, 95)),
                confusion=confusion_matrix(y, predictions, labels=range(3)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "submission/benchmark.json")
    args = parser.parse_args()
    set_seeds()
    items = load_dataset(CMD_SAMPLES, CMD_HOP, "command")
    volunteer = [row for row in items if row[3]]
    public = [row for row in items if not row[3]]
    label_map = {name: i for i, name in enumerate(LABELS)}
    features = np.stack([compute_log_mel(row[0], CMD_SAMPLES, CMD_HOP) for row in volunteer])
    y = np.asarray([label_map[row[1]] for row in volunteer])
    groups = [row[2] for row in volunteer]
    cfg = json.loads((ROOT / "models/model_config.json").read_text())["command"]
    saved = {}
    for form in ("float", "int8"):
        model = (ROOT / f"models/command_{form}.tflite").read_bytes()
        predicted, latency = measure(model, (features - cfg["mean"]) / cfg["std"], 10)
        saved[form] = dict(bytes=len(model), **summary(y, predicted, latency))
    result = dict(labels=LABELS, saved_exports_known_speakers=saved, tensorflow=tf.__version__)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    all_true, all_pred = [], {"float": [], "int8": []}
    elapsed, sizes = {"float": [], "int8": []}, {"float": [], "int8": []}
    for fold, (train, test) in enumerate(GroupKFold(3).split(features, y, groups), 1):
        rng = np.random.default_rng(2548525 + fold)
        train_x, train_y = prepare_train_arrays([volunteer[i] for i in train] + public,
                                               label_map, CMD_SAMPLES, CMD_HOP, rng)
        mean, std = train_x.mean(), train_x.std() + 1e-6
        train_x = spec_augment((train_x - mean) / std, rng)[..., None]
        tf.keras.backend.clear_session()
        cnn = build_cnn(3)
        counts = np.bincount(train_y, minlength=3)
        weights = {i: len(train_y) / (3 * int(n)) for i, n in enumerate(counts)}
        cnn.fit(train_x, train_y, epochs=args.epochs, batch_size=32, class_weight=weights, verbose=0)
        exports = {"float": tf.lite.TFLiteConverter.from_keras_model(cnn).convert(),
                   "int8": convert_int8(cnn, train_x)}
        all_true.extend(y[test].tolist())
        for form, model in exports.items():
            predicted, latency = measure(model, (features[test] - mean) / std, 5)
            all_pred[form].extend(predicted)
            elapsed[form].extend(latency)
            sizes[form].append(len(model))
        print(f"Finished fold {fold}", flush=True)
    result["paired_group_cv"] = dict(folds=3, epochs=args.epochs, speaker_groups=len(set(groups)),
        **{k: dict(fold_bytes=sizes[k], **summary(all_true, all_pred[k], elapsed[k])) for k in sizes})
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
