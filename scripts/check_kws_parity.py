"""Compare native C++ firmware features with Python on the same prepared clips."""
import argparse
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from kws_features import extract_active_window, load_pcm16
from test_esp32 import ROOT, host_infer, load_host_interpreter

DRIVER = r"""
#include <cstdio>
#include "mel_features.h"
#include "command_model_data.h"
using namespace voicekrishi;
int main() {
  MelExtractor mel;
  int16_t pcm[kCmdSamples];
  int8_t output[kNumFrames * kNumMels];
  while (fread(pcm, sizeof(int16_t), kCmdSamples, stdin) == kCmdSamples) {
    mel.extractInt8(pcm, kCmdSamples, kCmdHop, kNumFrames, kNumMels, kFeatureMean,
                   kFeatureStd, kInputScale, kInputZeroPoint, output);
    if (fwrite(output, sizeof(output), 1, stdout) != 1) return 1;
  }
}
"""


def infer_quantized(interp, features):
    tensor = interp.get_input_details()[0]
    interp.set_tensor(tensor["index"], features.reshape(tensor["shape"]))
    interp.invoke()
    return interp.get_tensor(interp.get_output_details()[0]["index"])[0]


def decision(scores, config):
    scores = (scores.astype(float) - config["output_zero_point"]) * config["output_scale"]
    order = np.argsort(-scores, kind="stable")
    best, second = order[:2]
    if best < 2 and scores[best] >= 0.55 and scores[best] - scores[second] >= 0.20:
        return int(best)
    return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    firmware = ROOT / "firmware/voicekrishi_node"
    header = (firmware / "command_model_data.h").read_text()
    embedded = bytes(int(x, 16) for x in re.findall(r"0x([0-9a-f]{2})", header))
    assert embedded == (ROOT / "models/command_int8.tflite").read_bytes(), "Stale embedded model"
    paths = sorted((ROOT / "data/prepared").rglob("*.wav"))
    if not paths:
        raise SystemExit("No prepared WAVs")
    interp, config = load_host_interpreter("command")
    windows = [extract_active_window(load_pcm16(p), config["target_samples"]) for p in paths]
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "check.cpp"
        source.write_text(DRIVER)
        runner = Path(tmp) / "check"
        subprocess.run([args.cxx, "-std=c++17", "-O2", "-I", str(firmware),
                        str(source), "-o", str(runner)], check=True)
        native = subprocess.run([str(runner)], check=True, capture_output=True,
                                input=np.asarray(windows, dtype="<i2").tobytes()).stdout
    vectors = np.frombuffer(native, dtype=np.int8).reshape(len(paths), -1)
    diffs = Counter()
    changes = []
    for path, win, cxx in zip(paths, windows, vectors, strict=True):
        _, python = host_infer(interp, config, win, config["hop_samples"])
        delta = np.abs(cxx.astype(int) - python.astype(int))
        diffs.update(delta.tolist())
        if decision(infer_quantized(interp, python), config) != decision(infer_quantized(interp, cxx), config):
            changes.append(path.relative_to(ROOT))
    print(f"{len(paths)} clips, {sum(diffs.values())} input values, max difference {max(diffs)} int8 steps")
    print(f"{diffs[0]} exact values, {len(changes)} decision mismatches")
    for path in changes:
        print(path)
    if changes or max(diffs) > 1:
        raise SystemExit("Feature parity check failed")


if __name__ == "__main__":
    main()
