"""Train a device-mic baseline and evaluate both headset sessions as a single holdout."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io.wavfile import read
from scipy.signal import stft
from scipy.fft import dct
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1] / "data/prepared/volunteers"


def features(path):
    rate, pcm = read(path)
    assert rate == 16000 and pcm.ndim == 1
    _, _, spectrum = stft(pcm.astype(float), fs=rate, nperseg=400, noverlap=240, nfft=512)
    power = abs(spectrum) ** 2
    energy = power.sum(axis=0)
    active = np.flatnonzero(energy > energy.max() * .01)
    if len(active):
        power = power[:, active[0]:active[-1]+1]
    edges = 700 * (np.exp(np.linspace(0, np.log1p(8000/700), 28)) - 1)
    hz = np.arange(257) * rate / 512
    bands = [np.maximum(0, np.minimum((hz-a)/(b-a), (c-hz)/(c-b))) for a,b,c in zip(edges,edges[1:],edges[2:])]
    cepstra = dct(np.log(np.maximum(np.asarray(bands) @ power, 1e-5)), axis=0, norm="ortho")[1:14]
    if cepstra.shape[1] < 4:
        cepstra = np.pad(cepstra, ((0, 0), (0, 4 - cepstra.shape[1])), mode="edge")
    return np.concatenate([segment.mean(axis=1) for segment in np.array_split(cepstra, 4, axis=1)])


def main():
    rows = []
    for path in sorted(ROOT.glob("*/*/manifest.json")):
        session = json.loads(path.read_text())
        for clip in session["clips"]:
            rows.append((features(path.parent/clip["file"]), clip["label"], session["mic_reported"]))
    x = np.stack([r[0] for r in rows])
    labels = np.array([r[1] for r in rows])
    test = np.array([r[2]=="headset" for r in rows])
    print("Train and headset evaluation:", Counter(labels[~test]), Counter(labels[test]))
    for task, targets in [("command",["start","stop","other"]), ("wake",["wake","other"])]:
        y = np.where(np.isin(labels,targets),labels,"other")
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced",max_iter=1000))
        model.fit(x[~test],y[~test])
        print(task, targets, "(true rows, predicted columns)")
        print(confusion_matrix(y[test],model.predict(x[test]),labels=targets))


if __name__ == "__main__":
    main()
