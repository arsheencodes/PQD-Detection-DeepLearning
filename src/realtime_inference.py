"""Real-time microphone-based PQD inference using STFT spectrograms and the trained CNN."""

import json
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import tensorflow as tf

from pqd_dataset import compute_stft_spectrogram


def main():
    root = Path(__file__).resolve().parent.parent
    model_path = root / "models" / "pqd_cnn.keras"
    meta_path = root / "models" / "metadata.json"

    model = tf.keras.models.load_model(model_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    classes = meta["classes"]
    fs = 1000
    duration = 1.0

    print("Press ENTER to record 1 second of audio (Ctrl+C to quit)...")
    while True:
        input()
        print("Recording...")
        audio = sd.rec(int(fs * duration), samplerate=fs, channels=1, dtype="float32")
        sd.wait()
        signal = audio.flatten()

        t0 = time.perf_counter()
        peak = float(np.max(np.abs(signal)))
        if peak > 0:
            signal = signal / peak
        spec = compute_stft_spectrogram(signal, fs=fs, nperseg=128)
        spec_max = float(np.max(spec))
        if spec_max > 0:
            spec = spec / spec_max

        probs = model.predict(spec[None, ..., None], verbose=0)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(np.argmax(probs))

        print(
            f"Predicted Disturbance: {classes[pred_idx]} "
            f"(confidence={probs[pred_idx]:.4f}, inference_latency={latency_ms:.2f} ms)"
        )


if __name__ == "__main__":
    main()
