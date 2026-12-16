# Power Quality Disturbance Detection and Classification Using Deep Learning

**Author:** Arsheen Khadeeja  
**Affiliation:** GITAM University, Hyderabad

---

## Overview

An end-to-end deep learning pipeline for automated detection and classification of **Power Quality Disturbances (PQDs)** using **Short-Time Fourier Transform (STFT)** time-frequency spectrograms and a lightweight **2D Convolutional Neural Network (CNN)**.

By transforming noisy 1D waveforms directly into 2D STFT magnitude spectrograms, the CNN learns hierarchical spectral-temporal patterns automatically—eliminating manual feature engineering and achieving real-time CPU-only inference under **50 ms**.

---

## Disturbance Classes (5 Classes)

1. **Normal** — Pure sinusoidal waveform (`f0 ~ U(40 Hz, 300 Hz)`, `fs = 1000 Hz`, `T = 1.0 s`)
2. **Voltage Sag** — Short-term voltage amplitude drop (`samples 200–500`)
3. **Voltage Swell** — Short-term voltage amplitude rise (`samples 500–1000`)
4. **Harmonics** — Fundamental waveform superimposed with odd harmonic components
5. **Transient** — Momentary high-frequency voltage spike/impulse

---

## Methodology & CNN Architecture

1. **Synthetic Signal Generation:** `1,500` balanced 1D waveforms (`300` per class, `1,000` sample points each).
2. **Noise Augmentation:** Additive Gaussian white noise `x_n(t) = x(t) + 0.3 * ε(t)` (`~10 dB SNR`).
3. **STFT Spectrogram Transformation:** `nperseg = 128` yielding `65 × ~15` magnitude spectrograms, globally normalized to `[0, 1]`.
4. **Dataset Split:** `80:20` stratified split (`1,200` training / `300` test samples, `random_state = 42`).
5. **CNN Architecture:**
   - `Conv2D(16, 3×3, ReLU, same)` → `MaxPooling2D(2×1)`
   - `Conv2D(32, 3×3, ReLU, same)` → `MaxPooling2D(2×1)`
   - `Flatten()` → `Dense(64, ReLU)` → `Dense(5, Softmax)`
6. **Training:** `10` epochs with `Adam` optimizer and categorical cross-entropy loss.
7. **Real-Time Inference:** Live 1-second microphone capture at `1,000 Hz` via `sounddevice`, peak normalization, STFT computation, and instantaneous CNN classification.

---

## Results & Benchmark Comparison

| Metric / Method | Result |
| :--- | :--- |
| **Classification Accuracy (Proposed STFT + CNN)** | **95% – 98%** (300-sample held-out test set) |
| **Real-Time Inference Latency (CPU-only laptop)** | **< 50 ms** (Intel Core i5, no GPU) |
| Decision Tree (Wavelet + S-Transform) | ~90% |
| Improved SVM (VMD) | ~88% |
| ELM (S-Transform + GWO) | ~93% |

---

## Repository Structure

```text
PQD-Detection-DeepLearning/
├── src/
│   ├── pqd_dataset.py          # Synthetic 5-class signal generator, 10 dB noise & STFT pipeline
│   ├── train_cnn.py            # 2-block CNN training, evaluation & curve plotting
│   └── realtime_inference.py   # Live microphone acquisition & < 50 ms CNN inference
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Train & evaluate the CNN (generates models/pqd_cnn.keras and results/training_curves.png)
python src/train_cnn.py

# Run live microphone inference
python src/realtime_inference.py
```
