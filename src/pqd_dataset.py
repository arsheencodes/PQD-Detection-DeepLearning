"""Synthetic Power Quality Disturbance (PQD) dataset generation and STFT preprocessing."""

import numpy as np
from scipy.signal import stft
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

CLASSES = ["Normal", "Sag", "Swell", "Harmonics", "Transient"]


def generate_pqd_signal(label: str, fs: int = 1000, duration: float = 1.0, rng=None) -> np.ndarray:
    """Generate one synthetic 1-second PQD waveform at fs=1000 Hz with f0 ~ U(40, 300) Hz."""
    if rng is None:
        rng = np.random.default_rng()

    n_samples = int(fs * duration)
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    f0 = rng.uniform(40.0, 300.0)
    base = np.sin(2.0 * np.pi * f0 * t)
    signal = base.copy()

    if label == "Normal":
        pass
    elif label == "Sag":
        signal[200:500] *= rng.uniform(0.3, 0.7)
    elif label == "Swell":
        signal[500:1000] *= rng.uniform(1.3, 1.8)
    elif label == "Harmonics":
        signal = (
            base
            + rng.uniform(0.2, 0.4) * np.sin(2.0 * np.pi * 3.0 * f0 * t)
            + rng.uniform(0.1, 0.3) * np.sin(2.0 * np.pi * 5.0 * f0 * t)
        )
    elif label == "Transient":
        idx = int(rng.integers(20, 180))
        width = 20
        burst_t = np.arange(width) / fs
        signal[idx : idx + width] += rng.uniform(1.2, 2.0) * np.exp(-burst_t * 250.0) * np.sin(2.0 * np.pi * 450.0 * burst_t)
    else:
        raise ValueError(f"Unknown PQD class: {label}")

    return signal.astype(np.float32)


def add_gaussian_noise(signal: np.ndarray, noise_std: float = 0.3, rng=None) -> np.ndarray:
    """Add Gaussian white noise x_n(t) = x(t) + 0.3 * eps(t) (~10 dB SNR)."""
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.normal(0.0, 1.0, size=signal.shape).astype(np.float32)
    return signal + noise_std * noise


def compute_stft_spectrogram(signal: np.ndarray, fs: int = 1000, nperseg: int = 128) -> np.ndarray:
    """Compute |STFT(f, t)| magnitude spectrogram (65 x ~15)."""
    _, _, zxx = stft(signal, fs=fs, nperseg=nperseg)
    return np.abs(zxx).astype(np.float32)


def build_dataset(samples_per_class: int = 300, seed: int = 42):
    """Build balanced 1,500-sample PQD spectrogram dataset with 80:20 stratified split."""
    rng = np.random.default_rng(seed)
    specs, labels = [], []

    for cls in CLASSES:
        for _ in range(samples_per_class):
            clean = generate_pqd_signal(cls, rng=rng)
            noisy = add_gaussian_noise(clean, noise_std=0.3, rng=rng)
            specs.append(compute_stft_spectrogram(noisy))
            labels.append(cls)

    X = np.asarray(specs, dtype=np.float32)
    global_max = float(np.max(X))
    if global_max > 0:
        X /= global_max
    X = X[..., np.newaxis]  # (N, 65, 17/15, 1)

    encoder = LabelEncoder()
    y_int = encoder.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_int, test_size=0.20, stratify=y_int, random_state=seed
    )
    return X_train, X_test, y_train, y_test, encoder, global_max
