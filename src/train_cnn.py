"""Train and evaluate the 2D CNN classifier on STFT spectrograms of PQD waveforms."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

from pqd_dataset import CLASSES, build_dataset


def build_cnn(input_shape, num_classes: int = 5) -> tf.keras.Model:
    """Two-block Conv2D + MaxPooling2D((2, 1)) CNN followed by Dense(64) + Softmax."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 1)),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=(2, 1)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_curves(history, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history.history["accuracy"]) + 1)

    ax1.plot(epochs, history.history["accuracy"], "bo-", label="Training Accuracy")
    ax1.plot(epochs, history.history["val_accuracy"], "rs--", label="Validation Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(epochs, history.history["loss"], "bo-", label="Training Loss")
    ax2.plot(epochs, history.history["val_loss"], "rs--", label="Validation Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    results_dir = root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train_int, y_test_int, encoder, global_max = build_dataset(
        samples_per_class=300, seed=42
    )
    y_train = to_categorical(y_train_int, num_classes=len(CLASSES))
    y_test = to_categorical(y_test_int, num_classes=len(CLASSES))

    model = build_cnn(input_shape=X_train.shape[1:], num_classes=len(CLASSES))
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=10,
        batch_size=32,
        verbose=1,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    print(f"\nTest Accuracy: {acc * 100:.2f}% | Test Loss: {loss:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_int, y_pred, target_names=encoder.classes_))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test_int, y_pred))

    model.save(models_dir / "pqd_cnn.keras")
    with open(models_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"classes": encoder.classes_.tolist(), "global_max": global_max}, f, indent=2)

    save_training_curves(history, results_dir / "training_curves.png")


if __name__ == "__main__":
    main()
