
from pathlib import Path
import csv
import json
import time

import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score

# Configuration
SEED = 42
SAMPLE_RATE = 16000
N_MFCC = 13
N_FFT = 400
HOP_LENGTH = 160
TARGET_FRAMES = 60

SNR_LEVELS = [None, 20, 10, 5, 0, -5]
REPEATS = 3

rng = np.random.default_rng(SEED)

prepared_dir = Path("data/prepared")
result_dir = Path("results")

result_dir.mkdir(exist_ok=True)

# Load trained models
audio_model = tf.keras.models.load_model(
    "models/audio_model.keras"
)

visual_model = tf.keras.models.load_model(
    "models/visual_model.keras"
)

# Load class mapping
with open(prepared_dir / "labels.json") as file:
    label_map = json.load(file)

# Load previously selected fusion weight
with open(result_dir / "fusion_results.json") as file:
    fusion_results = json.load(file)

audio_weight = fusion_results["audio_weight"]
visual_weight = 1 - audio_weight

print("Audio weight:", audio_weight)
print("Visual weight:", visual_weight)

# Load test dataset
with open(prepared_dir / "test.csv") as file:
    samples = list(csv.DictReader(file))

y_test = np.array([
    label_map[row["label"]]
    for row in samples
])

print("Testing samples:", len(samples))


# Temporal resampling
def resample(features):

    old_positions = np.linspace(
        0, 1, len(features)
    )

    new_positions = np.linspace(
        0, 1, TARGET_FRAMES
    )

    return np.column_stack([
        np.interp(
            new_positions,
            old_positions,
            features[:, column]
        )
        for column in range(features.shape[1])
    ]).astype(np.float32)


# Add Gaussian white noise

def generate_pink_noise(length):

    white_noise = rng.normal(0, 1, length)

    spectrum = np.fft.rfft(white_noise)

    frequencies = np.fft.rfftfreq(
        length,
        d=1 / SAMPLE_RATE
    )

    scaling = np.zeros_like(frequencies)

    scaling[1:] = (
        1 / np.sqrt(frequencies[1:])
    )

    pink_noise = np.fft.irfft(
        spectrum * scaling,
        n=length
    )

    pink_noise -= np.mean(pink_noise)

    pink_noise /= max(
        np.std(pink_noise), 1e-8
    )

    return pink_noise

def add_noise(signal, snr_db, base_noise):

    if snr_db is None:
        return signal.copy()

    signal_power = np.mean(
        signal.astype(np.float64) ** 2
    )

    noise_power = np.mean(base_noise ** 2)

    if signal_power <= 0 or noise_power <= 0:
        raise ValueError("Invalid signal or noise power")

    target_noise_power = (
        signal_power / (10 ** (snr_db / 10))
    )

    scaled_noise = base_noise * np.sqrt(
        target_noise_power / noise_power
    )

    noisy_signal = signal + scaled_noise

    return noisy_signal.astype(np.float32)


# Extract MFCC from audio signal
def extract_mfcc(signal):

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    return resample(mfcc.T)


# Load visual features and original WAV files
visual_data = []
original_audio = []

for row in samples:

    visual = np.load(
        row["visual"],
        allow_pickle=False
    )

    visual_data.append(resample(visual))

    audio_path = (
        Path("data/audio")
        / Path(row["sample"]).with_suffix(".wav")
    )

    signal, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    original_audio.append(signal)

visual_data = np.array(
    visual_data,
    dtype=np.float32
)

# Visual predictions remain unchanged
visual_probabilities = visual_model.predict(
    visual_data,
    verbose=0
)

visual_predictions = np.argmax(
    visual_probabilities,
    axis=1
)

visual_accuracy = accuracy_score(
    y_test,
    visual_predictions
)

# Reproducible noise realisations
noise_bank = [
    [
        generate_pink_noise(len(signal))
        for signal in original_audio
    ]
    for _ in range(REPEATS)
]

results = []
detailed_results = []

start_time = time.perf_counter()

# Test each SNR condition
for snr in SNR_LEVELS:

    condition = (
        "Clean" if snr is None
        else f"{snr} dB"
    )

    print(f"\nTesting: {condition}")

    audio_scores = []
    fusion_scores = []

    repeat_count = 1 if snr is None else REPEATS

    for repeat in range(repeat_count):

        audio_data = []

        for index, signal in enumerate(original_audio):

            noisy_signal = add_noise(
                signal,
                snr,
                noise_bank[repeat][index]
            )

            audio_data.append(
                extract_mfcc(noisy_signal)
            )

        audio_data = np.array(
            audio_data,
            dtype=np.float32
        )

        # Audio predictions
        audio_probabilities = audio_model.predict(
            audio_data,
            verbose=0
        )

        audio_predictions = np.argmax(
            audio_probabilities,
            axis=1
        )

        # Weighted late fusion
        fusion_probabilities = (
            audio_weight * audio_probabilities
            + visual_weight * visual_probabilities
        )

        fusion_predictions = np.argmax(
            fusion_probabilities,
            axis=1
        )

        audio_accuracy = accuracy_score(
            y_test,
            audio_predictions
        )

        fusion_accuracy = accuracy_score(
            y_test,
            fusion_predictions
        )

        audio_scores.append(audio_accuracy)
        fusion_scores.append(fusion_accuracy)

        detailed_results.append({
            "condition": condition,
            "repeat": repeat + 1,
            "audio_accuracy": audio_accuracy * 100,
            "visual_accuracy": visual_accuracy * 100,
            "fusion_accuracy": fusion_accuracy * 100
        })

    result = {
        "condition": condition,
        "audio_accuracy": float(np.mean(audio_scores) * 100),
        "visual_accuracy": float(visual_accuracy * 100),
        "fusion_accuracy": float(np.mean(fusion_scores) * 100),
        "audio_std": float(np.std(audio_scores) * 100),
        "fusion_std": float(np.std(fusion_scores) * 100)
    }

    results.append(result)

    print(
        f"Audio-only: "
        f"{result['audio_accuracy']:.2f}%"
    )

    print(
        f"Visual-only: "
        f"{result['visual_accuracy']:.2f}%"
    )

    print(
        f"Audio-Visual: "
        f"{result['fusion_accuracy']:.2f}%"
    )

# Save average results
with open(
    result_dir / "pink_noise_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

# Save individual experiment results
with open(
    result_dir / "pink_noise_trials.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(detailed_results[0].keys())
    )

    writer.writeheader()
    writer.writerows(detailed_results)

# Generate comparison graph
conditions = [
    row["condition"] for row in results
]

audio_values = [
    row["audio_accuracy"] for row in results
]

visual_values = [
    row["visual_accuracy"] for row in results
]

fusion_values = [
    row["fusion_accuracy"] for row in results
]

plt.figure(figsize=(10, 6))

plt.plot(
    conditions,
    audio_values,
    marker="o",
    linewidth=2,
    label="Audio-only"
)

plt.plot(
    conditions,
    visual_values,
    marker="s",
    linewidth=2,
    label="Visual-only"
)

plt.plot(
    conditions,
    fusion_values,
    marker="^",
    linewidth=2,
    label="Audio-Visual"
)

plt.xlabel("Signal-to-Noise Ratio")
plt.ylabel("Recognition Accuracy (%)")

plt.title(
    "Speech Recognition Under Pink Noise"
)

plt.ylim(0, 105)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    result_dir / "pink_noise_comparison.png",
    dpi=200
)

plt.close()

elapsed = time.perf_counter() - start_time

# Final summary
print("\n===== NOISE TESTING SUMMARY =====")

for row in results:

    print(
        f"{row['condition']:8} | "
        f"Audio: {row['audio_accuracy']:.2f}% | "
        f"Visual: {row['visual_accuracy']:.2f}% | "
        f"Fusion: {row['fusion_accuracy']:.2f}%"
    )

print(f"\nProcessing time: {elapsed:.2f}s")
print("Noise testing completed!")
