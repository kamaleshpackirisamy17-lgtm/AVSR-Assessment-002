
from pathlib import Path
import csv
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Configuration
TARGET_FRAMES = 60

prepared_dir = Path("data/prepared")
model_dir = Path("models")
result_dir = Path("results")

result_dir.mkdir(exist_ok=True)

# Load class labels
with open(prepared_dir / "labels.json") as file:
    label_map = json.load(file)

class_names = sorted(
    label_map, key=label_map.get
)

NUM_CLASSES = len(class_names)


# Load previously trained models
audio_model = tf.keras.models.load_model(
    model_dir / "audio_model.keras"
)

visual_model = tf.keras.models.load_model(
    model_dir / "visual_model.keras"
)

print("Audio model loaded")
print("Visual model loaded")


# Temporal resampling
def resample(features):

    old_positions = np.linspace(
        0, 1, len(features)
    )

    new_positions = np.linspace(
        0, 1, TARGET_FRAMES
    )

    output = np.column_stack([
        np.interp(
            new_positions,
            old_positions,
            features[:, column]
        )
        for column in range(features.shape[1])
    ])

    return output.astype(np.float32)


# Load paired audio and visual samples
def load_dataset(filename):

    audio_data = []
    visual_data = []
    labels = []

    with open(prepared_dir / filename) as file:

        reader = csv.DictReader(file)

        for row in reader:

            audio = np.load(
                row["audio"],
                allow_pickle=False
            ).T

            visual = np.load(
                row["visual"],
                allow_pickle=False
            )

            audio_data.append(
                resample(audio)
            )

            visual_data.append(
                resample(visual)
            )

            labels.append(
                label_map[row["label"]]
            )

    return (
        np.array(audio_data, dtype=np.float32),
        np.array(visual_data, dtype=np.float32),
        np.array(labels, dtype=np.int32)
    )


# Load validation dataset
A_val, V_val, y_val = load_dataset(
    "validation.csv"
)

# Get validation probabilities
audio_val = audio_model.predict(
    A_val, verbose=0
)

visual_val = visual_model.predict(
    V_val, verbose=0
)

if audio_val.shape != visual_val.shape:
    raise ValueError("Model output shapes do not match")

if audio_val.shape[1] != NUM_CLASSES:
    raise ValueError("Class count mismatch")


# Find best fusion weight
weights = np.linspace(0, 1, 11)

weight_results = []

best_weight = 0.5
best_accuracy = -1

print("\n===== FUSION WEIGHT OPTIMISATION =====")

for weight in weights:

    combined = (
        weight * audio_val
        + (1 - weight) * visual_val
    )

    predictions = np.argmax(
        combined, axis=1
    )

    accuracy = accuracy_score(
        y_val, predictions
    )

    weight_results.append({
        "audio_weight": float(weight),
        "visual_weight": float(1 - weight),
        "validation_accuracy": float(accuracy)
    })

    print(
        f"Audio: {weight:.1f} | "
        f"Visual: {1-weight:.1f} | "
        f"Validation: {accuracy*100:.2f}%"
    )

    # Prefer balanced fusion when scores tie
    if (
        accuracy > best_accuracy
        or (
            accuracy == best_accuracy
            and abs(weight - 0.5)
            < abs(best_weight - 0.5)
        )
    ):
        best_accuracy = accuracy
        best_weight = float(weight)


# Save weight optimisation results
with open(
    result_dir / "fusion_weights.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "audio_weight",
            "visual_weight",
            "validation_accuracy"
        ]
    )

    writer.writeheader()
    writer.writerows(weight_results)


# Load unseen testing dataset
A_test, V_test, y_test = load_dataset(
    "test.csv"
)

# Individual model predictions
audio_probabilities = audio_model.predict(
    A_test, verbose=0
)

visual_probabilities = visual_model.predict(
    V_test, verbose=0
)


# Weighted late fusion
fusion_probabilities = (
    best_weight * audio_probabilities
    + (1 - best_weight) * visual_probabilities
)


# Final predictions
audio_predictions = np.argmax(
    audio_probabilities, axis=1
)

visual_predictions = np.argmax(
    visual_probabilities, axis=1
)

fusion_predictions = np.argmax(
    fusion_probabilities, axis=1
)


# Calculate accuracy
audio_accuracy = accuracy_score(
    y_test, audio_predictions
)

visual_accuracy = accuracy_score(
    y_test, visual_predictions
)

fusion_accuracy = accuracy_score(
    y_test, fusion_predictions
)


# Save fusion probabilities
np.save(
    result_dir / "fusion_probabilities.npy",
    fusion_probabilities
)


# Save final results
results = {

    "fusion_method": "Weighted Late Fusion",

    "audio_weight": best_weight,

    "visual_weight": 1 - best_weight,

    "validation_accuracy": float(best_accuracy),

    "testing_samples": len(y_test),

    "audio_accuracy": float(audio_accuracy),

    "visual_accuracy": float(visual_accuracy),

    "fusion_accuracy": float(fusion_accuracy),

    "fusion_correct": int(
        np.sum(fusion_predictions == y_test)
    ),

    "fusion_incorrect": int(
        np.sum(fusion_predictions != y_test)
    )
}

with open(
    result_dir / "fusion_results.json", "w"
) as file:

    json.dump(results, file, indent=4)


# Classification report
report = classification_report(

    y_test,
    fusion_predictions,

    labels=list(range(NUM_CLASSES)),

    target_names=class_names,

    zero_division=0
)

(result_dir / "fusion_report.txt").write_text(
    report
)


# Accuracy comparison graph
model_names = [
    "Audio-only",
    "Visual-only",
    "Audio-Visual"
]

accuracies = [
    audio_accuracy * 100,
    visual_accuracy * 100,
    fusion_accuracy * 100
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    model_names,
    accuracies,
    color=["steelblue", "orange", "seagreen"]
)

for bar, value in zip(bars, accuracies):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.ylim(0, 110)

plt.ylabel("Test Accuracy (%)")
plt.title("Speech Recognition Model Comparison")
plt.tight_layout()

plt.savefig(
    result_dir / "model_comparison.png",
    dpi=150
)

plt.close()


# Fusion weight optimisation graph
plt.figure(figsize=(9, 5))

plt.plot(
    weights,
    [
        row["validation_accuracy"] * 100
        for row in weight_results
    ],
    marker="o"
)

plt.xlabel("Audio Weight")
plt.ylabel("Validation Accuracy (%)")
plt.title("Fusion Weight Optimisation")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    result_dir / "fusion_optimisation.png",
    dpi=150
)

plt.close()


# Fusion confusion matrix
cm = confusion_matrix(

    y_test,
    fusion_predictions,

    labels=list(range(NUM_CLASSES))
)

fig, ax = plt.subplots(
    figsize=(12, 10)
)

display = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90
)

plt.title("Audio-Visual Confusion Matrix")
plt.tight_layout()

plt.savefig(
    result_dir / "fusion_confusion_matrix.png",
    dpi=150
)

plt.close()


# Final summary
print("\n===== AUDIO-VISUAL FUSION RESULTS =====")

print(f"Best audio weight: {best_weight:.2f}")

print(
    f"Best visual weight: "
    f"{1-best_weight:.2f}"
)

print(f"Testing samples: {len(y_test)}")

print(
    f"Audio-only accuracy: "
    f"{audio_accuracy*100:.2f}%"
)

print(
    f"Visual-only accuracy: "
    f"{visual_accuracy*100:.2f}%"
)

print(
    f"Audio-Visual accuracy: "
    f"{fusion_accuracy*100:.2f}%"
)

print("Correct predictions:", results["fusion_correct"])

print("Incorrect predictions:", results["fusion_incorrect"])

print("\nAudio-Visual Fusion completed!")

