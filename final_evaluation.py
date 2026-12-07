
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

result_dir = Path("results")
prepared_dir = Path("data/prepared")

# Load class labels
with open(prepared_dir / "labels.json") as file:
    label_map = json.load(file)

# Load actual test labels
with open(prepared_dir / "test.csv") as file:
    samples = list(csv.DictReader(file))

y_test = np.array([
    label_map[row["label"]]
    for row in samples
])

# Load prediction probabilities
model_files = {
    "Audio-only": "audio_probabilities.npy",
    "Visual-only": "visual_probabilities.npy",
    "Audio-Visual": "fusion_probabilities.npy"
}

results = []

print("===== FINAL PERFORMANCE EVALUATION =====")
print("Testing samples:", len(y_test))

for model_name, filename in model_files.items():

    probabilities = np.load(
        result_dir / filename,
        allow_pickle=False
    )

    expected_shape = (
        len(y_test), len(label_map)
    )

    if probabilities.shape != expected_shape:
        raise ValueError(
            f"{model_name}: Incorrect prediction shape"
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"{model_name}: Invalid probabilities"
        )

    predictions = np.argmax(
        probabilities, axis=1
    )

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    correct = int(
        np.sum(predictions == y_test)
    )

    incorrect = len(y_test) - correct

    results.append({
        "Model": model_name,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "Correct": correct,
        "Incorrect": incorrect
    })

    print(f"\nModel: {model_name}")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Precision: {precision*100:.2f}%")
    print(f"Recall: {recall*100:.2f}%")
    print(f"F1 Score: {f1*100:.2f}%")
    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)


# Save final evaluation CSV
with open(
    result_dir / "final_evaluation.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# Compare all evaluation metrics
names = [row["Model"] for row in results]

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

x = np.arange(len(names))
width = 0.19

fig, ax = plt.subplots(figsize=(12, 6))

for index, metric in enumerate(metrics):

    values = [
        row[metric] for row in results
    ]

    bars = ax.bar(
        x + (index - 1.5) * width,
        values,
        width,
        label=metric
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylim(0, 115)

ax.set_ylabel("Performance (%)")
ax.set_title("Final Model Performance Comparison")
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    result_dir / "final_metrics_comparison.png",
    dpi=200
)

plt.close()


# Correct and incorrect predictions
correct_values = [
    row["Correct"] for row in results
]

incorrect_values = [
    row["Incorrect"] for row in results
]

plt.figure(figsize=(9, 6))

plt.bar(
    names,
    correct_values,
    label="Correct",
    color="seagreen"
)

plt.bar(
    names,
    incorrect_values,
    bottom=correct_values,
    label="Incorrect",
    color="indianred"
)

plt.ylabel("Number of Predictions")
plt.title("Correct vs Incorrect Predictions")
plt.legend()
plt.tight_layout()

plt.savefig(
    result_dir / "prediction_comparison.png",
    dpi=200
)

plt.close()


# Calculate fusion improvements
audio_accuracy = results[0]["Accuracy"]
visual_accuracy = results[1]["Accuracy"]
fusion_accuracy = results[2]["Accuracy"]

audio_improvement = (
    fusion_accuracy - audio_accuracy
)

visual_improvement = (
    fusion_accuracy - visual_accuracy
)

print("\n===== FUSION IMPROVEMENT =====")

print(
    f"Compared with audio-only: "
    f"{audio_improvement:+.2f} percentage points"
)

print(
    f"Compared with visual-only: "
    f"{visual_improvement:+.2f} percentage points"
)


# Load acoustic noise results
noise_file = result_dir / "noise_results.csv"

if noise_file.exists():

    with open(noise_file) as file:
        noise_results = list(csv.DictReader(file))

    print("\n===== NOISE PERFORMANCE =====")

    for row in noise_results:

        audio = float(row["audio_accuracy"])
        visual = float(row["visual_accuracy"])
        fusion = float(row["fusion_accuracy"])

        improvement = fusion - audio

        print(
            f"{row['condition']:8} | "
            f"Audio: {audio:.2f}% | "
            f"Visual: {visual:.2f}% | "
            f"Fusion: {fusion:.2f}% | "
            f"Gain: {improvement:+.2f} pp"
        )

else:
    print("\nNoise results not found.")


print("\nFinal evaluation completed!")
print("Results saved in results folder.")
