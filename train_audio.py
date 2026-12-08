
from pathlib import Path
import csv
import json
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

layers = tf.keras.layers
models = tf.keras.models

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Configuration
SEED = 42
TARGET_FRAMES = 60
FEATURE_COUNT = 13
EPOCHS = 50
BATCH_SIZE = 16

tf.keras.utils.set_random_seed(SEED)

prepared_dir = Path("data/prepared")
model_dir = Path("models")
result_dir = Path("results")

model_dir.mkdir(exist_ok=True)
result_dir.mkdir(exist_ok=True)

# Load labels
with open(prepared_dir / "labels.json") as file:
    label_map = json.load(file)

class_names = sorted(
    label_map, key=label_map.get
)

NUM_CLASSES = len(class_names)


# Convert MFCC to fixed-length sequences
def resample(features):

    # Convert (13, frames) to (frames, 13)
    features = features.T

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
        for column in range(FEATURE_COUNT)
    ])

    return output.astype(np.float32)


# Load dataset
def load_dataset(filename):

    X = []
    y = []

    with open(prepared_dir / filename) as file:

        reader = csv.DictReader(file)

        for row in reader:

            features = np.load(
                row["audio"],
                allow_pickle=False
            )

            X.append(resample(features))
            y.append(label_map[row["label"]])

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.int32)
    )


# Load the same dataset splits
X_train, y_train = load_dataset("train.csv")

X_val, y_val = load_dataset("validation.csv")

X_test, y_test = load_dataset("test.csv")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)
print("Number of classes:", NUM_CLASSES)


# Normalisation using training data
normalisation = layers.Normalization(axis=-1)

normalisation.adapt(X_train)


# Build audio CNN model
model = models.Sequential([

    layers.Input(
        shape=(TARGET_FRAMES, FEATURE_COUNT)
    ),

    normalisation,

    layers.Conv1D(
        64, 3,
        padding="same",
        activation="relu"
    ),

    layers.MaxPooling1D(2),

    layers.Conv1D(
        128, 3,
        padding="same",
        activation="relu"
    ),

    layers.GlobalAveragePooling1D(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.4),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# Compile model
model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

model.summary()


# Prevent excessive training
callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4
    )
]


# Train model
start_time = time.perf_counter()

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=callbacks,

    verbose=1
)

training_time = (
    time.perf_counter() - start_time
)


# Test model
test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=0
)

probabilities = model.predict(
    X_test, verbose=0
)

predictions = np.argmax(
    probabilities, axis=1
)

accuracy = accuracy_score(
    y_test, predictions
)


# Save model
model.save(
    model_dir / "audio_model.keras"
)


# Save probabilities for fusion
np.save(
    result_dir / "audio_probabilities.npy",
    probabilities
)

validation_probabilities = model.predict(
    X_val, verbose=0
)

np.save(
    result_dir / "audio_validation_probabilities.npy",
    validation_probabilities
)


# Classification report
report = classification_report(

    y_test,
    predictions,

    labels=list(range(NUM_CLASSES)),

    target_names=class_names,

    zero_division=0
)

(result_dir / "audio_report.txt").write_text(
    report
)


# Training accuracy and loss graph
fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

axes[0].plot(
    history.history["accuracy"],
    label="Training"
)

axes[0].plot(
    history.history["val_accuracy"],
    label="Validation"
)

axes[0].set_title("Audio Model Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(
    history.history["loss"],
    label="Training"
)

axes[1].plot(
    history.history["val_loss"],
    label="Validation"
)

axes[1].set_title("Audio Model Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    result_dir / "audio_training.png",
    dpi=150
)

plt.close()


# Confusion matrix
cm = confusion_matrix(

    y_test,
    predictions,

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

plt.title("Audio-only Confusion Matrix")
plt.tight_layout()

plt.savefig(
    result_dir / "audio_confusion_matrix.png",
    dpi=150
)

plt.close()


# Save numerical results
results = {

    "model": "Audio-only CNN",

    "training_samples": len(X_train),

    "validation_samples": len(X_val),

    "testing_samples": len(X_test),

    "features_per_frame": FEATURE_COUNT,

    "target_frames": TARGET_FRAMES,

    "epochs_completed": len(
        history.history["loss"]
    ),

    "test_accuracy": float(accuracy),

    "test_loss": float(test_loss),

    "training_time_seconds": training_time
}

with open(
    result_dir / "audio_results.json", "w"
) as file:

    json.dump(results, file, indent=4)


# Final summary
print("\n===== AUDIO MODEL RESULTS =====")

print("Training samples:", len(X_train))

print("Validation samples:", len(X_val))

print("Testing samples:", len(X_test))

print(f"Test accuracy: {accuracy * 100:.2f}%")

print(f"Test loss: {test_loss:.4f}")

print(f"Training time: {training_time:.2f}s")

print("Model saved successfully!")

print("Audio-only training completed!")
