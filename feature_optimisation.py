
from pathlib import Path
import csv
import json
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

layers = tf.keras.layers
models = tf.keras.models

from sklearn.metrics import accuracy_score, f1_score

# Configuration
SEED = 42
TARGET_FRAMES = 60
EPOCHS = 50
BATCH_SIZE = 16

prepared_dir = Path("data/prepared")
result_dir = Path("results/optimisation")
model_dir = Path("models/optimisation")

result_dir.mkdir(parents=True, exist_ok=True)
model_dir.mkdir(parents=True, exist_ok=True)

# Load class mapping
with open(prepared_dir / "labels.json") as file:
    label_map = json.load(file)

NUM_CLASSES = len(label_map)


# Select the correct DCT coefficients
def dct_indices(size):

    return [
        row * 8 + column
        for row in range(size)
        for column in range(size)
    ]


# Geometry occupies the final 3 columns
geometry_indices = [64, 65, 66]


# Experimental configurations
experiments = {

    "Geometry_only":
        geometry_indices,

    "DCT_4x4":
        dct_indices(4),

    "DCT_6x6":
        dct_indices(6),

    "DCT_8x8":
        dct_indices(8),

    "DCT_4x4_Geometry":
        dct_indices(4) + geometry_indices,

    "DCT_6x6_Geometry":
        dct_indices(6) + geometry_indices,

    "DCT_8x8_Geometry":
        dct_indices(8) + geometry_indices
}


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


# Load dataset
def load_dataset(filename):

    X = []
    y = []

    with open(prepared_dir / filename) as file:

        for row in csv.DictReader(file):

            features = np.load(
                row["visual"],
                allow_pickle=False
            )

            if features.ndim != 2:
                raise ValueError("Invalid feature matrix")

            if features.shape[1] != 67:
                raise ValueError("Expected 67 features")

            if len(features) == 0:
                raise ValueError("Empty feature matrix")

            if not np.isfinite(features).all():
                raise ValueError("Invalid feature values")

            X.append(resample(features))

            y.append(
                label_map[row["label"]]
            )

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.int32)
    )


# Load training and validation datasets
X_train, y_train = load_dataset("train.csv")

X_val, y_val = load_dataset("validation.csv")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Number of classes:", NUM_CLASSES)
print("Total experiments:", len(experiments))


# Build CNN model
def build_model(training_data, feature_count):

    normalisation = layers.Normalization(
        axis=-1
    )

    normalisation.adapt(training_data)

    model = models.Sequential([

        layers.Input(
            shape=(TARGET_FRAMES, feature_count)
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

        layers.Dropout(0.3),

        layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )
    ])

    model.compile(

        optimizer="adam",

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    return model


results = []

# Run all feature experiments
for number, (name, indices) in enumerate(
    experiments.items(), start=1
):

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(SEED)

    print("\n" + "=" * 50)

    print(
        f"Experiment {number}/{len(experiments)}"
    )

    print("Configuration:", name)
    print("Number of features:", len(indices))

    # Select required features
    train_features = X_train[:, :, indices]

    val_features = X_val[:, :, indices]

    # Create model
    model = build_model(
        train_features,
        len(indices)
    )

    # Training callbacks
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

    start_time = time.perf_counter()

    # Train model
    history = model.fit(

        train_features,
        y_train,

        validation_data=(
            val_features,
            y_val
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=callbacks,

        verbose=0
    )

    training_time = (
        time.perf_counter() - start_time
    )

    # Evaluate restored model
    train_loss, train_accuracy = model.evaluate(
        train_features,
        y_train,
        verbose=0
    )

    val_loss, val_accuracy = model.evaluate(
        val_features,
        y_val,
        verbose=0
    )

    probabilities = model.predict(
        val_features,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    gap = (
        train_accuracy - val_accuracy
    ) * 100

    # Save model separately
    model.save(
        model_dir / f"{name}.keras"
    )

    result = {

        "Configuration": name,

        "Features": len(indices),

        "Training Accuracy":
            float(train_accuracy * 100),

        "Validation Accuracy":
            float(accuracy * 100),

        "Validation Loss":
            float(val_loss),

        "F1 Score":
            float(f1 * 100),

        "Generalisation Gap":
            float(gap),

        "Epochs":
            len(history.history["loss"]),

        "Parameters":
            model.count_params(),

        "Training Time":
            training_time
    }

    results.append(result)

    print(
        f"Training accuracy: "
        f"{train_accuracy*100:.2f}%"
    )

    print(
        f"Validation accuracy: "
        f"{accuracy*100:.2f}%"
    )

    print(f"Validation loss: {val_loss:.4f}")

    print(f"F1 score: {f1*100:.2f}%")

    print(f"Generalisation gap: {gap:.2f} pp")

    print(f"Training time: {training_time:.2f}s")

    # Save individual training history
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(name)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        result_dir / f"{name}_training.png",
        dpi=150
    )

    plt.close()


# Save comparison results
with open(
    result_dir / "feature_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# Rank by validation accuracy
# Prefer fewer features when accuracy ties
ranked = sorted(

    results,

    key=lambda row: (
        -row["Validation Accuracy"],
        row["Features"],
        row["Validation Loss"]
    )
)

best = ranked[0]


# Save selected configuration
best_configuration = {

    "configuration": best["Configuration"],

    "feature_count": best["Features"],

    "feature_indices":
        experiments[best["Configuration"]],

    "validation_accuracy":
        best["Validation Accuracy"],

    "validation_loss":
        best["Validation Loss"],

    "model_path": str(
        model_dir / (
            best["Configuration"] + ".keras"
        )
    )
}

with open(
    result_dir / "best_configuration.json",
    "w"
) as file:

    json.dump(
        best_configuration,
        file,
        indent=4
    )


# Generate accuracy comparison graph
names = [
    row["Configuration"].replace("_", " ")
    for row in results
]

accuracies = [
    row["Validation Accuracy"]
    for row in results
]

plt.figure(figsize=(11, 6))

bars = plt.barh(
    names,
    accuracies,
    color="steelblue"
)

for bar, accuracy in zip(bars, accuracies):

    plt.text(
        accuracy + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{accuracy:.2f}%",
        va="center"
    )

plt.xlim(0, 112)
plt.xlabel("Validation Accuracy (%)")

plt.title(
    "Visual Feature Configuration Comparison"
)

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    result_dir / "feature_comparison.png",
    dpi=200
)

plt.close()


# Feature efficiency graph
plt.figure(figsize=(10, 6))

for row in results:

    plt.scatter(
        row["Features"],
        row["Validation Accuracy"],
        s=70
    )

    plt.annotate(
        row["Configuration"],
        (
            row["Features"],
            row["Validation Accuracy"]
        ),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

plt.xlabel("Number of Features")
plt.ylabel("Validation Accuracy (%)")
plt.title("Feature Efficiency Analysis")

plt.xlim(0, 90)
plt.ylim(0, 110)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    result_dir / "feature_efficiency.png",
    dpi=200
)

plt.close()


# Final summary
print("\n===== FEATURE OPTIMISATION RESULTS =====")

for row in ranked:

    print(
        f"{row['Configuration']:22} | "
        f"Features: {row['Features']:2} | "
        f"Accuracy: "
        f"{row['Validation Accuracy']:.2f}%"
    )

print("\n===== BEST CONFIGURATION =====")

print("Configuration:", best["Configuration"])

print("Features:", best["Features"])

print(
    f"Validation accuracy: "
    f"{best['Validation Accuracy']:.2f}%"
)

print(
    f"Validation loss: "
    f"{best['Validation Loss']:.4f}"
)

print("\nOriginal models unchanged.")
print("Feature optimisation completed!")
