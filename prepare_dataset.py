
from pathlib import Path
import numpy as np
import csv
import json
from collections import Counter
from sklearn.model_selection import train_test_split

# Dataset paths
audio_dir = Path("features/audio")
visual_dir = Path("features/visual")

output_dir = Path("data/prepared")
output_dir.mkdir(parents=True, exist_ok=True)

SEED = 42

# Find matching feature files
audio_files = {
    p.relative_to(audio_dir): p
    for p in audio_dir.rglob("*.npy")
    if p.parent != audio_dir
}

visual_files = {
    p.relative_to(visual_dir): p
    for p in visual_dir.rglob("*.npy")
    if p.parent != visual_dir
}

matched = sorted(
    audio_files.keys() & visual_files.keys()
)

print("Audio files:", len(audio_files))
print("Visual files:", len(visual_files))
print("Matched samples:", len(matched))

print(
    "Unmatched audio:",
    len(audio_files.keys() - visual_files.keys())
)

print(
    "Unmatched visual:",
    len(visual_files.keys() - audio_files.keys())
)

samples = []
invalid = 0

# Validate feature matrices
for relative in matched:

    audio = np.load(
        audio_files[relative], allow_pickle=False
    )

    visual = np.load(
        visual_files[relative], allow_pickle=False
    )

    valid = (
        audio.ndim == 2
        and visual.ndim == 2
        and audio.shape[0] == 13
        and visual.shape[1] == 67
        and audio.size > 0
        and visual.size > 0
        and np.isfinite(audio).all()
        and np.isfinite(visual).all()
    )

    if not valid:
        invalid += 1
        print("Invalid:", relative)
        continue

    label = relative.parts[0]

    samples.append({
        "sample": str(relative),
        "label": label,
        "audio": str(audio_files[relative]),
        "visual": str(visual_files[relative])
    })

if not samples:
    raise RuntimeError("No valid samples")

# Create class labels
names = sorted({
    sample["label"] for sample in samples
})

label_map = {
    name: index
    for index, name in enumerate(names)
}

labels = [
    label_map[sample["label"]]
    for sample in samples
]

# Training split: 70%
train, remaining = train_test_split(
    samples,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

remaining_labels = [
    label_map[sample["label"]]
    for sample in remaining
]

# Validation and testing: 15% each
validation, test = train_test_split(
    remaining,
    test_size=0.50,
    random_state=SEED,
    stratify=remaining_labels
)

# Save split information
def save_split(filename, records):

    with open(
        output_dir / filename,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sample",
                "label",
                "audio",
                "visual"
            ]
        )

        writer.writeheader()
        writer.writerows(records)


save_split("train.csv", train)
save_split("validation.csv", validation)
save_split("test.csv", test)

# Save class mapping
with open(
    output_dir / "labels.json", "w"
) as file:

    json.dump(label_map, file, indent=4)

# Final summary
print("\n===== DATASET SUMMARY =====")
print("Valid samples:", len(samples))
print("Invalid samples:", invalid)
print("Number of classes:", len(names))
print("Training samples:", len(train))
print("Validation samples:", len(validation))
print("Testing samples:", len(test))

print("\n===== SAMPLES PER CLASS =====")

counts = Counter(
    sample["label"] for sample in samples
)

for name in names:
    print(name, ":", counts[name])

print("\nDataset preparation completed!")
