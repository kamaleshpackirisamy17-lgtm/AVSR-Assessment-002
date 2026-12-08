
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations

import csv
import hashlib
import json
import numpy as np

prepared_dir = Path("data/prepared")
video_dir = Path.home() / "Documents/visual"

# Load dataset splits
splits = {}

for name in ["train", "validation", "test"]:

    with open(prepared_dir / f"{name}.csv") as file:

        splits[name] = list(csv.DictReader(file))

issues = []
missing_files = []

print("===== DATA LEAKAGE CHECK =====")

# Dataset counts
for name, rows in splits.items():

    print(f"{name}: {len(rows)} samples")

    counts = Counter(
        row["sample"] for row in rows
    )

    for sample, count in counts.items():

        if count > 1:

            issues.append(
                f"Repeated sample in {name}: {sample}"
            )


# Check overlapping sample names
print("\n===== SAMPLE OVERLAP =====")

for first, second in combinations(splits, 2):

    first_samples = {
        row["sample"] for row in splits[first]
    }

    second_samples = {
        row["sample"] for row in splits[second]
    }

    overlap = first_samples & second_samples

    print(f"{first} vs {second}: {len(overlap)}")

    for sample in overlap:

        issues.append(
            f"Overlap: {first}, {second}: {sample}"
        )


# Generate file hash
def file_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):

            sha.update(chunk)

    return sha.hexdigest()


# Generate feature-content hash
def feature_hash(path):

    array = np.load(path, allow_pickle=False)

    array = np.ascontiguousarray(array)

    sha = hashlib.sha256()

    sha.update(str(array.shape).encode())

    sha.update(str(array.dtype).encode())

    sha.update(array.tobytes())

    return sha.hexdigest()


# Check duplicate feature content
print("\n===== DUPLICATE FEATURES =====")

for modality in ["audio", "visual"]:

    hashes = defaultdict(list)

    for split_name, rows in splits.items():

        for row in rows:

            path = Path(row[modality])

            if not path.is_file():

                missing_files.append(str(path))

                continue

            digest = feature_hash(path)

            hashes[digest].append(
                (split_name, row["sample"])
            )

    duplicate_groups = 0

    for records in hashes.values():

        split_names = {
            record[0] for record in records
        }

        if len(split_names) > 1:

            duplicate_groups += 1

            issues.append(
                f"Duplicate {modality}: {records}"
            )

    print(
        f"{modality} cross-split duplicates: "
        f"{duplicate_groups}"
    )


# Index original videos
video_index = defaultdict(list)

extensions = {
    ".mp4", ".mov", ".avi", ".mkv"
}

for path in video_dir.rglob("*"):

    if (
        path.is_file()
        and path.suffix.lower() in extensions
    ):

        key = str(
            path.relative_to(video_dir)
            .with_suffix("")
        )

        video_index[key].append(path)


# Check duplicate original video files
print("\n===== ORIGINAL VIDEO CHECK =====")

video_hashes = defaultdict(list)

checked_videos = 0

for split_name, rows in splits.items():

    for row in rows:

        key = str(
            Path(row["sample"]).with_suffix("")
        )

        candidates = video_index.get(key, [])

        if len(candidates) != 1:

            missing_files.append(
                f"Missing or ambiguous video: {key}"
            )

            continue

        digest = file_hash(candidates[0])

        checked_videos += 1

        video_hashes[digest].append(
            (split_name, key)
        )


duplicate_videos = 0

for records in video_hashes.values():

    split_names = {
        record[0] for record in records
    }

    if len(split_names) > 1:

        duplicate_videos += 1

        issues.append(
            f"Duplicate original video: {records}"
        )


print("Videos checked:", checked_videos)

print(
    "Cross-split duplicate video groups:",
    duplicate_videos
)


# Check class distribution
print("\n===== CLASS DISTRIBUTION =====")

all_labels = set()

for name, rows in splits.items():

    counts = Counter(
        row["label"] for row in rows
    )

    all_labels.update(counts)

    print(
        f"{name}: {len(counts)} classes"
    )


# Check every class exists in every split
for name, rows in splits.items():

    labels = {
        row["label"] for row in rows
    }

    for label in all_labels - labels:

        issues.append(
            f"Missing class in {name}: {label}"
        )


# Final result
print("\n===== FINAL VERIFICATION =====")

print("Issues detected:", len(issues))

print("Missing files:", len(missing_files))

for issue in issues:

    print("WARNING:", issue)

for path in missing_files:

    print("MISSING:", path)


if issues:

    status = "ISSUES DETECTED"

elif missing_files:

    status = "VERIFICATION INCOMPLETE"

else:

    status = "NO EXACT LEAKAGE DETECTED"


print("Status:", status)


# Save verification report
result = {

    "total_samples": sum(
        len(rows) for rows in splits.values()
    ),

    "training_samples": len(splits["train"]),

    "validation_samples":
        len(splits["validation"]),

    "testing_samples": len(splits["test"]),

    "videos_checked": checked_videos,

    "duplicate_video_groups": duplicate_videos,

    "issues": issues,

    "missing_files": missing_files,

    "status": status
}

Path("results").mkdir(exist_ok=True)

with open(
    "results/data_leakage_report.json", "w"
) as file:

    json.dump(result, file, indent=4)

print("\nData leakage verification completed!")
