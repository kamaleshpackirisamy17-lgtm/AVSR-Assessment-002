
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import time
import csv

# Dataset location
video_dir = Path.home() / "Documents/visual"
output_dir = Path("features/visual")

# Feature settings
ROI_SIZE = 64
DCT_SIZE = 8
PADDING = 10

extensions = {".mp4", ".mov", ".avi", ".mkv"}

lip_indices = [
    61, 146, 91, 181, 84, 17, 314,
    405, 321, 375, 291, 409, 270,
    269, 267, 0, 37, 39, 40, 185
]

# MediaPipe configuration
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="assets/face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)


# Calculate geometric distance
def distance(p1, p2):
    return np.sqrt(
        (p2[0] - p1[0]) ** 2
        + (p2[1] - p1[1]) ** 2
    )


# Extract features from one video
def extract_features(video, detector):

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    features = []
    valid_indices = []
    total_frames = 0

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_index = total_frames
            total_frames += 1

            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = detector.detect(image)

            if not result.face_landmarks:
                continue

            landmarks = result.face_landmarks[0]

            def point(index):
                return np.array([
                    landmarks[index].x * w,
                    landmarks[index].y * h
                ])

            # Mouth bounding box
            points = np.array([
                point(i) for i in lip_indices
            ])

            x1, y1 = points.min(axis=0).astype(int)
            x2, y2 = points.max(axis=0).astype(int)

            x1 = max(0, x1 - PADDING)
            y1 = max(0, y1 - PADDING)
            x2 = min(w, x2 + PADDING)
            y2 = min(h, y2 + PADDING)

            if x2 <= x1 or y2 <= y1:
                continue

            # Mouth ROI
            mouth = frame[y1:y2, x1:x2]

            gray = cv2.cvtColor(
                mouth, cv2.COLOR_BGR2GRAY
            )

            roi = cv2.resize(
                gray, (ROI_SIZE, ROI_SIZE)
            )

            roi = roi.astype(np.float32) / 255.0

            # DCT feature extraction
            dct = cv2.dct(roi)

            dct_features = dct[
                :DCT_SIZE, :DCT_SIZE
            ].flatten()

            # Geometric feature extraction
            mouth_width = distance(
                point(61), point(291)
            )

            mouth_height = distance(
                point(13), point(14)
            )

            if mouth_width <= 0:
                continue

            mar = mouth_height / mouth_width

            geometry = np.array([
                mouth_width / w,
                mouth_height / h,
                mar
            ])

            # Combine DCT and geometry
            combined = np.concatenate([
                dct_features, geometry
            ])

            if np.isfinite(combined).all():
                features.append(combined)
                valid_indices.append(frame_index)

    finally:
        cap.release()

    if not features:
        raise ValueError("No valid visual features")

    valid_frames = len(features)

    detection_rate = (
        valid_frames / total_frames
    ) * 100

    features = np.array(features, dtype=np.float32)

    # Preserve the original frame sequence
    # by interpolating missing detections
    full_features = np.column_stack([
        np.interp(
            np.arange(total_frames),
            valid_indices,
            features[:, column]
        )
        for column in range(features.shape[1])
    ]).astype(np.float32)

    return (
        full_features,
        total_frames,
        valid_frames,
        detection_rate
    )


# Find all videos
if not video_dir.is_dir():
    raise FileNotFoundError(video_dir)

videos = sorted(
    p for p in video_dir.rglob("*")
    if p.is_file()
    and p.suffix.lower() in extensions
)

if not videos:
    raise FileNotFoundError("No videos found")

success_count = 0
failed_count = 0

start_time = time.perf_counter()

Path("results").mkdir(exist_ok=True)

print("Total videos:", len(videos))
print("Features per frame:", DCT_SIZE ** 2 + 3)

# Process the complete dataset
with open(
    "results/visual_extraction.csv",
    "w",
    newline=""
) as report:

    writer = csv.writer(report)

    writer.writerow([
        "Video",
        "Total Frames",
        "Detected Frames",
        "Detection Rate",
        "Processing Time",
        "Status"
    ])

    with mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    ) as detector:

        for number, video in enumerate(videos, 1):

            video_start = time.perf_counter()
            relative = video.relative_to(video_dir)

            print(
                f"\n[{number}/{len(videos)}] "
                f"{relative}"
            )

            try:
                (
                    features,
                    total,
                    detected,
                    rate
                ) = extract_features(video, detector)

                output = (
                    output_dir /
                    relative.with_suffix(".npy")
                )

                output.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                np.save(output, features)

                elapsed = (
                    time.perf_counter() - video_start
                )

                success_count += 1

                print("Feature shape:", features.shape)
                print(f"Detection rate: {rate:.2f}%")
                print(f"Time: {elapsed:.2f}s")

                writer.writerow([
                    str(relative),
                    total,
                    detected,
                    round(rate, 2),
                    round(elapsed, 2),
                    "Success"
                ])

            except Exception as error:

                failed_count += 1

                print("Failed:", error)

                writer.writerow([
                    str(relative),
                    "",
                    "",
                    "",
                    "",
                    str(error)
                ])

            report.flush()

total_time = time.perf_counter() - start_time

print("\n===== VISUAL EXTRACTION SUMMARY =====")
print("Total videos:", len(videos))
print("Successful:", success_count)
print("Failed:", failed_count)
print("Features per frame:", DCT_SIZE ** 2 + 3)
print(f"Total time: {total_time:.2f} seconds")

print("Batch visual extraction completed!")
