
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt

# Input video folder
video_dir = Path.home() / "Documents/visual/Aaron"

videos = sorted(video_dir.glob("*.mp4"))

if not videos:
    raise FileNotFoundError("No videos found")

video = videos[0]

# MediaPipe configuration
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="assets/face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)


# Calculate Euclidean distance
def distance(p1, p2):
    return np.sqrt(
        (p2[0] - p1[0]) ** 2
        + (p2[1] - p1[1]) ** 2
    )


cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

features = []

try:
    with mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    ) as detector:

        while True:

            success, frame = cap.read()

            if not success:
                break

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

            # Convert normalised landmarks
            # into pixel coordinates
            def point(index):
                return np.array([
                    landmarks[index].x * w,
                    landmarks[index].y * h
                ])

            left = point(61)
            right = point(291)
            top = point(13)
            bottom = point(14)

            # Geometric measurements
            mouth_width = distance(left, right)
            mouth_height = distance(top, bottom)

            if mouth_width <= 0:
                continue

            mar = mouth_height / mouth_width

            # Normalise dimensions using frame size
            normalised_width = mouth_width / w
            normalised_height = mouth_height / h

            features.append([
                normalised_width,
                normalised_height,
                mar
            ])

finally:
    cap.release()

if not features:
    raise RuntimeError("No geometric features extracted")

# Convert to NumPy array
features = np.array(features, dtype=np.float32)

# Save feature matrix
output_dir = Path("features/visual")
output_dir.mkdir(parents=True, exist_ok=True)

np.save(
    output_dir / "geometry_example.npy",
    features
)

print("Video:", video.name)
print("Processed frames:", len(features))
print("Features per frame:", features.shape[1])
print("Feature matrix shape:", features.shape)

print("\nAverage mouth measurements:")
print("Normalised width:", features[:, 0].mean())
print("Normalised height:", features[:, 1].mean())
print("Average MAR:", features[:, 2].mean())

print("\nGeometric extraction completed!")
 
plt.figure(figsize=(10, 5))

plt.plot(features[:,0], label="Mouth width")
plt.plot(features[:, 1], label="Mouth height")
plt.plot(features[:, 2], label="MAR")

plt.xlabel("Detected Frame")
plt.ylabel("Feature value")
plt.title("Geometric Features Extraction")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

Path("results").mkdir(exist_ok=True)
plt.savefig("results/geometry_example.png",
dpi=150
)

plt.close()

