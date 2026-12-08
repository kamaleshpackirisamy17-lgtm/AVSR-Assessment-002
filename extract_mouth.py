
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

# find a video automatically
video_dir = Path.home() / "Documents/visual/Aaron"

videos = sorted(video_dir.glob("*.mp4"))

if not videos:
    raise FileNotFoundError("No videos found")

video = videos[0]

# mediaPipe model configuration
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="assets/face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)

# lip landmark indices
lip_indices = [
    61, 146, 91, 181, 84, 17, 314,
    405, 321, 375, 291, 409, 270,
    269, 267, 0, 37, 39, 40, 185
]

cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

Path("results").mkdir(exist_ok=True)

found = False

try:
    with mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    ) as detector:

        while True:
            success, frame = cap.read()

            if not success:
                break

            height, width = frame.shape[:2]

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

            points = np.array([
                [
                    int(landmarks[i].x * width),
                    int(landmarks[i].y * height)
                ]
                for i in lip_indices
            ])

            # Calculate mouth bounding box
            x1, y1 = points.min(axis=0)
            x2, y2 = points.max(axis=0)

           
            padding = 10

            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(width, x2 + padding)
            y2 = min(height, y2 + padding)

            if x2 <= x1 or y2 <= y1:
                continue

            # crop the mouth region
            mouth = frame[y1:y2, x1:x2]

            # convert to the greyscale
            gray = cv2.cvtColor(
                mouth, cv2.COLOR_BGR2GRAY
            )

            # Resize mouth image
            roi = cv2.resize(gray, (64, 64))

            # Save cropped image
            saved = cv2.imwrite(
                "results/mouth_roi.png", roi
            )

            if not saved:
                raise RuntimeError("Cannot save image")

            print("Video:", video.name)
            print("Original frame:", frame.shape)
            print("Mouth coordinates:", x1, y1, x2, y2)
            print("Mouth ROI shape:", roi.shape)

            found = True
            break

finally:
    cap.release()

if found:
    print("Mouth extraction completed!")
else:
    print("No mouth region detected.")


 #open results/mouth_roi.png
 