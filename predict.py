
from pathlib import Path
import argparse
import json
import subprocess
import tempfile
import time

import cv2
import numpy as np
import librosa
import mediapipe as mp
import tensorflow as tf

# Configuration
SAMPLE_RATE = 16000
TARGET_FRAMES = 60
N_MFCC = 13

LANDMARK_MODEL = Path(
    "assets/face_landmarker.task"
)

LIP_INDICES = [
    61, 146, 91, 181, 84,
    17, 314, 405, 321, 375,
    291, 409, 270, 269, 267,
    0, 37, 39, 40, 185
]

# Load class labels
with open("data/prepared/labels.json") as file:
    label_map = json.load(file)

class_names = sorted(
    label_map, key=label_map.get
)

# Load fusion weights
with open("results/fusion_results.json") as file:
    fusion_settings = json.load(file)

AUDIO_WEIGHT = fusion_settings["audio_weight"]
VISUAL_WEIGHT = 1 - AUDIO_WEIGHT

# Load trained models
audio_model = tf.keras.models.load_model(
    "models/audio_model.keras",
    compile=False
)

visual_model = tf.keras.models.load_model(
    "models/visual_model.keras",
    compile=False
)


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


# Extract audio from video
def extract_audio(video_path, audio_path):

    subprocess.run([
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio_path)
    ],
        check=True,
        capture_output=True
    )


# Extract MFCC features
def extract_audio_features(audio_path):

    signal, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=400,
        hop_length=160
    )

    features = resample(mfcc.T)

    return features[np.newaxis, :, :]


# Calculate Euclidean distance
def distance(point1, point2):

    return np.linalg.norm(
        point1 - point2
    )


# Extract visual features
def extract_visual_features(video_path):

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = (
        mp.tasks.vision.FaceLandmarker
    )
    FaceLandmarkerOptions = (
        mp.tasks.vision.FaceLandmarkerOptions
    )

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(LANDMARK_MODEL)
        ),
        running_mode=(
            mp.tasks.vision.RunningMode.IMAGE
        ),
        num_faces=1
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to open video")

    features = []
    valid_frames = []
    total_frames = 0

    try:
        with FaceLandmarker.create_from_options(
            options
        ) as detector:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                frame_index = total_frames
                total_frames += 1

                height, width = frame.shape[:2]

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = detector.detect(mp_image)

                if not result.face_landmarks:
                    continue

                landmarks = result.face_landmarks[0]

                points = np.array([
                    [p.x * width, p.y * height]
                    for p in landmarks
                ])

                lips = points[LIP_INDICES]

                # Mouth region extraction
                x1 = max(
                    0, int(lips[:, 0].min()) - 10
                )

                y1 = max(
                    0, int(lips[:, 1].min()) - 10
                )

                x2 = min(
                    width,
                    int(lips[:, 0].max()) + 10
                )

                y2 = min(
                    height,
                    int(lips[:, 1].max()) + 10
                )

                roi = frame[y1:y2, x1:x2]

                if roi.size == 0:
                    continue

                grey = cv2.cvtColor(
                    roi,
                    cv2.COLOR_BGR2GRAY
                )

                grey = cv2.resize(
                    grey, (64, 64)
                )

                grey = (
                    grey.astype(np.float32) / 255.0
                )

                # DCT features
                dct = cv2.dct(grey)

                dct_features = (
                    dct[:8, :8].flatten()
                )

                # Geometric features
                mouth_width = distance(
                    points[61], points[291]
                )

                mouth_height = distance(
                    points[13], points[14]
                )

                mar = mouth_height / max(
                    mouth_width, 1e-8
                )

                geometry = np.array([
                    mouth_width / width,
                    mouth_height / height,
                    mar
                ])

                combined = np.concatenate([
                    dct_features,
                    geometry
                ])

                features.append(combined)
                valid_frames.append(frame_index)

    finally:
        cap.release()

    if not features:
        raise ValueError(
            "No mouth features detected"
        )

    features = np.array(
        features,
        dtype=np.float32
    )

    # Interpolate missing frames
    all_frames = np.arange(total_frames)

    features = np.column_stack([
        np.interp(
            all_frames,
            valid_frames,
            features[:, column]
        )
        for column in range(67)
    ])

    detection_rate = (
        len(valid_frames) / total_frames * 100
    )

    print("Total video frames:", total_frames)

    print("Detected frames:", len(valid_frames))

    print(
        f"Detection rate: "
        f"{detection_rate:.2f}%"
    )

    if detection_rate < 80:
        print(
            "Warning: Low mouth detection rate. "
            "Prediction may be unreliable."
        )

    features = resample(features)

    return features[np.newaxis, :, :]


# Display model prediction
def show_prediction(title, probabilities):

    index = int(np.argmax(probabilities))

    name = class_names[index]

    confidence = float(probabilities[index])

    print(f"\n{title}")
    print("Predicted name:", name)

    print(
        f"Confidence: {confidence * 100:.2f}%"
    )

    return name, confidence


# Main prediction function
def predict(video_path):

    start_time = time.perf_counter()

    with tempfile.TemporaryDirectory() as folder:

        audio_path = Path(folder) / "audio.wav"

        print("\nExtracting audio...")

        extract_audio(video_path, audio_path)

        print("Extracting MFCC features...")

        audio_features = extract_audio_features(
            audio_path
        )

        print("Extracting visual features...")

        visual_features = extract_visual_features(
            video_path
        )

        # Audio model prediction
        audio_prob = audio_model.predict(
            audio_features,
            verbose=0
        )[0]

        # Visual model prediction
        visual_prob = visual_model.predict(
            visual_features,
            verbose=0
        )[0]

        # Audio-Visual Fusion
        fusion_prob = (
            AUDIO_WEIGHT * audio_prob
            + VISUAL_WEIGHT * visual_prob
        )

        print("\n===== PREDICTION RESULTS =====")

        show_prediction(
            "AUDIO-ONLY MODEL",
            audio_prob
        )

        show_prediction(
            "VISUAL-ONLY MODEL",
            visual_prob
        )

        name, confidence = show_prediction(
            "AUDIO-VISUAL MODEL",
            fusion_prob
        )

        # Top three predictions
        top_indices = np.argsort(
            fusion_prob
        )[-3:][::-1]

        print("\n===== TOP 3 PREDICTIONS =====")

        for rank, index in enumerate(
            top_indices, start=1
        ):

            print(
                f"{rank}. {class_names[index]}: "
                f"{fusion_prob[index]*100:.2f}%"
            )

        elapsed = time.perf_counter() - start_time

        print("\n===== FINAL RESULT =====")

        print("Final predicted name:", name)

        print(
            f"Confidence: {confidence*100:.2f}%"
        )

        print(
            f"Processing time: {elapsed:.2f}s"
        )

        print("\nPrediction completed!")

        return name


# Command-line arguments
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Audio-Visual Speech Recognition"
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video"
    )

    args = parser.parse_args()

    video_path = Path(
        args.video
    ).expanduser()

    if not video_path.is_file():

        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    predict(video_path)
 