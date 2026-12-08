
from pathlib import Path
import librosa
from matplotlib import pyplot as plt
import numpy as np
import time

# input output folders
audio_dir = Path("data/audio")
feature_dir = Path("features/audio")

# MFCC parameters
SAMPLE_RATE = 16000
N_MFCC = 13
N_FFT = 400
HOP_LENGTH = 160

# find audio files
audio_files = sorted(
    p for p in audio_dir.rglob("*.wav")
    if p.name != "test.wav"
)

if not audio_files:
    raise FileNotFoundError("No WAV files found")

success = 0
failed = 0

start_time = time.perf_counter()

print("Total audio files:", len(audio_files))

for number, audio_file in enumerate(audio_files, 1):

    try:

        # load audio
        signal, sr = librosa.load(
            audio_file,
            sr=SAMPLE_RATE,
            mono=True
        )

        if len(signal) < N_FFT:
            raise ValueError("Audio is too short")

        # Extract MFCC features
        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=sr,
            n_mfcc=N_MFCC,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )

        # validate features
        if not np.isfinite(mfcc).all():
            raise ValueError("Invalid MFCC values")

        # Maintain folder structure
        relative = audio_file.relative_to(audio_dir)

        output = (
            feature_dir / relative.with_suffix(".npy")
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save MFCC features
        np.save(output, mfcc)

        success += 1

        print(
            f"[{number}/{len(audio_files)}] "
            f"{audio_file.name} | "
            f"Shape: {mfcc.shape}"
        )

    except Exception as error:

        failed += 1

        print(
            f"Failed: {audio_file.name} | {error}"
        )

elapsed = time.perf_counter() - start_time

# Final summary
print("\n===== MFCC EXTRACTION SUMMARY =====")
print("Total audio files:", len(audio_files))
print("Successful:", success)
print("Failed:", failed)
print(f"Total time: {elapsed:.2f} seconds")

plt.show()
print("Batch MFCC extraction finished!")
