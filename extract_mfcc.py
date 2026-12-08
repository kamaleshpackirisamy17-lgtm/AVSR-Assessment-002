
from pathlib import Path
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# Locate an audio file
audio_folder = Path("data/audio/Aaron")

audio_files = sorted(audio_folder.glob("*.wav"))

if not audio_files:
    raise FileNotFoundError("No audio files found")

audio_file = audio_files[0]

# Load audio
signal, sample_rate = librosa.load(
    audio_file,
    sr=16000,
    mono=True
)

# Extract MFCC features
mfcc = librosa.feature.mfcc(
    y=signal,
    sr=sample_rate,
    n_mfcc=13,
    n_fft=400,
    hop_length=160
)

# Display information
print("Audio file:", audio_file.name)
print("Sample rate:", sample_rate)
print("Duration:", len(signal) / sample_rate)
print("MFCC shape:", mfcc.shape)

# Save features
output_folder = Path("features/audio")
output_folder.mkdir(parents=True, exist_ok=True)

np.save(
    output_folder / "mfcc_example.npy",
    mfcc
)

# Plot MFCC features
plt.figure(figsize=(10, 4))

librosa.display.specshow(
    mfcc,
    sr=sample_rate,
    hop_length=160,
    x_axis="time"
)

plt.colorbar()
plt.ylabel("MFCC coefficient")
plt.title("MFCC Feature Extraction")
plt.tight_layout()

Path("results").mkdir(exist_ok=True)
plt.savefig("results/mfcc_example.png")

plt.show()
plt.close()

print("MFCC extraction completed!")
