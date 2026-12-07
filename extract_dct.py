
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load cropped mouth image
image_path = Path("results/mouth_roi.png")

image = cv2.imread(
    str(image_path),
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise FileNotFoundError("Mouth image not found")

# Convert pixel values to floating point
image = image.astype(np.float32) / 255.0

# Apply 2D Discrete Cosine Transform
dct = cv2.dct(image)

# Select low-frequency coefficients
selected = dct[:8, :8]

# Convert matrix into a feature vector
features = selected.flatten()

# Display results
print("Original image shape:", image.shape)
print("DCT matrix shape:", dct.shape)
print("Selected DCT shape:", selected.shape)
print("Total features:", len(features))

# Save numerical features
output = Path("features/visual")
output.mkdir(parents=True, exist_ok=True)

np.save(output / "dct_example.npy", features)

# Visualise original image and DCT
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original Mouth ROI")

axes[1].imshow(
    np.log1p(np.abs(dct)),
    cmap="inferno"
)
axes[1].set_title("DCT Coefficients")

axes[2].imshow(
    np.log1p(np.abs(selected)),
    cmap="inferno"
)
axes[2].set_title("Selected 8 x 8 DCT")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "results/dct_example.png",
    dpi=150
)

plt.show()
plt.close()

print("DCT extraction completed!")
