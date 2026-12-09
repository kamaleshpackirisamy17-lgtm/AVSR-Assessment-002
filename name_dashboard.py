
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import webbrowser
import json
import base64
import io

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Load dataset
test = pd.read_csv(ROOT / "data/prepared/test.csv")

with open(ROOT / "data/prepared/labels.json") as f:
    labels = json.load(f)

if isinstance(labels, list):
    labels = {name: i for i, name in enumerate(labels)}

if all(str(k).isdigit() for k in labels):
    labels = {v: int(k) for k, v in labels.items()}

name = input("Enter the name: ").strip()

matches = [
    label for label in labels
    if label.lower() == name.lower()
]

if not matches:
    print("Name not found.")
    print("Available names:", ", ".join(labels))
    raise SystemExit

name = matches[0]
class_id = int(labels[name])

mask = (
    test["label"].astype(str).str.lower() == name.lower()
) | (
    test["label"].astype(str) == str(class_id)
)

indices = np.flatnonzero(mask.to_numpy())

if len(indices) == 0:
    raise SystemExit("No test samples found for this name.")

# Load saved predictions
audio = np.load(ROOT / "results/audio_probabilities.npy")
visual = np.load(ROOT / "results/visual_probabilities.npy")
fusion = np.load(ROOT / "results/fusion_probabilities.npy")

models = {
    "Audio-only": audio,
    "Visual-only": visual,
    "Audio-Visual": fusion
}

for probs in models.values():
    if probs.shape != (len(test), len(labels)):
        raise SystemExit("Prediction and dataset mismatch.")

scores = {}
confidences = {}

for model, probs in models.items():
    selected = probs[indices]

    scores[model] = (
        np.mean(selected.argmax(axis=1) == class_id) * 100
    )

    confidences[model] = (
        selected[:, class_id].mean() * 100
    )

# Load one held-out sample
sample = test.iloc[indices[0]]

mfcc = np.load(ROOT / str(sample["audio"]))
features = np.load(ROOT / str(sample["visual"]))

# Convert graphs into HTML images
def graph_image():
    buffer = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buffer, format="png", dpi=160)
    plt.close()
    return base64.b64encode(
        buffer.getvalue()
    ).decode()

graphs = []

# Graph 1: MFCC
plt.figure(figsize=(7, 3))
plt.imshow(mfcc, aspect="auto", origin="lower")
plt.title(f"{name} - MFCC Features")
plt.xlabel("Time frames")
plt.ylabel("MFCC coefficients")
plt.colorbar()
graphs.append(graph_image())

# Graph 2: DCT
plt.figure(figsize=(7, 3))
plt.imshow(features[:, :64].T, aspect="auto")
plt.title(f"{name} - DCT Features")
plt.xlabel("Video frames")
plt.ylabel("DCT coefficients")
plt.colorbar()
graphs.append(graph_image())

# Graph 3: Mouth Geometry
plt.figure(figsize=(7, 3))
plt.plot(features[:, 64], label="Mouth width")
plt.plot(features[:, 65], label="Mouth height")
plt.plot(features[:, 66], label="Aspect ratio")
plt.title(f"{name} - Mouth Geometry")
plt.xlabel("Video frames")
plt.legend()
graphs.append(graph_image())

# Graph 4: Model accuracy
plt.figure(figsize=(7, 3))
plt.bar(
    scores.keys(),
    scores.values(),
    color=["#4682c4", "#d6a343", "#169a8c"]
)
plt.ylim(0, 105)
plt.ylabel("Accuracy (%)")
plt.title(f"{name} - Test Accuracy")
graphs.append(graph_image())

# Graph 5: Confidence comparison
plt.figure(figsize=(7, 3))
plt.bar(
    confidences.keys(),
    confidences.values(),
    color=["#4682c4", "#d6a343", "#169a8c"]
)
plt.ylim(0, 105)
plt.ylabel("Mean probability (%)")
plt.title(f"{name} - Correct-Class Confidence")
graphs.append(graph_image())

# Graph 6: Fusion predictions
class_names = sorted(labels, key=labels.get)

plt.figure(figsize=(9, 4))
plt.bar(
    class_names,
    fusion[indices].mean(axis=0) * 100,
    color="#169a8c"
)
plt.xticks(rotation=60)
plt.ylabel("Mean probability (%)")
plt.title(f"{name} - Fusion Class Probabilities")
graphs.append(graph_image())

# Create dashboard
cards = ""

for model, score in scores.items():
    cards += f"""
    <div class="card">
        <h3>{model}</h3>
        <h1>{score:.2f}%</h1>
        <p>Class test accuracy</p>
    </div>
    """

images = ""

for graph in graphs:
    images += f"""
    <div class="graph">
        <img src="data:image/png;base64,{graph}">
    </div>
    """

html = f"""
<!DOCTYPE html>
<html>
<head>
<title>AVSR - {name}</title>
<style>
body {{
    margin: 0;
    padding: 25px;
    background: #edf2f7;
    font-family: Arial, sans-serif;
    color: #102b46;
}}
header {{
    background: #102b46;
    color: white;
    padding: 25px;
    border-radius: 12px;
}}
.cards {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 15px;
    margin: 20px 0;
}}
.card {{
    background: white;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}}
.card h1 {{
    color: #169a8c;
}}
.graphs {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 15px;
}}
.graph {{
    background: white;
    padding: 10px;
    border-radius: 12px;
}}
img {{
    width: 100%;
}}
button {{
    padding: 12px 20px;
    border: none;
    border-radius: 6px;
    background: #169a8c;
    color: white;
    cursor: pointer;
}}
</style>
</head>
<body>

<header>
<h2>Audio-Visual Speech Recognition</h2>
<h1>{name.upper()} - Performance Analysis</h1>
<p>Test recordings: {len(indices)}</p>
<p>Feature graphs: {sample["sample"]}</p>
<button onclick="document.documentElement.requestFullscreen()">
Full Screen
</button>
</header>

<div class="cards">
{cards}
</div>

<div class="graphs">
{images}
</div>

</body>
</html>
"""

output = ROOT / "results" / f"{name}_dashboard.html"
output.write_text(html, encoding="utf-8")

print(f"Dashboard created for {name}")
webbrowser.open_new_tab(output.as_uri())
