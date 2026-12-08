#Audio-viusal Speach Recognition
# AVSR-Assessment-002
Speaker-dependent Audio-Visual Speech Recognition in Clean and Noisy Conditions.
# Project Overview
     This project recognises 20 predefined names using audio and visual information. it is uses MFCC,DCT and geometric features with CNN models. Audio and Visual Predictions are combained using weighted late fusion.

# Pre-requirements
   Python 3.14.6 (the project was shown running Python 3.14.6)
   VS code or terminal,
   FFmpeg, Mediapipe face landmarker, "requirements.text"

Check Python:

```bash
python3 --version
```
# Environment setup
Open the project folder in VS code and run

python3 -m venv evnv
source venv/bin/activate
python -m pip install -r requirements.txt

# Dataset and Feature Extraction
 The original dataset contained 390 video recordings.Three identiffied duplicate recordings were removed.

 The videos are stored in:
 
 ~/Documents/visual/

 Extract audio and visual features:

 python3 extract_audio.py
 python3 batch_mfcc.py
 python3 batch_visual.py

 # Dataset preparation and verification

 python3 prepare_dataset.py
 python3 check_data_leakage.py

 The dataset is divided into approximately 70% training, 15% validation and 15% testing

# Model Training and Fusion
 
 Train the visual and audio models:

 python3 train_visual.py
 python train_audio.py

combine both models using weighted late fusion:

python3 fusion.py

# Noise Testing and Feature optimisation

Test the recognition models under white and pink noise:

python3 noise_testing.py
python3 pink_noise_testing.py

Noise is evaluated at 20, 10, 5, 0 and -5 dB SNR, alongside the original recordings.

Compare seven visual feature configurations:

python3 feature_optimisation.py

# Final Evaluation
python3 feature optimisation.py
This evaluation includes accuracy,precision, recall, F1-score and prediction comparisons

Results and graphs are saved in the results/folder.

```bash
open results/final_metrics_comparisions.png
open  results/noise_comparison.png
open results/pink_noise_comparison.png
open results/optimisation/feature_comparison.png
```


# Video Prediction
```bash
 Recognise aspoken name from an existing video:

 python3 presict.py --video "/path/to/video.mp4"
```
# Limitations and AI Usage
The system recognises only the 20 trained names.
Recoganition depends on recording qulity, lighting and background noise.
Continuous real time recognition is not included.
Exact duplicate checking does not detect every possible type of data leakage.
Generative AI was used for coding assistance,debugging and learning support. Further details are recorded in the AI usage declaration.