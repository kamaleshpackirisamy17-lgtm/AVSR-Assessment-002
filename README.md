CMP-7016A Audiovisual Processing
# AVSR-Assessment-002
Speaker-dependent audio-visual speech recognition of 20 words in clean and noisy conditions.

# Project Overview
     This project recognises 20 predefined names using audio and visual information. it is uses MFCC,DCT and geometric features with CNN models. Audio and Visual Predictions are combained using weighted late fusion.

# Dataset
  Total recordings: 387

  Training: 270

  Validation: 58
  
  Testing: 59
# Pipeline
1.Data collection and labelling
2.Feature extraction: MFCC (audio), mouth ROI with DCT and Geometric features.
3.Visual-only recognition
4.Noise corruption (white, pink at multiple SNR levels).
5.Audio-visual recognition (weighted and late integration)


Check Python:

```bash
python3 --version
```


 
# Tools
 Python, OpenCV, scikit-image, TensorFlow,
 MediaPipe (mouth ROI cropping only)

# Run
1. place the visual/dataset folder inside the Documents directory.

2.Prepare the dataset and train the CNN models

3.run name_dashboard.py 

<<<<<<< HEAD
=======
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
Generative AI was used for coding assistance,debugging and learning support.
>>>>>>> da2dbbd7ec9b0cc951f3c648b6d0b089e9c933b8
