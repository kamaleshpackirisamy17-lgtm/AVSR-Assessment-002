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


