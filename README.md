# Deaf-Speaks: Real-Time ASL Alphabet Classification with PyTorch

**Deaf-Speaks** is a PyTorch deep learning project for American Sign Language (ASL) fingerspelling recognition (29 classes: `A–Z`, `space`, `del`, and `nothing`). It compares a **custom 4-block 2D CNN trained from scratch** against a **two-stage fine-tuned pretrained `EfficientNet-B0`**, evaluated with stratified 3-fold cross-validation, controlled ablations, Grad-CAM error analysis, and real-time OpenCV webcam inference.

---

## Project Structure

```text
Deaf-Speaks/
├── checkpoints/              # Saved model weights (.pth) — ignored by Git
├── data/
│   ├── raw/                  # Unzipped Kaggle ASL Alphabet dataset — ignored by Git
│   └── splits/               # Leak-free train_folds.csv (3-fold) & test.csv (15% holdout)
├── notebooks/                # Colab / Kaggle GPU runner notebooks
├── results/                  # Confusion matrices, Grad-CAM overlays, and metric logs
├── src/
│   ├── split_data.py         # Stratified 15% test holdout + 3-fold CV generator
│   ├── dataset.py            # PyTorch Dataset, DataLoader, and transforms
│   ├── Baseline_CNN.py       # Custom 4-block 2D CNN with BatchNorm & GAP (396,349 params)
│   ├── model_pretrained.py   # Pretrained EfficientNet-B0 with freeze/unfreeze helpers
│   ├── train.py              # Model-agnostic Adam training & validation loop
│   ├── evaluate.py           # Macro-F1, Precision/Recall, confusion matrix, & Grad-CAM
│   └── inference.py          # Real-time OpenCV webcam inference with prediction smoothing
├── config.py                 # Central paths, hyperparameters, and seed_everything()
├── requirements.txt          # Python dependencies
└── README.md
