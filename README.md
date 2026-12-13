# Deaf-Speaks: Bilingual Real-Time Sign Language Classification (ASL & ArSL)

**Deaf-Speaks** is a PyTorch deep learning project for bilingual fingerspelling recognition across **American Sign Language (ASL — 28 classes, `nothing` excluded)** and **Arabic Sign Language (ArSL — 32 classes)**. It benchmarks **four models**—two custom 4-block 2D CNNs trained from scratch (`baseline_en`, `baseline_ar`) against two two-stage fine-tuned pretrained `EfficientNet-B0` models (`pretrained_en`, `pretrained_ar`)—using MediaPipe hand cropping, leak-free stratified splits, Grad-CAM error analysis, GUI-ready ONNX export, and live webcam / ASP.NET MVC inference.

---

## Project Structure

```text
Deaf-Speaks/
├── data/
│   ├── processed/                # MediaPipe 224x224 square-padded hand crops (en/, ar/)
│   └── splits/                   # Leak-free stratified 70/15/15 CSVs (train, val, test)
│       ├── en/                   # ASL splits (28 classes: A-Z, del, space)
│       └── ar/                   # ArSL splits (32 classes)
├── exports/                      # Exported ONNX models & *_labels.json (GUI-ready)
├── gui/DeafSpeakerMvc/           # ASP.NET Core MVC + SignalR + MediaPipe real-time GUI
├── models/
│   ├── __init__.py               # Model registry/factory for all 4 models
│   ├── baseline_en.py            # Custom 4-block 2D CNN (28 ASL classes)
│   ├── baseline_ar.py            # Custom 4-block 2D CNN (32 ArSL classes)
│   ├── pretrained_en.py          # Pretrained EfficientNet-B0 (28 ASL classes)
│   └── pretrained_ar.py          # Pretrained EfficientNet-B0 (32 ArSL classes)
├── raw_data/                     # Raw Kaggle datasets — ignored by Git
│   ├── en/                       # Kaggle ASL Alphabet
│   └── ar/                       # Kaggle ASLAD-190K
├── results/                      # Curves, metrics, confusion matrices, Grad-CAM, comparisons
├── utils/
│   ├── __init__.py
│   ├── config.py                 # Central paths, class counts (EN: 28, AR: 32), seed_everything()
│   ├── dataset.py                # PyTorch Dataset, DataLoader, and augmentations
│   └── hand_cropper.py           # MediaPipe HandLandmarker cropper (224x224 black square pad)
├── weights/                      # Saved checkpoints: weights/<model>/{best,last}.pth
├── compare_models.py             # Side-by-side benchmarking across all 4 models
├── evaluate.py                   # Accuracy, Macro-F1, Confusion Matrix, & Grad-CAM
├── export_onnx.py                # Normalized ONNX export + auto-sync to GUI OnnxModels/
├── inspect_dataset.py            # Dataset inspection & EDA
├── prepare_data.py               # MediaPipe cropping + stratified 70/15/15 split generator
├── requirements.txt              # Python dependencies
├── test_webcam.py                # Real-time OpenCV + MediaPipe + ONNX webcam verification
└── train.py                      # AdamW + CUDA AMP training & validation loop
```

---

## Setup & Installation

```bash
pip install -r requirements.txt
```

*(NVIDIA GPU users)* Install PyTorch with CUDA support matching your driver (e.g., `cu124`):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

---

## End-to-End Pipeline Commands

### 1. Inspect Raw Datasets (EDA)
```bash
python inspect_dataset.py
```

### 2. MediaPipe Hand Cropping & Stratified 70/15/15 Splits
* Excludes `nothing` by default (`--exclude-classes nothing`) since MediaPipe already gates hand presence at inference time.
* Automatically enables `--fallback-square-pad` for Arabic (`ar`) so tightly cropped ASLAD-190K images where MediaPipe misses landmarks are preserved with black square padding.

```bash
# Prepare both EN (28 classes) and AR (32 classes)
python prepare_data.py --workers 8

# Or prepare individually (optional --max-per-class 2000 for faster experiments)
python prepare_data.py --lang en --workers 8
python prepare_data.py --lang ar --workers 8
```

Outputs:
* Cropped 224×224 hand images in `data/processed/<lang>/`
* Stratified CSV splits in `data/splits/<lang>/{train,val,test}.csv`

### 3. Train All 4 Models (AdamW + CUDA AMP)
```bash
python train.py --model baseline_en --epochs 25 --batch-size 64 --patience 5
python train.py --model pretrained_en --epochs 20 --batch-size 64 --patience 5
python train.py --model baseline_ar --epochs 25 --batch-size 64 --patience 5
python train.py --model pretrained_ar --epochs 20 --batch-size 64 --patience 5
```

Outputs per model:
* `weights/<model>/best.pth` and `weights/<model>/last.pth` (supports `--resume`)
* `results/<model>/history.csv`, `history.json`, and `training_curves.png`

### 4. Evaluate All Models & Generate Grad-CAM
```bash
python evaluate.py --model baseline_en
python evaluate.py --model pretrained_en
python evaluate.py --model baseline_ar
python evaluate.py --model pretrained_ar
```

Outputs per model in `results/<model>/`:
* `metrics.json`, `predictions.csv`, `classification_report.txt`
* `confusion_matrix.png`, `confusion_matrix_normalized.png`, `per_class_accuracy.png`, `top_confusions.csv`
* `misclassified_grid.png`, `gradcam_grid.png`, and individual `gradcam/` overlays

### 5. Compare All Models
```bash
python compare_models.py
```

Outputs in `results/comparisons/`:
* `accuracy_and_f1_comparison.png`
* `speed_and_size_comparison.png`
* `learning_curves_comparison.png`
* `summary_table.csv`

### 6. Export to ONNX (Auto-Synced to GUI)
Exports all trained `weights/<model>/best.pth` checkpoints with embedded `[0, 255] -> [0, 1]` scaling and ImageNet normalization, generates correctly ordered `ar_labels.json` & `en_labels.json`, verifies outputs with `onnxruntime`, and copies them directly into `gui/DeafSpeakerMvc/OnnxModels/`:

```bash
python export_onnx.py
```

Model filename mapping for the GUI:
* `baseline_ar` → `ar_scratch.onnx`
* `pretrained_ar` → `ar_finetuned.onnx`
* `baseline_en` → `en_scratch.onnx`
* `pretrained_en` → `en_finetuned.onnx`

### 7. Live Verification (OpenCV Webcam or ASP.NET MVC GUI)
Python webcam verifier (hotkeys `1–4` switch models, `q` quits):
```bash
python test_webcam.py --model pretrained_en --threshold 0.80
```

ASP.NET Core MVC GUI:
```bash
cd gui/DeafSpeakerMvc
dotnet run
```
