# Deaf-Speaks — Model Comparison & Evaluation Report

## 1. Overall Quantitative Comparison

| Model | Language | Architecture | Test Acc (%) | Macro-F1 (%) | Conf+ (%) | Conf- (%) | Latency (ms) | Parameters | Size (MB) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_ar` | Arabic (ArSL) | BaselineCNN | **99.77%** | **99.77%** | 99.90% | 70.88% | 1.74 | 1,709,120 | 19.59 |
| `pretrained_ar` | Arabic (ArSL) | EfficientNet-B0 | **99.87%** | **99.87%** | 99.93% | 69.30% | 14.16 | 4,048,540 | 46.75 |
| `baseline_en` | English (ASL) | BaselineCNN | **99.87%** | **99.86%** | 99.95% | 70.13% | 2.92 | 5,029,148 | 57.64 |
| `pretrained_en` | English (ASL) | EfficientNet-B0 | **99.93%** | **99.93%** | 99.98% | 79.43% | 13.30 | 4,043,416 | 46.69 |

## 2. Key Takeaways (Transfer Learning vs Scratch CNN)

- **English (ASL):** `pretrained_en` (EfficientNet-B0) achieved **99.93%** accuracy / **99.93%** Macro-F1 vs `baseline_en` (BaselineCNN) at **99.87%** / **99.86%** (+0.06% Acc, +0.07% Macro-F1), with 0.8x more parameters (13.30 ms vs 2.92 ms).
- **Arabic (ArSL):** `pretrained_ar` (EfficientNet-B0) achieved **99.87%** accuracy / **99.87%** Macro-F1 vs `baseline_ar` (BaselineCNN) at **99.77%** / **99.77%** (+0.10% Acc, +0.10% Macro-F1), with 2.4x more parameters (14.16 ms vs 1.74 ms).

## 3. Visual Comparisons

### Accuracy & Macro-F1
![Accuracy and F1 Comparison](accuracy_and_f1_comparison.png)

### Inference Speed, Parameters & Checkpoint Size
![Speed and Size Comparison](speed_and_size_comparison.png)

### Validation Learning Curves
![Learning Curves Comparison](learning_curves_comparison.png)

## 4. Per-Model Diagnostic Artifacts (Confusion Matrix & Grad-CAM)

- **`baseline_ar`**: [Training Curves](../baseline_ar/training_curves.png) | [Confusion Matrix](../baseline_ar/confusion_matrix_normalized.png) | [Per-Class Accuracy](../baseline_ar/per_class_accuracy.png) | [Misclassified Grid](../baseline_ar/misclassified_grid.png) | [Grad-CAM Grid](../baseline_ar/gradcam_grid.png) | [Top Confusions CSV](../baseline_ar/top_confusions.csv) | [Classification Report](../baseline_ar/classification_report.txt)
- **`pretrained_ar`**: [Training Curves](../pretrained_ar/training_curves.png) | [Confusion Matrix](../pretrained_ar/confusion_matrix_normalized.png) | [Per-Class Accuracy](../pretrained_ar/per_class_accuracy.png) | [Misclassified Grid](../pretrained_ar/misclassified_grid.png) | [Grad-CAM Grid](../pretrained_ar/gradcam_grid.png) | [Top Confusions CSV](../pretrained_ar/top_confusions.csv) | [Classification Report](../pretrained_ar/classification_report.txt)
- **`baseline_en`**: [Training Curves](../baseline_en/training_curves.png) | [Confusion Matrix](../baseline_en/confusion_matrix_normalized.png) | [Per-Class Accuracy](../baseline_en/per_class_accuracy.png) | [Misclassified Grid](../baseline_en/misclassified_grid.png) | [Grad-CAM Grid](../baseline_en/gradcam_grid.png) | [Top Confusions CSV](../baseline_en/top_confusions.csv) | [Classification Report](../baseline_en/classification_report.txt)
- **`pretrained_en`**: [Training Curves](../pretrained_en/training_curves.png) | [Confusion Matrix](../pretrained_en/confusion_matrix_normalized.png) | [Per-Class Accuracy](../pretrained_en/per_class_accuracy.png) | [Misclassified Grid](../pretrained_en/misclassified_grid.png) | [Grad-CAM Grid](../pretrained_en/gradcam_grid.png) | [Top Confusions CSV](../pretrained_en/top_confusions.csv) | [Classification Report](../pretrained_en/classification_report.txt)
