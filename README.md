# Electrode-Based Partial Discharge Classification and Pattern Recognition

**Automatic recognition of electrode geometry from UHF partial discharge patterns using wavelet scalograms and deep learning.**

This project classifies **electrode type** (Flat vs Pointed) from UHF PD signals to support pattern-based diagnostics and source identification—complementary to insulation classification and focused on discharge-source geometry.

---

## 1. Overview

Partial discharge (PD) patterns depend on electrode geometry. This work addresses **electrode-based pattern recognition**: given UHF PD signals, the system predicts whether the discharge source is **flat** or **pointed** electrode type. Applications include:

- **Source identification** from PD fingerprints  
- **Diagnostics** tied to electrode geometry  
- **Pattern recognition** for condition assessment  

**Pipeline:** Raw UHF PD signals (CSV) → wavelet scalograms (time–frequency images) → **VGG16** classifier → Flat vs Pointed with **5-fold cross-validation** and optional Grad-CAM interpretability.

---

## 2. Problem and Dataset

| Item | Description |
|------|-------------|
| **Task** | Binary classification: **Flat_type** vs **Pointed_type** electrode |
| **Input** | Scalogram images (e.g. 224×224) derived from UHF PD waveforms |
| **Split** | 5-fold stratified cross-validation (no data leakage across folds) |
| **Augmentation** | Minimal (brightness, light noise) to preserve temporal/scalogram structure |

Data layout: `Classifications_data/Electrode_classifier/Train` and `Test` with class subfolders `Flat_type/` and `Pointed_type/`. Full dataset can be linked via Zenodo/figshare or “on request.”

---

## 3. Method

- **Representation:** Continuous wavelet transform → scalogram images (same preprocessing family as insulation work, different classification target).  
- **Model:** **VGG16** (ImageNet-pretrained), fine-tuned for electrode binary classification.  
- **Training:** 5-fold stratified CV, minimal augmentation, EarlyStopping, ReduceLROnPlateau.  
- **Evaluation:** Accuracy, precision, recall, F1, ROC-AUC per fold and pooled.  
- **Interpretability:** Grad-CAM heatmaps on test samples (optional).

---

## 4. Results (Electrode Classification)

| Fold | AUC | Accuracy | Precision | Recall | F1 |
|------|-----|----------|------------|--------|-----|
| 1 | 0.9999 | 99.06% | 98.76% | 99.38% | 99.07% |
| 2 | 1.0000 | 99.69% | 99.38% | 100% | 99.69% |
| 3 | 1.0000 | 99.69% | 100% | 99.38% | 99.69% |
| 4 | 1.0000 | 99.69% | 99.38% | 100% | 99.69% |
| 5 | 0.9999 | 99.69% | 99.38% | 100% | 99.69% |

**Summary:** Near-perfect discrimination (AUC ≈ 1.0) and high accuracy (~99–100% per fold), showing that electrode geometry is strongly reflected in PD scalogram patterns.

---

## 5. Repo Contents

| Path | Description |
|------|-------------|
| `code/` | Electrode training, evaluation, and Grad-CAM scripts |
| `results/` | Per-fold metrics, ROC curves, confusion matrices, Grad-CAM samples |
| `results/README.md` | Short note that results are from VGG16 electrode classifier |

---

## 6. How to Run

### 6.1 Environment

```bash
pip install -r requirements.txt
```

### 6.2 Data

Place scalogram images in `Classifications_data/Electrode_classifier/Train` and `Test` with subfolders `Flat_type/` and `Pointed_type/`.

### 6.3 Train (5-fold)

```bash
python code/train_electrode_classifier_fixed.py --data_dir path/to/Electrode_classifier --output_dir models/Electrode_Fixed
```

### 6.4 Evaluate ROC-AUC and save results

```bash
python code/eval_electrode_roc_auc.py
```

Outputs go to `outputs/Electrode_Analysis/` (or path set in script).

### 6.5 Grad-CAM (optional)

```bash
python code/generate_electrode_gradcam.py --model_type VGG16 --model_path path/to/fold_1/best_weights.h5
```

---

## 7. Relation to Other Work

- **Insulation classification** (Nomex vs Teflon) focuses on **dielectric material**.  
- **This project** focuses on **electrode geometry** (Flat vs Pointed) for **pattern recognition and source identification**.  

Same signal-processing and CNN framework; different classification target and application.

---

## 8. Citation and Link

If you use this code or results, please cite the associated work (add paper/details when available).  

**Repository:** [github.com/Nidhi0412/Electrode_based_PD_Classification](https://github.com/Nidhi0412/Electrode_based_PD_Classification)
