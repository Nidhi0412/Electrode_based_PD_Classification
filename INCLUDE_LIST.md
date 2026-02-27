# What to Include — Electrode PD Classification Repo

## 1. Code (already in `code/`)

- `train_electrode_classifier_fixed.py` — 5-fold training (VGG16/ResNet50), minimal augmentation  
- `eval_electrode_roc_auc.py` — ROC-AUC evaluation, per-fold and pooled  
- `generate_electrode_gradcam.py` — Grad-CAM for electrode classifier  

**Note:** Scripts use `BASE_PATH` or paths pointing to `My_Project`. After cloning, set paths in the scripts or run from the repo root and adjust `--data_dir` / `--output_dir` / model paths as needed.

---

## 2. Results (copy from `My_Project/outputs/Electrode_Analysis/`)

Copy into this folder’s `results/` (omit large files to keep repo small):

| Item | Copy? |
|------|--------|
| `all_folds_metrics.csv` | ✅ |
| `roc_pooled.png`, `roc_pooled.jpg` | ✅ |
| `fold_1` … `fold_5` | Only: `metrics.json`, `confusion_matrix.png`, `roc_curve.png`, `misclassified.csv`. **Skip:** `*.h5`, `*.tiff`, `y_*.npy` if large |
| `gradcam/` | ✅ (Grad-CAM PNGs) |

---

## 3. After Adding Results — Push to New Repo

1. Create a **new** repository on GitHub (e.g. `Electrode_PD_Classification`).
2. In `README.md`, Section 8 already has: `**Repository:** https://github.com/Nidhi0412/Electrode_based_PD_Classification`
3. Run:

```bash
cd /home/nidhi/Langchain_tutorials/Practice/GenAI_APP/Electrode_PD_Classification
git init
git add .
git commit -m "Electrode-based PD classification and pattern recognition (VGG16)"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git
git push -u origin main
```

Use a Personal Access Token when prompted for password (see insulation repo instructions).
