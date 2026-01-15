# Facial Recognition with Supervised Learning

This project demonstrates a supervised learning workflow for facial recognition using a labeled dataset of faces. The goal is to classify images as "Arnie" vs "Non‑Arnie" using scikit‑learn pipelines and common classifiers.

## Project Structure
- `notebook.ipynb`: Main analysis notebook with data loading, modeling, and evaluation.
- `data/lfw_arnie_nonarnie.csv`: Tabular dataset with features and a `Label` column.

## Requirements
- Python 3.9+ (tested on Windows)
- Packages: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

Install dependencies:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Quick Start
1. Ensure the CSV exists at `data/lfw_arnie_nonarnie.csv`.
2. Activate your environment and install dependencies (see above).
3. Open `notebook.ipynb` in VS Code or Jupyter and run the cells in order.

## Dataset
- Input: Tabular features representing faces; label column: `Label` (binary).
- Splits: Stratified train/test split to preserve class balance.

## Methodology
- Load data and basic sanity checks (`head()`, missing values).
- Train/test split with `train_test_split(..., stratify=y)`.
- Model candidates:
  - KNN with neighbor sweep and performance visualization.
  - Logistic Regression with scaling and hyperparameter search (`C`).
  - SVM with scaling and hyperparameter search (`C`).
- Cross‑validation via `KFold` and `GridSearchCV` (where applicable).
- Metrics: Accuracy, Precision, Recall, F1; confusion matrix visualization.

## Reproducibility Notes
- Set `random_state` consistently for splits and CV where available.
- Fit scalers/transformers on training folds only to avoid leakage.
- Keep prediction outputs aligned with original indices for analysis.

## Results
- The notebook prints the best model, CV score, parameters, and test metrics.
- Confusion matrix plot provides a quick visual of classification performance.

## Next Steps (Ideas)
- Add feature engineering (e.g., PCA, HOG) before classifiers.
- Tune additional hyperparameters (SVM kernels, class weights).
- Report ROC‑AUC and precision‑recall curves.
- Persist trained model and pipeline for inference.

## How to Use in VS Code
- Open the folder.
- Select the Python interpreter from `.venv`.
- Run the notebook `notebook.ipynb`, or convert key steps into a Python script if preferred.

## Troubleshooting
- Path issues on Windows: use forward slashes or raw strings (e.g., `data/lfw_arnie_nonarnie.csv`).
- If plots don’t render, ensure the cell outputs are enabled and `matplotlib` is installed.
