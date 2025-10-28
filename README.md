# Supervised Learning — Notes and Examples

These are my learning notes and small example scripts from studying supervised machine learning. The repository contains simple, self-contained Python scripts I wrote while learning — they're primarily educational, not production-ready. At the moment I have implemented only supervised learning models.

## What you'll find here

Folder structure and a short description of the scripts (as they exist in this workspace):

- `Decision Trees/`
  - `Car.py` — Decision tree example on a car dataset (classification)
  - `LoanApporval.py` — Decision tree for loan approval (classification)
- `KNN/`
  - `Car.py` — k-Nearest Neighbors example for a car dataset
  - `Churn.py` — KNN used for a simple churn classification example
- `Logistic Regression/`
  - `PassFail.py` — logistic regression for a pass/fail-style dataset
  - `Promotion.py` — logistic regression for predicting promotions
- `Nave Bayes/` (folder name preserved; these are Naive Bayes variants)
  - `Bernoulli.py` — Bernoulli Naive Bayes example (binary features)
  - `Gauss.py` — Gaussian Naive Bayes (continuous features)
  - `Multi.py` — Multinomial Naive Bayes (count data)
- `Random Forest/`
  - `Car.py` — random forest example for the car dataset
  - `Disease.py` — random forest for a simple disease prediction example
- `SVM/`
  - `PassFail.py` — SVM classifier for pass/fail dataset
  - `Spam.py` — SVM used for spam detection (binary classification)

## Purpose / Intent

These files are my personal notes and small experiments while learning supervised machine learning algorithms. They show basic dataset loading, preprocessing, model training, and simple evaluation (accuracy, confusion matrix, etc.). Use them to study how each algorithm is applied to small example datasets.

## How to run (Windows PowerShell)

1. (Optional but recommended) Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

3. Run an example script from the repository root. Because some folder names contain spaces, quote the path:

```powershell
python "Decision Trees/Car.py"
python "KNN/Churn.py"
```

Each script is self-contained; check the top of each file for dataset loading instructions or inline comments about expected CSV files. If a script expects a dataset file that isn't present, either modify the script to point to your dataset or create a small synthetic dataset following the script's comments.

## Suggested requirements

I included a minimal `requirements.txt` with the common packages used in these experiments. If you need plotting or additional helpers, add them as needed.

## Notes and assumptions

- This repository contains supervised learning examples only (classification/regression). No unsupervised or reinforcement learning experiments are included yet.
- Scripts were written as learning notes: readability and clarity were prioritized over production concerns (no packaging, limited error handling).
- Filenames and folder names are preserved as they are in the workspace (for example, the folder `Nave Bayes` — which contains Naive Bayes variants — is left as-is).

## Next steps (ideas)

- Add a `README` for each folder explaining input datasets and expected outputs.
- Add a small `datasets/` folder with tiny example CSV files so scripts run out-of-the-box.
- Add tests or a simple runner script that executes each example and reports basic metrics.

---

If you want, I can also:
- create a small `datasets/` folder with tiny sample CSVs for the examples,
- generate per-folder READMEs with explicit input/output notes, or
- create a single runner script that executes all examples and collects metrics.

Tell me which next step you'd like and I'll implement it.
