# 🚀 Churn Prediction — Production Model Comparison CLI

A production-ready command-line tool that executes a full machine learning pipeline to compare multiple models for churn prediction, evaluate them using robust metrics, and export all results in a structured format.

This project demonstrates the transition from exploratory notebook workflows to clean, reusable, and configurable production code.

---

## 🧠 Key Features

- 🔹 End-to-end ML pipeline (load → validate → train → evaluate → save)
- 🔹 Stratified cross-validation for reliable evaluation
- 🔹 PR-AUC based model comparison (best for imbalanced data)
- 🔹 Calibration analysis for probability reliability
- 🔹 Tree vs Linear disagreement analysis
- 🔹 CLI interface with configurable parameters
- 🔹 Dry-run mode for fast validation without training
- 🔹 Structured logging for production debugging

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/m5b-production-cli.git
cd m5b-production-cli

### create virtual environment

python -m venv .venv
# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt

| Argument        | Type     | Description                            |
| --------------- | -------- | -------------------------------------- |
| `--data-path`   | Required | Path to input dataset (CSV)            |
| `--output-dir`  | Optional | Output directory (default: `./output`) |
| `--n-folds`     | Optional | Number of CV folds (default: `5`)      |
| `--random-seed` | Optional | Reproducibility seed (default: `42`)   |
| `--dry-run`     | Flag     | Validate pipeline without training     |

▶️ Usage Examples

✅ Full pipeline run
python compare_models.py --data-path data/telecom_churn.csv

🧪 Dry run (no training)
python compare_models.py --data-path data/telecom_churn.csv --dry-run

All outputs are automatically saved to the specified directory

| File                             | Description                             |
| -------------------------------- | --------------------------------------- |
| `comparison_table.csv`           | Cross-validation results for all models |
| `pr_curves.png`                  | Precision-Recall curves for top models  |
| `calibration_curves.png`         | Calibration plots                       |
| `best_model.joblib`              | Best performing model                   |
| `experiment_log.csv`             | Clean experiment summary                |
| `tree_vs_linear_disagreement.md` | Model disagreement explanation          |

Models Evaluated
Dummy baseline (sanity check)
Logistic Regression (default & class-balanced)
Decision Tree (depth=5)
Random Forest (default & class-balanced)

Evaluation Strategy
Stratified K-Fold Cross Validation
Metrics:
Accuracy
Precision
Recall
F1 Score
PR-AUC (primary metric)

PR-AUC is used as the primary selection metric due to class imbalance, as it better reflects performance on the minority class.

🔍 Advanced Analysis
🔹 Calibration

Evaluates how well predicted probabilities reflect true likelihoods.

🔹 Tree vs Linear Disagreement

Identifies cases where:

Tree models detect nonlinear interactions
Linear models fail due to additive assumptions

This highlights structural differences between model families.

Project Structure
m5b-production-cli/
│
├── compare_models.py
├── README.md
├── requirements.txt
├── data/
│   └── telecom_churn.csv
└── output/

🧪 Dry-Run Mode

The --dry-run flag allows:

Dataset validation
Configuration inspection
Debugging setup issues

Without:

Training models
Consuming compute
⚠️ Error Handling

The script will:

Exit with a non-zero code if:
Dataset is missing
Required columns are absent
Data validation fails

This ensures reliability in production environments.

🧑‍💻 Engineering Practices
Modular design (functions for each pipeline stage)
Logging over print (INFO-level tracking)
Reproducibility via random seed
CLI-based execution (no notebook dependency)
Clean separation between configuration and execution