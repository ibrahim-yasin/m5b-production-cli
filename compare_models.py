"""
Module 5 Week B — Stretch: Production CLI Model Comparison

Run:
python compare_models.py --data-path data/telecom_churn.csv

Dry run:
python compare_models.py --data-path data/telecom_churn.csv --dry-run
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump

from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_FEATURES = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "senior_citizen",
    "has_partner",
    "has_dependents",
    "contract_months",
]

TARGET_COLUMN = "churned"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a production model comparison pipeline for churn prediction."
    )

    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to the input CSV dataset.",
    )

    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Directory where results and plots will be saved. Default: ./output",
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds. Default: 5",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility. Default: 42",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and show pipeline configuration without training models.",
    )

    return parser.parse_args()


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_data(data_path):
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    logging.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logging.info(f"Loaded dataset with shape {df.shape}")

    return df


def validate_data(df):
    required_columns = NUMERIC_FEATURES + [TARGET_COLUMN]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df[required_columns].isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values in required columns.")

    logging.info("Data validation passed")
    logging.info(f"Target distribution:\n{df[TARGET_COLUMN].value_counts(normalize=True)}")


def split_data(df, random_seed):
    X = df[NUMERIC_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_seed,
        stratify=y,
    )

    logging.info(
        f"Split data: {len(X_train)} train rows, {len(X_test)} test rows, "
        f"train churn rate: {y_train.mean():.2%}"
    )

    return X_train, X_test, y_train, y_test


def define_models(random_seed):
    return {
        "Dummy": Pipeline([
            ("scaler", "passthrough"),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        "LR_default": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=random_seed)),
        ]),
        "LR_balanced": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_seed,
            )),
        ]),
        "DT_depth5": Pipeline([
            ("scaler", "passthrough"),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=random_seed)),
        ]),
        "RF_default": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=random_seed,
            )),
        ]),
        "RF_balanced": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight="balanced",
                random_state=random_seed,
            )),
        ]),
    }


def run_cv_comparison(models, X, y, n_splits, random_seed):
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )

    results = []

    for name, pipeline in models.items():
        logging.info(f"Running CV for model: {name}")

        accuracy_scores = []
        precision_scores = []
        recall_scores = []
        f1_scores = []
        pr_auc_scores = []

        for train_idx, val_idx in skf.split(X, y):
            X_train_fold = X.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_train_fold = y.iloc[train_idx]
            y_val_fold = y.iloc[val_idx]

            model = clone(pipeline)
            model.fit(X_train_fold, y_train_fold)

            y_pred = model.predict(X_val_fold)
            y_proba = model.predict_proba(X_val_fold)[:, 1]

            accuracy_scores.append(accuracy_score(y_val_fold, y_pred))
            precision_scores.append(precision_score(y_val_fold, y_pred, zero_division=0))
            recall_scores.append(recall_score(y_val_fold, y_pred, zero_division=0))
            f1_scores.append(f1_score(y_val_fold, y_pred, zero_division=0))
            pr_auc_scores.append(average_precision_score(y_val_fold, y_proba))

        results.append({
            "model": name,
            "accuracy_mean": np.mean(accuracy_scores),
            "accuracy_std": np.std(accuracy_scores),
            "precision_mean": np.mean(precision_scores),
            "precision_std": np.std(precision_scores),
            "recall_mean": np.mean(recall_scores),
            "recall_std": np.std(recall_scores),
            "f1_mean": np.mean(f1_scores),
            "f1_std": np.std(f1_scores),
            "pr_auc_mean": np.mean(pr_auc_scores),
            "pr_auc_std": np.std(pr_auc_scores),
        })

    return pd.DataFrame(results)


def save_comparison_table(results_df, output_dir):
    output_path = Path(output_dir) / "comparison_table.csv"
    results_df.to_csv(output_path, index=False)
    logging.info(f"Saved comparison table to {output_path}")


def fit_models(models, X_train, y_train):
    fitted_models = {}

    for name, pipeline in models.items():
        logging.info(f"Fitting final model: {name}")
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

    return fitted_models


def plot_pr_curves_top3(models, X_test, y_test, output_dir):
    output_path = Path(output_dir) / "pr_curves.png"

    pr_auc_scores = []

    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_proba)
        pr_auc_scores.append((name, pr_auc))

    top3 = sorted(pr_auc_scores, key=lambda x: x[1], reverse=True)[:3]

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, pr_auc in top3:
        PrecisionRecallDisplay.from_estimator(
            models[name],
            X_test,
            y_test,
            ax=ax,
            name=f"{name} (PR-AUC={pr_auc:.3f})",
        )

    ax.set_title("Precision-Recall Curves for Top 3 Models")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved PR curves to {output_path}")


def plot_calibration_top3(models, X_test, y_test, output_dir):
    output_path = Path(output_dir) / "calibration_curves.png"

    pr_auc_scores = []

    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_proba)
        pr_auc_scores.append((name, pr_auc))

    top3 = sorted(pr_auc_scores, key=lambda x: x[1], reverse=True)[:3]

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, pr_auc in top3:
        CalibrationDisplay.from_estimator(
            models[name],
            X_test,
            y_test,
            n_bins=10,
            ax=ax,
            name=f"{name} (PR-AUC={pr_auc:.3f})",
        )

    ax.set_title("Calibration Curves for Top 3 Models")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logging.info(f"Saved calibration curves to {output_path}")


def save_best_model(best_model, output_dir):
    output_path = Path(output_dir) / "best_model.joblib"
    dump(best_model, output_path)
    logging.info(f"Saved best model to {output_path}")


def log_experiment(results_df, output_dir):
    output_path = Path(output_dir) / "experiment_log.csv"

    log_df = results_df[
        ["model", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "pr_auc_mean"]
    ].copy()

    log_df.rename(columns={
        "model": "model_name",
        "accuracy_mean": "accuracy",
        "precision_mean": "precision",
        "recall_mean": "recall",
        "f1_mean": "f1",
        "pr_auc_mean": "pr_auc",
    }, inplace=True)

    log_df["timestamp"] = datetime.now().isoformat()
    log_df.to_csv(output_path, index=False)

    logging.info(f"Saved experiment log to {output_path}")


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test, y_test, min_diff=0.15):
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    lr_proba = lr_model.predict_proba(X_test)[:, 1]

    prob_diff = np.abs(rf_proba - lr_proba)
    max_idx = np.argmax(prob_diff)

    if prob_diff[max_idx] < min_diff:
        return None

    sample_features = X_test.iloc[max_idx]

    return {
        "sample_idx": int(X_test.index[max_idx]),
        "feature_values": {
            feature: sample_features[feature] for feature in NUMERIC_FEATURES
        },
        "rf_proba": float(rf_proba[max_idx]),
        "lr_proba": float(lr_proba[max_idx]),
        "prob_diff": float(prob_diff[max_idx]),
        "true_label": int(y_test.iloc[max_idx]),
    }


def save_disagreement_analysis(disagreement, output_dir):
    output_path = Path(output_dir) / "tree_vs_linear_disagreement.md"

    if disagreement is None:
        content = "# Tree vs. Linear Disagreement Analysis\n\nNo disagreement found above the threshold.\n"
    else:
        lines = [
            "# Tree vs. Linear Disagreement Analysis",
            "",
            "## Sample Details",
            "",
            f"- **Test-set index:** {disagreement['sample_idx']}",
            f"- **True label:** {disagreement['true_label']}",
            f"- **RF predicted P(churn=1):** {disagreement['rf_proba']:.4f}",
            f"- **LR predicted P(churn=1):** {disagreement['lr_proba']:.4f}",
            f"- **Probability difference:** {disagreement['prob_diff']:.4f}",
            "",
            "## Feature Values",
            "",
        ]

        for feat, val in disagreement["feature_values"].items():
            lines.append(f"- **{feat}:** {val}")

        lines.extend([
            "",
            "## Structural Explanation",
            "",
            "The random forest can capture threshold effects and feature interactions.",
            "The logistic regression model is linear, so it may assign a smoother risk score.",
            "This sample shows where the two model types disagree most strongly.",
            "",
        ])

        content = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    logging.info(f"Saved disagreement analysis to {output_path}")


def dry_run_report(args, df, models):
    logging.info("Dry run mode enabled. No models will be trained.")
    logging.info("Pipeline configuration:")
    logging.info(f"Data path: {args.data_path}")
    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"CV folds: {args.n_folds}")
    logging.info(f"Random seed: {args.random_seed}")
    logging.info(f"Models to compare: {list(models.keys())}")
    logging.info(f"Dataset shape: {df.shape}")
    logging.info(f"Target distribution:\n{df[TARGET_COLUMN].value_counts(normalize=True)}")


def train_and_evaluate(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data_path)
    validate_data(df)

    models = define_models(args.random_seed)

    if args.dry_run:
        dry_run_report(args, df, models)
        return

    X_train, X_test, y_train, y_test = split_data(df, args.random_seed)

    results_df = run_cv_comparison(
        models=models,
        X=X_train,
        y=y_train,
        n_splits=args.n_folds,
        random_seed=args.random_seed,
    )

    logging.info("\nModel comparison table:\n%s", results_df.to_string(index=False))

    save_comparison_table(results_df, output_dir)

    fitted_models = fit_models(models, X_train, y_train)

    plot_pr_curves_top3(fitted_models, X_test, y_test, output_dir)
    plot_calibration_top3(fitted_models, X_test, y_test, output_dir)

    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    logging.info(f"Best model by PR-AUC: {best_name}")

    save_best_model(fitted_models[best_name], output_dir)
    log_experiment(results_df, output_dir)

    disagreement = find_tree_vs_linear_disagreement(
        fitted_models["RF_default"],
        fitted_models["LR_default"],
        X_test,
        y_test,
    )

    save_disagreement_analysis(disagreement, output_dir)

    logging.info(f"All results saved to {output_dir}")


def main():
    setup_logging()
    args = parse_args()

    try:
        train_and_evaluate(args)
    except Exception as error:
        logging.error(str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()