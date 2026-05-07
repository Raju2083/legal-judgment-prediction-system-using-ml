#!/usr/bin/env python
# ============================================================
# Legal Judgment Prediction System
# Script: scripts/hyperparameter_tuning.py
# Purpose: Perform GridSearchCV to find optimal hyperparameters
#          for Logistic Regression + SVC ensemble
#
# Usage:
#   python scripts/hyperparameter_tuning.py
# ============================================================

import sys
import time
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PATHS, PREDICTION
from src.logger import logger
from src.preprocessing import load_and_preprocess
from src.embedding import build_embeddings


def tune_hyperparameters() -> Dict[str, Any]:
    """
    Grid search for optimal C values for Logistic Regression and SVC.
    
    Tests combinations:
    - LR C values: [0.001, 0.01, 0.1, 1, 10]
    - SVC C values: [0.1, 1, 10, 100]
    
    Uses 5-fold stratified cross-validation.
    """
    start = time.time()
    
    logger.info("=" * 70)
    logger.info(" Hyperparameter Tuning — Legal Judgment Prediction System")
    logger.info("=" * 70)

    # ── Step 1: Load data and embeddings ───────────────────────
    logger.info("\n[1/3] Loading preprocessed data and embeddings …")
    df = load_and_preprocess(save=False)
    labels = df["label"].tolist()
    case_ids = df["case_id"].tolist()
    
    embeddings = build_embeddings(
        texts=df["cleaned_text"].tolist(),
        case_ids=case_ids,
        force_rebuild=False,
    )
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)
    
    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(embeddings)
    
    logger.success(f"Data loaded: {len(X)} samples, {X.shape[1]} features")
    logger.info(f"Classes: {list(label_encoder.classes_)}")

    # ── Step 2: Define parameter grid ────────────────────────────
    logger.info("\n[2/3] Setting up grid search …")
    
    # For Voting Classifier ensemble
    param_grid = {
        "lr__C": [0.001, 0.01, 0.1, 1.0, 10.0],
        "svc__C": [0.1, 1.0, 10.0, 100.0],
    }
    
    # Create base classifiers
    lr = LogisticRegression(
        max_iter=500,
        solver="lbfgs",
        class_weight="balanced",
        random_state=123,
        n_jobs=-1,
    )
    
    svc = SVC(
        kernel="rbf",
        class_weight="balanced",
        random_state=123,
        probability=True,
        n_jobs=-1,
    )
    
    # Create voting classifier
    voting_clf = VotingClassifier(
        estimators=[("lr", lr), ("svc", svc)],
        voting="soft",
        n_jobs=-1,
    )
    
    logger.info(f"Parameter grid:\n{json.dumps({k: str(v) for k, v in param_grid.items()}, indent=2)}")

    # ── Step 3: Run grid search ──────────────────────────────────
    logger.info("\n[3/3] Running grid search (5-fold cross-validation) …")
    logger.info("This may take 30-60 minutes depending on dataset size…\n")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        voting_clf,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=1,  # Sequential to avoid nested parallelism
        verbose=2,
    )
    
    grid_search.fit(X, y)
    
    elapsed = time.time() - start
    
    # ── Results ───────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.success(" Grid Search Complete!")
    logger.info("=" * 70)
    
    results = {
        "best_params": grid_search.best_params_,
        "best_cv_score": round(float(grid_search.best_score_), 4),
        "elapsed_seconds": round(elapsed, 1),
        "n_candidates": len(grid_search.cv_results_["params"]),
    }
    
    logger.info(f"\nBest CV Accuracy: {results['best_cv_score']:.4f}")
    logger.info(f"Best Parameters:\n")
    for key, value in results['best_params'].items():
        logger.info(f"  {key}: {value}")
    
    logger.info(f"\nTime elapsed: {results['elapsed_seconds']}s")
    logger.info(f"Total candidates evaluated: {results['n_candidates']}")
    
    # ── Top 10 results ────────────────────────────────────────────
    logger.info("\nTop 10 Parameter Combinations:")
    logger.info("-" * 70)
    
    results_df = pd.DataFrame(grid_search.cv_results_)
    top_results = results_df.nlargest(10, "mean_test_score")[
        ["param_lr__C", "param_svc__C", "mean_test_score", "std_test_score"]
    ].copy()
    
    for idx, row in top_results.iterrows():
        logger.info(
            f"  LR_C={row['param_lr__C']:>6} | SVC_C={row['param_svc__C']:>6.1f} | "
            f"Accuracy={row['mean_test_score']:.4f} ± {row['std_test_score']:.4f}"
        )
    
    # ── Save results ──────────────────────────────────────────────
    results_path = PATHS.root / "hyperparameter_tuning_results.json"
    
    results_to_save = {
        "best_params": results["best_params"],
        "best_cv_score": results["best_cv_score"],
        "elapsed_seconds": results["elapsed_seconds"],
        "recommendation": (
            f"Update config.py: "
            f"PREDICTION.C = {results['best_params']['lr__C']}, "
            f"PREDICTION.svc_C = {results['best_params']['svc__C']}"
        ),
        "top_10_results": [
            {
                "lr_c": float(row["param_lr__C"]),
                "svc_c": float(row["param_svc__C"]),
                "accuracy_mean": float(row["mean_test_score"]),
                "accuracy_std": float(row["std_test_score"]),
            }
            for _, row in top_results.iterrows()
        ],
    }
    
    with open(results_path, "w") as f:
        json.dump(results_to_save, f, indent=2)
    
    logger.success(f"\nResults saved → {results_path}")
    
    logger.info("\n" + "=" * 70)
    logger.info(" RECOMMENDATION:")
    logger.info("=" * 70)
    logger.info(results_to_save["recommendation"])
    logger.info("=" * 70)
    
    return results_to_save


if __name__ == "__main__":
    try:
        tune_hyperparameters()
    except Exception as e:
        logger.error(f"Hyperparameter tuning failed: {e}", exc_info=True)
        sys.exit(1)
