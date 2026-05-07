# ============================================================
# Legal Judgment Prediction System
# Module: src/prediction.py
# Purpose: Train a Logistic Regression classifier on case
#          embeddings and expose a predict() interface with
#          probability scores and full evaluation metrics.
# ============================================================

"""
Judgment Prediction Pipeline.

Architecture
────────────
Input text → Legal Longformer embedding (768-d) →
StandardScaler (optional) → Logistic Regression → label + probabilities

Why Logistic Regression?
─────────────────────────
• Fast to train and evaluate
• Naturally outputs calibrated class probabilities
• Interpretable — important in legal settings
• Works well on high-quality pretrained embeddings
"""

import sys
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PATHS, PREDICTION, MODELS, TFIDF
from src.logger import logger
from src.embedding import get_embedder, build_embeddings, load_embeddings
from src.preprocessing import load_and_preprocess, clean_text


# ─────────────────────────────────────────────────────────────
# JudgmentPredictor
# ─────────────────────────────────────────────────────────────

class JudgmentPredictor:
    """
    Advanced ensemble predictor combining:
    - Legal embeddings (384-dimensional)
    - TF-IDF features (5000-dimensional)
    - Multiple classifiers (LR, SVC, XGBoost)
    
    Uses soft voting to combine predictions.

    Attributes
    ----------
    model : VotingClassifier or XGBClassifier
        Trained ensemble or gradient boosting classifier.
    label_encoder : LabelEncoder
        Encodes string labels ↔ integers.
    scaler : StandardScaler
        Feature normalisation.
    tfidf_vectorizer : TfidfVectorizer
        Converts text to TF-IDF features.
    classes_ : list[str]
        Human-readable class names.
    """

    def __init__(self) -> None:
        self.model:           Optional[Any]                = None
        self.label_encoder:   Optional[LabelEncoder]       = None
        self.scaler:          Optional[StandardScaler]     = None
        self.tfidf_vectorizer: Optional[TfidfVectorizer]   = None
        self.embedding_scaler: Optional[StandardScaler]    = None
        self.classes_:        Optional[List[str]]          = None
        self._embedder        = get_embedder()
        self._texts_for_inference: Optional[List[str]]    = None

    # ── Training ─────────────────────────────────────────────
    def train(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        texts: Optional[List[str]] = None,
        evaluate: bool = True,
        cv_folds: int  = 5,
    ) -> Dict[str, Any]:
        """
        Train advanced ensemble with embeddings and optional TF-IDF features.

        Parameters
        ----------
        embeddings : np.ndarray, shape (n, dim)
            Pre-computed legal embeddings.
        labels : list[str]
            String labels aligned with embeddings rows.
        texts : list[str], optional
            Original texts for TF-IDF feature generation.
        evaluate : bool
            Run hold-out + cross-validation evaluation after training.
        cv_folds : int
            Number of stratified CV folds.

        Returns
        -------
        dict — evaluation metrics
        """
        logger.info(f"Training Advanced Ensemble on {len(labels)} samples …")

        # ── Encode labels ─────────────────────────────────────
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(labels)
        self.classes_ = list(self.label_encoder.classes_)
        logger.info(f"Classes: {self.classes_}")

        # ── Build features ────────────────────────────────────
        logger.info("Building feature matrix …")
        
        # Scale embeddings
        self.embedding_scaler = StandardScaler()
        X_embeddings = self.embedding_scaler.fit_transform(embeddings)
        
        # Build hybrid features if texts provided and config enables it
        X = X_embeddings
        if PREDICTION.use_tfidf_features and texts:
            logger.info(f"Building TF-IDF features from {len(texts)} texts …")
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=TFIDF.max_features,
                ngram_range=TFIDF.ngram_range,
                sublinear_tf=TFIDF.sublinear_tf,
                min_df=TFIDF.min_df,
                max_df=TFIDF.max_df,
            )
            X_tfidf = self.tfidf_vectorizer.fit_transform(texts).toarray()
            logger.info(f"TF-IDF shape: {X_tfidf.shape}")
            # Concatenate embeddings + TF-IDF
            X = np.hstack([X_embeddings, X_tfidf])
            logger.info(f"Hybrid feature matrix shape: {X.shape}")
        
        # Scale combined features
        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(X)

        # ── Hold-out split ────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=PREDICTION.test_size,
            random_state=PREDICTION.random_state,
            stratify=y,
        )
        logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

        # ── Build ensemble ────────────────────────────────────
        if PREDICTION.use_advanced_ensemble and XGBOOST_AVAILABLE:
            logger.info("Creating advanced ensemble: LR + SVC + XGBoost")
            
            lr = LogisticRegression(
                C=PREDICTION.C,
                max_iter=PREDICTION.max_iter,
                solver=PREDICTION.solver,
                class_weight=PREDICTION.class_weight,
                random_state=PREDICTION.random_state,
                n_jobs=-1,
            )
            
            svc = SVC(
                C=PREDICTION.svc_C,
                kernel=PREDICTION.svc_kernel,
                class_weight=PREDICTION.class_weight,
                random_state=PREDICTION.random_state,
                probability=True,
            )
            
            xgb = XGBClassifier(
                learning_rate=PREDICTION.xgb_learning_rate,
                max_depth=PREDICTION.xgb_max_depth,
                n_estimators=PREDICTION.xgb_n_estimators,
                subsample=PREDICTION.xgb_subsample,
                random_state=PREDICTION.random_state,
                verbosity=0,
            )
            
            self.model = VotingClassifier(
                estimators=[("lr", lr), ("svc", svc), ("xgb", xgb)],
                voting="soft",
                n_jobs=1,  # Avoid nested parallelism
            )
            logger.info("Ensemble components: LR, SVC, XGBoost")
        
        elif PREDICTION.use_advanced_ensemble:
            logger.info("Creating ensemble: Logistic Regression + SVC (XGBoost not available)")
            
            lr = LogisticRegression(
                C=PREDICTION.C,
                max_iter=PREDICTION.max_iter,
                solver=PREDICTION.solver,
                class_weight=PREDICTION.class_weight,
                random_state=PREDICTION.random_state,
                n_jobs=-1,
            )
            
            svc = SVC(
                C=PREDICTION.svc_C,
                kernel=PREDICTION.svc_kernel,
                class_weight=PREDICTION.class_weight,
                random_state=PREDICTION.random_state,
                probability=True,
            )
            
            self.model = VotingClassifier(
                estimators=[("lr", lr), ("svc", svc)],
                voting="soft",
                n_jobs=1,
            )
            logger.info("Ensemble components: LR, SVC")
        
        else:
            logger.info("Creating single model: Logistic Regression")
            self.model = LogisticRegression(
                C=PREDICTION.C,
                max_iter=PREDICTION.max_iter,
                solver=PREDICTION.solver,
                class_weight=PREDICTION.class_weight,
                random_state=PREDICTION.random_state,
                n_jobs=-1,
            )
        
        logger.info("Training model …")
        self.model.fit(X_train, y_train)
        logger.success("Model training complete")

        metrics: Dict[str, Any] = {}
        if evaluate:
            metrics = self._evaluate(X_train, X_test, y_train, y_test, X, y, cv_folds)

        return metrics

    # ── Evaluation ────────────────────────────────────────────
    def _evaluate(
        self,
        X_train: np.ndarray,
        X_test:  np.ndarray,
        y_train: np.ndarray,
        y_test:  np.ndarray,
        X_full:  np.ndarray,
        y_full:  np.ndarray,
        cv_folds: int,
    ) -> Dict[str, Any]:
        """Compute and log comprehensive evaluation metrics."""
        y_pred  = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # AUC (binary) or macro-OVR (multiclass)
        try:
            if len(self.classes_) == 2:
                auc = roc_auc_score(y_test, y_proba[:, 1])
            else:
                auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        except ValueError:
            auc = None

        # Cross-validation accuracy
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            self.model, X_full, y_full, cv=cv, scoring="accuracy", n_jobs=-1
        )

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred).tolist()

        # Full classification report
        report = classification_report(
            y_test, y_pred,
            target_names=self.classes_,
            output_dict=True,
        )

        metrics = {
            "accuracy":       round(float(accuracy), 4),
            "f1_macro":       round(float(f1_macro), 4),
            "f1_weighted":    round(float(f1_weighted), 4),
            "roc_auc":        round(float(auc), 4) if auc is not None else None,
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std":  round(float(cv_scores.std()),  4),
            "confusion_matrix":  cm,
            "classification_report": report,
            "n_train":        int(len(X_train)),
            "n_test":         int(len(X_test)),
            "classes":        self.classes_,
        }

        # Pretty-print
        logger.success(
            f"Evaluation complete\n"
            f"  Accuracy:    {metrics['accuracy']:.4f}\n"
            f"  F1 (macro):  {metrics['f1_macro']:.4f}\n"
            f"  ROC-AUC:     {metrics['roc_auc']}\n"
            f"  CV Acc:      {metrics['cv_accuracy_mean']:.4f} "
            f"± {metrics['cv_accuracy_std']:.4f}"
        )

        # Save metrics to disk
        with open(PATHS.metrics_json, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved → {PATHS.metrics_json}")

        return metrics

    # ── Inference ─────────────────────────────────────────────
    def predict(
        self,
        text: str,
    ) -> Dict[str, Any]:
        """
        Predict the judgment outcome for a single case text.
        Uses hybrid features (embeddings + optional TF-IDF).

        Parameters
        ----------
        text : str
            Raw or cleaned legal case text.

        Returns
        -------
        dict with keys:
            predicted_label : str       — e.g. 'guilty'
            confidence      : float     — probability of predicted class [0, 1]
            probabilities   : dict      — {class_name: probability, …}
            cleaned_text    : str
        """
        self._check_fitted()

        cleaned = clean_text(text)
        
        # Generate embedding
        embedding = self._embedder.embed_text(cleaned)
        embedding_scaled = self.embedding_scaler.transform(embedding.reshape(1, -1))
        
        # Build features
        features = embedding_scaled
        if PREDICTION.use_tfidf_features and self.tfidf_vectorizer is not None:
            tfidf_feat = self.tfidf_vectorizer.transform([cleaned]).toarray()
            features = np.hstack([embedding_scaled, tfidf_feat])
        
        # Scale combined features
        features_scaled = self.scaler.transform(features)

        class_idx  = self.model.predict(features_scaled)[0]
        class_proba = self.model.predict_proba(features_scaled)[0]

        label = self.label_encoder.inverse_transform([class_idx])[0]
        confidence = float(class_proba[class_idx])

        probabilities = {
            cls: round(float(prob), 4)
            for cls, prob in zip(self.classes_, class_proba)
        }

        logger.info(
            f"Prediction: {label.upper()}  (confidence={confidence:.2%})"
        )
        return {
            "predicted_label": label,
            "confidence":      round(confidence, 4),
            "probabilities":   probabilities,
            "cleaned_text":    cleaned,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict outcomes for multiple case texts."""
        return [self.predict(t) for t in texts]

    # ── Persistence ───────────────────────────────────────────
    def save(self) -> None:
        """Persist model, scalers, vectorizer, and label encoder to disk."""
        self._check_fitted()
        PATHS.models_dir.mkdir(parents=True, exist_ok=True)

        with open(PATHS.model_pkl,        "wb") as f: pickle.dump(self.model,              f)
        with open(PATHS.scaler_pkl,       "wb") as f: pickle.dump(self.scaler,             f)
        with open(PATHS.embedding_scaler, "wb") as f: pickle.dump(self.embedding_scaler,   f)
        with open(PATHS.label_encoder,    "wb") as f: pickle.dump(self.label_encoder,      f)
        
        if self.tfidf_vectorizer is not None:
            with open(PATHS.tfidf_vectorizer_pkl, "wb") as f:
                pickle.dump(self.tfidf_vectorizer, f)

        logger.success(
            f"Model artefacts saved:\n"
            f"  {PATHS.model_pkl}\n"
            f"  {PATHS.scaler_pkl}\n"
            f"  {PATHS.embedding_scaler}\n"
            f"  {PATHS.label_encoder}"
        )
        if self.tfidf_vectorizer is not None:
            logger.info(f"  {PATHS.tfidf_vectorizer_pkl}")

    def load(self) -> "JudgmentPredictor":
        """Load model artefacts from disk (in-place)."""
        for path, attr in [
            (PATHS.model_pkl,        "model"),
            (PATHS.scaler_pkl,       "scaler"),
            (PATHS.embedding_scaler, "embedding_scaler"),
            (PATHS.label_encoder,    "label_encoder"),
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"{attr} not found at {path}. Run training first."
                )
            with open(path, "rb") as f:
                setattr(self, attr, pickle.load(f))
        
        # Load TF-IDF vectorizer if it exists
        if PATHS.tfidf_vectorizer_pkl.exists():
            with open(PATHS.tfidf_vectorizer_pkl, "rb") as f:
                self.tfidf_vectorizer = pickle.load(f)

        self.classes_ = list(self.label_encoder.classes_)
        logger.success(f"Predictor loaded from disk  classes={self.classes_}")
        return self

    # ── Guard ─────────────────────────────────────────────────
    def _check_fitted(self) -> None:
        if self.model is None or self.label_encoder is None:
            raise RuntimeError(
                "Predictor is not fitted. Call train() or load() first."
            )


# ─────────────────────────────────────────────────────────────
# Factory helpers
# ─────────────────────────────────────────────────────────────

def train_and_save(force_rebuild_embeddings: bool = False) -> Dict[str, Any]:
    """
    Full training pipeline:
      1. Load + preprocess dataset
      2. Build / load embeddings
      3. Train Logistic Regression
      4. Evaluate and print metrics
      5. Save model to disk

    Parameters
    ----------
    force_rebuild_embeddings : bool

    Returns
    -------
    dict — evaluation metrics
    """
    df = load_and_preprocess(save=True)
    texts    = df["cleaned_text"].tolist()
    labels   = df["label"].tolist()
    case_ids = df["case_id"].tolist()

    embeddings = build_embeddings(texts, case_ids, force_rebuild=force_rebuild_embeddings)

    predictor = JudgmentPredictor()
    metrics   = predictor.train(embeddings, labels, texts=texts)
    predictor.save()

    return metrics


def load_predictor() -> JudgmentPredictor:
    """Load a pre-trained predictor from disk."""
    return JudgmentPredictor().load()


# ─────────────────────────────────────────────────────────────
# CLI entrypoint
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    metrics = train_and_save(force_rebuild_embeddings=False)
    print("\n── Evaluation Metrics ──")
    for k, v in metrics.items():
        if k not in ("confusion_matrix", "classification_report"):
            print(f"  {k:<28}: {v}")
