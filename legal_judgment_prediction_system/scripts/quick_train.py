"""
quick_train.py — Fast model training (LR only, no SVC/CV).
Saves all required artefacts so the API loads without errors.

Usage:
    python scripts/quick_train.py
"""

import sys
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PATHS, PREDICTION, TFIDF
from src.embedding import load_embeddings
from src.preprocessing import load_and_preprocess

print("=== Quick Train ===")

# 1. Load preprocessed data
print("[1/4] Loading preprocessed data...")
df = load_and_preprocess(save=False)
labels  = df["label"].tolist()
texts   = df["cleaned_text"].tolist()
print(f"      {len(df)} cases loaded")

# 2. Load cached embeddings
print("[2/4] Loading cached embeddings...")
embeddings, case_ids = load_embeddings()
print(f"      Embeddings shape: {embeddings.shape}")

# 3. Build features
print("[3/4] Building features (embeddings + TF-IDF)...")

embedding_scaler = StandardScaler()
X_emb = embedding_scaler.fit_transform(embeddings)

tfidf = TfidfVectorizer(
    max_features=TFIDF.max_features,
    ngram_range=TFIDF.ngram_range,
    sublinear_tf=TFIDF.sublinear_tf,
    min_df=TFIDF.min_df,
    max_df=TFIDF.max_df,
)
X_tfidf = tfidf.fit_transform(texts).toarray()
print(f"      TF-IDF shape: {X_tfidf.shape}")

X = np.hstack([X_emb, X_tfidf])
print(f"      Hybrid feature matrix: {X.shape}")

scaler = StandardScaler()
X = scaler.fit_transform(X)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)
classes = list(label_encoder.classes_)
print(f"      Classes: {classes}")

# 4. Train Logistic Regression only (fast)
print("[4/4] Training Logistic Regression (fast)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=PREDICTION.test_size,
    random_state=PREDICTION.random_state, stratify=y
)

model = LogisticRegression(
    C=PREDICTION.C,
    max_iter=PREDICTION.max_iter,
    solver=PREDICTION.solver,
    class_weight=PREDICTION.class_weight,
    random_state=PREDICTION.random_state,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred, average="macro", zero_division=0)
print(f"      Accuracy: {acc:.4f}  |  F1 (macro): {f1:.4f}")

# Save metrics
metrics = {
    "accuracy": round(float(acc), 4),
    "f1_macro": round(float(f1), 4),
    "n_train": int(len(X_train)),
    "n_test":  int(len(X_test)),
    "classes": classes,
}
with open(PATHS.metrics_json, "w") as f:
    json.dump(metrics, f, indent=2)

# Save all artefacts
PATHS.models_dir.mkdir(parents=True, exist_ok=True)
with open(PATHS.model_pkl,            "wb") as f: pickle.dump(model,            f)
with open(PATHS.scaler_pkl,           "wb") as f: pickle.dump(scaler,           f)
with open(PATHS.embedding_scaler,     "wb") as f: pickle.dump(embedding_scaler, f)
with open(PATHS.label_encoder,        "wb") as f: pickle.dump(label_encoder,    f)
with open(PATHS.tfidf_vectorizer_pkl, "wb") as f: pickle.dump(tfidf,            f)

print()
print("=== Done! All model artefacts saved ===")
print(f"  model_pkl:        {PATHS.model_pkl}")
print(f"  scaler_pkl:       {PATHS.scaler_pkl}")
print(f"  embedding_scaler: {PATHS.embedding_scaler}")
print(f"  label_encoder:    {PATHS.label_encoder}")
print(f"  tfidf_vectorizer: {PATHS.tfidf_vectorizer_pkl}")
print()
print("Restart the API server to pick up the new model.")
