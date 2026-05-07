# ============================================================
# Legal Judgment Prediction System - Configuration
# ============================================================

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# ── Root paths ────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent

@dataclass
class PathConfig:
    """All filesystem paths used across the project."""
    root:             Path = ROOT_DIR
    data_dir:         Path = ROOT_DIR / "data"
    models_dir:       Path = ROOT_DIR / "models"
    embeddings_dir:   Path = ROOT_DIR / "embeddings"
    retrieval_dir:    Path = ROOT_DIR / "retrieval"
    logs_dir:         Path = ROOT_DIR / "logs"
    cache_dir:        Path = ROOT_DIR / ".cache"

    # Key files
    cases_csv:        Path = ROOT_DIR / "data"     / "cases.csv"
    model_pkl:        Path = ROOT_DIR / "models"   / "logistic_model.pkl"
    label_encoder:    Path = ROOT_DIR / "models"   / "label_encoder.pkl"
    scaler_pkl:       Path = ROOT_DIR / "models"   / "scaler.pkl"
    embedding_scaler: Path = ROOT_DIR / "models"   / "embedding_scaler.pkl"
    embeddings_npy:   Path = ROOT_DIR / "embeddings" / "case_embeddings.npy"
    case_ids_npy:     Path = ROOT_DIR / "embeddings" / "case_ids.npy"
    tfidf_vectorizer_pkl: Path = ROOT_DIR / "models" / "tfidf_vectorizer.pkl"
    processed_csv:    Path = ROOT_DIR / "data"     / "processed_cases.csv"
    faiss_index:      Path = ROOT_DIR / "retrieval"  / "faiss_index.bin"
    metrics_json:     Path = ROOT_DIR / "models"   / "metrics.json"

    def make_dirs(self):
        """Create all directories if they do not exist."""
        for attr in vars(self).values():
            if isinstance(attr, Path) and not attr.suffix:
                attr.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """Embedding and prediction model settings."""
    # Standard S-BERT model for robust legal embeddings
    embedding_model:   str  = "sentence-transformers/all-MiniLM-L12-v2"
    # Fallback: same model to ensure consistency
    fallback_model:    str  = "sentence-transformers/all-MiniLM-L12-v2"
    # Max token length for the transformer
    max_length:        int  = 512
    # Dimensionality of the embedding vector
    embedding_dim:     int  = 384
    # Batch size for encoding multiple texts
    batch_size:        int  = 16  # Reduced for better memory utilization
    # Use GPU if available
    device:            str  = "auto"   # "cpu" | "cuda" | "auto"


@dataclass
class RetrievalConfig:
    """FAISS similarity search settings."""
    top_k:            int   = 5          # Number of similar cases to return
    similarity_metric: str  = "cosine"   # "cosine" or "l2"
    # FAISS index type: "flat" (exact) or "ivf" (approximate, faster for large corpora)
    index_type:       str   = "flat"
    nlist:            int   = 10         # IVF number of clusters (used when index_type="ivf")
    nprobe:           int   = 5          # IVF probe count at query time


@dataclass
class TfidfConfig:
    """TF-IDF Vectorizer settings for hybrid features."""
    max_features:     int   = 5000       # Reduced from 100k for better signal
    ngram_range:      tuple = (1, 3)
    sublinear_tf:     bool  = True
    min_df:           int   = 2          # Must appear in at least 2 documents
    max_df:           float = 0.95       # Remove too-common terms

@dataclass
class PredictionConfig:
    """Advanced ensemble classifier settings."""
    # Logistic Regression parameters
    C:                float = 0.01       # Stronger regularization
    class_weight:     str   = "balanced" # Handle imbalanced labels
    max_iter:         int   = 1000       # More iterations for convergence
    solver:           str   = "lbfgs"    # Better for multiclass
    test_size:        float = 0.2
    random_state:     int   = 123
    cv_folds:         int   = 5
    
    # SVC parameters for ensemble
    svc_C:            float = 1.0        # Optimized from baseline
    svc_kernel:       str   = "rbf"      # RBF kernel for non-linear
    
    # XGBoost parameters (NEW)
    xgb_learning_rate: float = 0.05      # Conservative learning
    xgb_max_depth:    int   = 5
    xgb_n_estimators: int   = 100
    xgb_subsample:    float = 0.8
    
    # Ensemble strategy
    use_advanced_ensemble: bool = True   # Use LR + SVC + XGBoost + extra features
    use_tfidf_features: bool = True      # Combine TF-IDF with embeddings


@dataclass
class RAGConfig:
    """Retrieval-Augmented Generation settings."""
    # Number of retrieved cases to include in the reasoning prompt
    context_cases:    int   = 3
    # Maximum characters from each retrieved case to include
    max_case_chars:   int   = 400
    # Anthropic model used for generation (swapped in the API call)
    llm_model:        str   = "claude-sonnet-4-20250514"
    max_tokens:       int   = 800
    temperature:      float = 0.3


@dataclass
class APIConfig:
    """FastAPI server settings."""
    host:             str   = os.getenv("API_HOST", "0.0.0.0")
    port:             int   = int(os.getenv("PORT", os.getenv("API_PORT", "8000")))
    reload:           bool  = os.getenv("API_RELOAD", "false").lower() == "true"
    workers:          int   = int(os.getenv("API_WORKERS", "1"))
    log_level:        str   = os.getenv("API_LOG_LEVEL", "info")
    cors_origins:     List[str] = field(default_factory=lambda: ["*"])


@dataclass
class PreprocessConfig:
    """Text cleaning settings - aggressive preservation of legal signal."""
    remove_stopwords: bool  = True
    lemmatize:        bool  = False
    min_text_length:  int   = 50         # Increased minimum - shorter texts are noise
    # MINIMAL stopwords - only generic words, preserve all legal terminology
    legal_stopwords:  List[str] = field(default_factory=lambda: [])


PATHS      = PathConfig()
MODELS     = ModelConfig()
RETRIEVAL  = RetrievalConfig()
TFIDF      = TfidfConfig()
PREDICTION = PredictionConfig()
RAG        = RAGConfig()
API        = APIConfig()
PREPROCESS = PreprocessConfig()

# Ensure all directories exist when this module is first imported
PATHS.make_dirs()
