# ============================================================
# Legal Judgment Prediction System
# Module: src/embedding.py
# Purpose: Generate dense vector embeddings for legal case
#          text using Legal Longformer.
#          Includes disk-caching to avoid re-encoding.
# ============================================================

"""
Embedding generation with Legal Longformer.

Architecture choice
───────────────────
lexlms/legal-longformer-base is a Longformer model pre-trained on
legal corpora, supporting sequences up to 4096 tokens. It
produces 768-dimensional embeddings well-suited for legal
similarity search over long documents.

We use mean-pooling over the last hidden states as the sentence
embedding — this outperforms [CLS] token alone for retrieval.

Caching strategy
─────────────────
Embeddings are expensive to compute.  After the first run the
.npy arrays are written to disk so subsequent calls just load
them from the cache directory.
"""

import sys
import hashlib
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PATHS, MODELS
from src.logger import logger


# ─────────────────────────────────────────────────────────────
# Device selection
# ─────────────────────────────────────────────────────────────

def _resolve_device() -> str:
    """Return 'cuda' if a GPU is available and config allows it, else 'cpu'."""
    if MODELS.device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return MODELS.device


# ─────────────────────────────────────────────────────────────
# LegalEmbedder class
# ─────────────────────────────────────────────────────────────

class LegalEmbedder:
    """
    Wraps a HuggingFace transformer model to produce fixed-size
    embeddings for legal text.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.  Defaults to Legal Longformer.
    device : str
        'cuda', 'cpu', or 'auto'.
    max_length : int
        Token truncation limit.
    batch_size : int
        Number of texts encoded in a single forward pass.
    """

    def __init__(
        self,
        model_name: str = MODELS.embedding_model,
        device: str = MODELS.device,
        max_length: int = MODELS.max_length,
        batch_size: int = MODELS.batch_size,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device() if device == "auto" else device
        self.max_length = max_length
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None

    # ── Lazy loading ─────────────────────────────────────────
    def _load(self) -> None:
        """Download (once) and load tokeniser + model into memory."""
        if self._model is not None:
            return  # already loaded

        logger.info(f"Loading embedding model '{self.model_name}' on {self.device} …")
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                use_fast=True,
            )
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            logger.success(f"Model loaded: {self.model_name}")
        except Exception as exc:
            logger.warning(
                f"Could not load '{self.model_name}': {exc}. "
                f"Falling back to '{MODELS.fallback_model}'"
            )
            self.model_name = MODELS.fallback_model
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, use_fast=True
            )
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            logger.success(f"Fallback model loaded: {self.model_name}")

    # ── Mean-pooling ─────────────────────────────────────────
    @staticmethod
    def _mean_pool(
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute mean of token embeddings, ignoring padding tokens.

        Parameters
        ----------
        last_hidden_state : (batch, seq_len, hidden)
        attention_mask    : (batch, seq_len) — 1 for real tokens, 0 for padding

        Returns
        -------
        torch.Tensor : (batch, hidden)
        """
        mask_expanded = (
            attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        )
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    # ── Single text ──────────────────────────────────────────
    def embed_text(self, text: str) -> np.ndarray:
        """
        Encode one text string to a 1-D float32 numpy vector.

        Parameters
        ----------
        text : str
            Cleaned legal case text (or raw text; cleaning recommended).

        Returns
        -------
        np.ndarray : shape (embedding_dim,)
        """
        return self.embed_batch([text])[0]

    # ── Batch texts ──────────────────────────────────────────
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Encode a list of strings in mini-batches.

        Parameters
        ----------
        texts : list[str]

        Returns
        -------
        np.ndarray : shape (n_texts, embedding_dim)
        """
        self._load()

        all_embeddings: List[np.ndarray] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            logger.debug(
                f"Encoding batch {start // self.batch_size + 1} "
                f"({len(batch)} texts) …"
            )

            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            # Move tensors to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                output = self._model(**encoded)

            embeddings = self._mean_pool(
                output.last_hidden_state,
                encoded["attention_mask"],
            )

            # L2-normalise so cosine similarity == dot product
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Embedding management (build / save / load)
# ─────────────────────────────────────────────────────────────

# Module-level singleton — created once per process
_embedder: Optional[LegalEmbedder] = None


def get_embedder() -> LegalEmbedder:
    """Return the module-level LegalEmbedder, creating it on first call."""
    global _embedder
    if _embedder is None:
        _embedder = LegalEmbedder()
    return _embedder


def build_embeddings(
    texts: List[str],
    case_ids: List[str],
    force_rebuild: bool = False,
) -> np.ndarray:
    """
    Build or load cached embeddings for a corpus of cases.

    If embeddings already exist on disk and `force_rebuild` is False
    the cached arrays are returned immediately.

    Parameters
    ----------
    texts : list[str]
        Cleaned case texts in the same order as case_ids.
    case_ids : list[str]
        Matching case identifiers (stored separately for lookup).
    force_rebuild : bool
        If True, re-encode even if cache exists.

    Returns
    -------
    np.ndarray : shape (n_cases, embedding_dim)
    """
    emb_path = PATHS.embeddings_npy
    ids_path = PATHS.case_ids_npy

    # ── Load from cache ───────────────────────────────────────
    if emb_path.exists() and ids_path.exists() and not force_rebuild:
        logger.info("Loading cached embeddings from disk …")
        embeddings = np.load(emb_path)
        logger.success(f"Loaded {embeddings.shape[0]} embeddings ({emb_path})")
        return embeddings

    # ── Compute fresh embeddings ──────────────────────────────
    logger.info(f"Building embeddings for {len(texts)} cases …")
    embedder = get_embedder()
    embeddings = embedder.embed_batch(texts)

    # Save to disk
    PATHS.embeddings_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings)
    np.save(ids_path, np.array(case_ids))
    logger.success(
        f"Embeddings saved → {emb_path}  "
        f"shape={embeddings.shape}"
    )
    return embeddings


def load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    """
    Load pre-built embeddings and their case IDs from disk.

    Returns
    -------
    (embeddings, case_ids) : tuple of np.ndarray
        embeddings : (n, dim) float32
        case_ids   : (n,) string array
    """
    if not PATHS.embeddings_npy.exists():
        raise FileNotFoundError(
            f"Embeddings not found at {PATHS.embeddings_npy}. "
            "Run `python scripts/build_index.py` first."
        )
    embeddings = np.load(PATHS.embeddings_npy)
    case_ids   = np.load(PATHS.case_ids_npy, allow_pickle=True)
    logger.info(f"Loaded embeddings {embeddings.shape} + {len(case_ids)} IDs")
    return embeddings, case_ids


# ─────────────────────────────────────────────────────────────
# Hashing utility (used for query-level caching in retrieval)
# ─────────────────────────────────────────────────────────────

def text_hash(text: str) -> str:
    """Return a short SHA-256 hex digest for the given text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ─────────────────────────────────────────────────────────────
# CLI entrypoint
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd
    from src.preprocessing import load_and_preprocess

    df = load_and_preprocess(save=True)
    embeddings = build_embeddings(
        texts=df["cleaned_text"].tolist(),
        case_ids=df["case_id"].tolist(),
        force_rebuild=True,
    )
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Sample embedding (first 8 dims): {embeddings[0, :8]}")
