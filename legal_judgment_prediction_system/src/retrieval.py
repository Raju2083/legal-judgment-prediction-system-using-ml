# ============================================================
# Legal Judgment Prediction System
# Module: src/retrieval.py
# Purpose: Build a FAISS index over case embeddings and
#          retrieve the top-K most similar past cases for any
#          new query text.
# ============================================================

"""
FAISS-based Similar Case Retrieval.

FAISS (Facebook AI Similarity Search) supports sub-linear
nearest-neighbour search over dense float vectors.

Index types used here
──────────────────────
  flat  — IndexFlatIP (exact inner product / cosine on L2-normed vecs).
          Suitable for corpora up to ~100 k cases.
  ivf   — IndexIVFFlat (approximate, much faster for large corpora).
          Requires training on a representative sample first.

Because we L2-normalise all embeddings during encoding,
maximising inner product is equivalent to maximising cosine
similarity.
"""

import sys
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import faiss
import pandas as pd
import diskcache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PATHS, RETRIEVAL
from src.logger import logger
from src.embedding import get_embedder, load_embeddings, text_hash
from src.preprocessing import clean_text


# ─────────────────────────────────────────────────────────────
# FAISS index construction
# ─────────────────────────────────────────────────────────────

def build_faiss_index(
    embeddings: np.ndarray,
    index_type: str = RETRIEVAL.index_type,
    force_rebuild: bool = False,
) -> faiss.Index:
    """
    Construct (or load cached) FAISS index from embedding matrix.

    Parameters
    ----------
    embeddings : np.ndarray, shape (n, dim)
        L2-normalised case embeddings.
    index_type : str
        'flat' for exact search; 'ivf' for approximate search.
    force_rebuild : bool
        Re-build and overwrite even if an index file exists.

    Returns
    -------
    faiss.Index
    """
    index_path = PATHS.faiss_index

    # ── Load from disk ────────────────────────────────────────
    if index_path.exists() and not force_rebuild:
        logger.info(f"Loading FAISS index from {index_path}")
        index = faiss.read_index(str(index_path))
        logger.success(f"FAISS index loaded — {index.ntotal} vectors")
        return index

    # ── Build new index ───────────────────────────────────────
    dim = embeddings.shape[1]
    n   = embeddings.shape[0]
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    logger.info(f"Building FAISS '{index_type}' index — {n} vectors, dim={dim}")

    if index_type == "ivf" and n >= 40:
        # IVF requires at least nlist training vectors
        nlist  = min(RETRIEVAL.nlist, n // 4)
        quantiser = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantiser, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)           # IVF must be trained first
        index.nprobe = RETRIEVAL.nprobe   # probes at query time
    else:
        # Exact cosine search (inner product on normalised vectors)
        index = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    # Persist
    PATHS.retrieval_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    logger.success(f"FAISS index saved → {index_path}  ({index.ntotal} vectors)")
    return index


# ─────────────────────────────────────────────────────────────
# CaseRetriever
# ─────────────────────────────────────────────────────────────

class CaseRetriever:
    """
    End-to-end similar case retrieval:
      raw text → embedding → FAISS search → enriched result dicts.

    Parameters
    ----------
    df : pd.DataFrame
        The processed case DataFrame (with case_id, label, cleaned_text,
        and optionally case_text for display).
    embeddings : np.ndarray
        Pre-built embedding matrix aligned with df rows.
    index : faiss.Index
        A trained / populated FAISS index.
    top_k : int
        Number of similar cases to return per query.
    cache_dir : Path, optional
        Directory for on-disk query result caching.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        index: faiss.Index,
        top_k: int = RETRIEVAL.top_k,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.df         = df.reset_index(drop=True)
        self.embeddings = embeddings
        self.index      = index
        self.top_k      = top_k
        self._embedder  = get_embedder()

        # Disk cache for query embeddings & results
        cache_path = cache_dir or (PATHS.cache_dir / "retrieval_cache")
        self._cache = diskcache.Cache(str(cache_path))
        logger.debug(f"Retrieval cache at: {cache_path}")

    # ── Core retrieval ────────────────────────────────────────
    def retrieve(
        self,
        query_text: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Find the most similar past cases for a given query text.

        Parameters
        ----------
        query_text : str
            The new (or unseen) legal case text to query against.
        top_k : int, optional
            Override the instance-level top_k.

        Returns
        -------
        list[dict]
            Each dict contains:
              case_id, case_text, cleaned_text, label,
              similarity_score, rank
        """
        k = top_k or self.top_k

        # ── Cache hit? ────────────────────────────────────────
        cache_key = f"retrieve:{text_hash(query_text)}:{k}"
        if cache_key in self._cache:
            logger.debug("Cache hit for query")
            return self._cache[cache_key]

        # ── Preprocess & embed query ──────────────────────────
        cleaned = clean_text(query_text)
        query_vec = self._embedder.embed_text(cleaned)
        query_vec = np.expand_dims(query_vec, axis=0)   # (1, dim)

        # ── FAISS search ──────────────────────────────────────
        # distances = inner products (cosine sim on L2-normed vecs)
        distances, indices = self.index.search(query_vec, k)
        distances = distances[0]   # (k,)
        indices   = indices[0]     # (k,)

        # ── Build result list ─────────────────────────────────
        results: List[Dict[str, Any]] = []
        for rank, (idx, dist) in enumerate(zip(indices, distances), start=1):
            if idx < 0 or idx >= len(self.df):
                continue  # FAISS may return -1 for empty slots
            row = self.df.iloc[idx]
            results.append({
                "rank":             rank,
                "case_id":          str(row.get("case_id", f"CASE_{idx:04d}")),
                "case_text":        str(row.get("case_text",    "")),
                "cleaned_text":     str(row.get("cleaned_text", "")),
                "label":            str(row.get("label",        "unknown")),
                "similarity_score": float(round(dist, 4)),
            })

        # Cache & return
        self._cache.set(cache_key, results, expire=3600)   # 1-hour TTL
        logger.info(
            f"Retrieved {len(results)} cases — "
            f"top score: {results[0]['similarity_score'] if results else 'n/a'}"
        )
        return results

    # ── Convenience ──────────────────────────────────────────
    def retrieve_formatted(self, query_text: str) -> str:
        """Return a human-readable string summary of retrieved cases."""
        cases = self.retrieve(query_text)
        lines = []
        for c in cases:
            lines.append(
                f"[Rank {c['rank']}]  {c['case_id']}  "
                f"| Label: {c['label'].upper():10s} "
                f"| Similarity: {c['similarity_score']:.4f}\n"
                f"  {c['case_text'][:200]} …"
            )
        return "\n\n".join(lines)


# ─────────────────────────────────────────────────────────────
# Factory — load everything from disk into a ready retriever
# ─────────────────────────────────────────────────────────────

def load_retriever(force_rebuild: bool = False) -> CaseRetriever:
    """
    Build and return a fully initialised CaseRetriever.

    Loads processed_cases.csv, cached embeddings, and FAISS index
    (re-building the index if necessary).

    Parameters
    ----------
    force_rebuild : bool
        Force re-build of FAISS index from embeddings.

    Returns
    -------
    CaseRetriever
    """
    # Load case metadata
    df = pd.read_csv(PATHS.processed_csv)
    logger.info(f"Loaded {len(df)} processed cases")

    # Load embeddings
    embeddings, _ = load_embeddings()

    # Build / load FAISS index
    index = build_faiss_index(embeddings, force_rebuild=force_rebuild)

    return CaseRetriever(df=df, embeddings=embeddings, index=index)


# ─────────────────────────────────────────────────────────────
# CLI entrypoint
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    query = (
        "The defendant was arrested for possession of controlled substances. "
        "Police conducted a lawful search. Laboratory tests confirmed the presence "
        "of methamphetamine. The defendant denied ownership."
    )

    retriever = load_retriever()
    print(retriever.retrieve_formatted(query))
