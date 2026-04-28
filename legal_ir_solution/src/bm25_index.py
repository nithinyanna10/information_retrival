"""BM25 index: build, save, search."""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from .preprocess import tokenize_german
from .utils import get_logger, save_pickle, load_pickle, cache_exists, ensure_dir, Timer

logger = get_logger(__name__)


class BM25Index:
    """Wrapper around rank_bm25 with German tokenization and disk caching."""

    def __init__(self, bm25_obj, citations: List[str]):
        self._bm25 = bm25_obj
        self.citations = citations  # parallel to BM25 corpus rows

    def search(self, query_tokens: List[str], top_k: int = 100) -> List[Tuple[str, float]]:
        """Return [(citation, score)] sorted descending."""
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        top_indices = np.argpartition(scores, -min(top_k, len(scores)))[
            -min(top_k, len(scores)):
        ]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        return [(self.citations[i], float(scores[i])) for i in top_indices]

    def search_text(self, query: str, top_k: int = 100) -> List[Tuple[str, float]]:
        return self.search(tokenize_german(query), top_k=top_k)


def build_bm25_index(
    corpus: pd.DataFrame,
    save_dir: str,
    force_rebuild: bool = False,
) -> BM25Index:
    """Build or load BM25 index from corpus DataFrame."""
    from rank_bm25 import BM25Okapi

    save_dir = Path(save_dir)
    index_path = save_dir / "bm25.pkl"
    citations_path = save_dir / "bm25_citations.pkl"

    if not force_rebuild and cache_exists(index_path, citations_path):
        logger.info(f"Loading BM25 index from {save_dir}")
        bm25 = load_pickle(index_path)
        citations = load_pickle(citations_path)
        return BM25Index(bm25, citations)

    ensure_dir(save_dir)
    logger.info(f"Building BM25 index over {len(corpus):,} documents")

    citations = corpus["citation"].tolist()
    texts = corpus["text"].tolist()

    with Timer("BM25 tokenization", logger):
        tokenized = [tokenize_german(t) for t in texts]
        logger.info(f"  avg tokens/doc: {np.mean([len(t) for t in tokenized]):.0f}")

    with Timer("BM25 fit", logger):
        bm25 = BM25Okapi(tokenized)

    save_pickle(bm25, index_path)
    save_pickle(citations, citations_path)
    logger.info(f"BM25 index saved → {save_dir}")

    return BM25Index(bm25, citations)
