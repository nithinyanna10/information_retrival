"""Hybrid retrieval: BM25 + dense via Reciprocal Rank Fusion."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from .bm25_index import BM25Index
from .dense_index import DenseIndex, encode_queries
from .preprocess import tokenize_german
from .utils import get_logger

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[str, float]]],
    weights: Optional[List[float]] = None,
    k: int = 60,
) -> List[Tuple[str, float]]:
    """Combine multiple ranked lists with RRF. Returns [(citation, rrf_score)]."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: Dict[str, float] = {}
    for ranked, w in zip(ranked_lists, weights):
        for rank, (citation, _) in enumerate(ranked):
            scores[citation] = scores.get(citation, 0.0) + w / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class Retriever:
    """Unified retriever wrapping BM25, dense, and hybrid modes."""

    def __init__(
        self,
        bm25_index: Optional[BM25Index],
        dense_index: Optional[DenseIndex],
        encoder,
        cfg: dict,
    ):
        self.bm25 = bm25_index
        self.dense = dense_index
        self.encoder = encoder
        self.cfg = cfg
        self.mode = cfg["retrieval"]["mode"]
        self.bm25_top_k = cfg["retrieval"]["bm25_top_k"]
        self.dense_top_k = cfg["retrieval"]["dense_top_k"]
        self.rrf_k = cfg["retrieval"]["rrf_k"]
        self.rrf_bm25_w = cfg["retrieval"]["rrf_bm25_weight"]
        self.rrf_dense_w = cfg["retrieval"]["rrf_dense_weight"]

    def retrieve_one(
        self,
        query_original: str,
        query_translated: str,
        query_vec: Optional[np.ndarray] = None,
    ) -> List[Tuple[str, float]]:
        """
        Retrieve candidates for a single query.
        query_vec: pre-computed (1, dim) normalized embedding (optional).
        Returns [(citation, fused_score)] descending.
        """
        ranked_lists, weights = [], []

        if self.mode in ("bm25", "hybrid") and self.bm25 is not None:
            bm25_query = query_translated if query_translated else query_original
            bm25_results = self.bm25.search_text(bm25_query, top_k=self.bm25_top_k)
            if bm25_results:
                ranked_lists.append(bm25_results)
                weights.append(self.rrf_bm25_w)

        if self.mode in ("dense", "hybrid") and self.dense is not None:
            if query_vec is None:
                query_vec = encode_queries(self.encoder, [query_original], self.cfg)[0:1]
            dense_results = self.dense.search(query_vec, top_k=self.dense_top_k)
            if dense_results:
                ranked_lists.append(dense_results)
                weights.append(self.rrf_dense_w)

        if not ranked_lists:
            return []

        if len(ranked_lists) == 1:
            return ranked_lists[0]

        return reciprocal_rank_fusion(ranked_lists, weights=weights, k=self.rrf_k)

    def retrieve_batch(
        self,
        queries_original: List[str],
        queries_translated: List[str],
    ) -> List[List[Tuple[str, float]]]:
        """
        Batch retrieval for efficiency (encodes all queries at once).
        Returns list of ranked candidate lists.
        """
        # Pre-encode all queries in one pass
        query_vecs = None
        if self.mode in ("dense", "hybrid") and self.dense is not None:
            logger.info(f"Encoding {len(queries_original)} queries")
            query_vecs = encode_queries(self.encoder, queries_original, self.cfg)

        results = []
        for i, (q_orig, q_trans) in enumerate(zip(queries_original, queries_translated)):
            qv = query_vecs[i : i + 1] if query_vecs is not None else None
            candidates = self.retrieve_one(q_orig, q_trans, query_vec=qv)
            results.append(candidates)

        return results
