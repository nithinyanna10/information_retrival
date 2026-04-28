"""Full prediction pipeline: retrieval → reranking → selection."""

from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from tqdm import tqdm

from .bm25_index import BM25Index
from .cooccurrence import CooccurrenceGraph
from .dense_index import DenseIndex, encode_queries
from .preprocess import QueryPreprocessor, tokenize_german
from .rerank import CrossEncoderReranker
from .retrieve import Retriever
from .select import select_citations
from .utils import get_logger

logger = get_logger(__name__)


def run_pipeline(
    queries_df: pd.DataFrame,
    retriever: Retriever,
    reranker: Optional[CrossEncoderReranker],
    corpus: pd.DataFrame,
    cfg: dict,
    citation_vocab: Optional[Set[str]] = None,
    cooccurrence_graph: Optional[CooccurrenceGraph] = None,
    preprocessor: Optional[QueryPreprocessor] = None,
    override_threshold: Optional[float] = None,
    override_max_citations: Optional[int] = None,
    debug: bool = False,
) -> Dict[str, List[str]]:
    """
    Full pipeline for a DataFrame of queries.

    Returns {query_id: [citation, ...]}
    """
    sel_cfg = cfg["selection"]
    threshold = override_threshold or sel_cfg["threshold_ratio"]
    max_k = override_max_citations or sel_cfg["max_citations"]
    reranker_top_k = cfg["reranker"]["top_k"]

    queries = queries_df["query"].tolist()
    query_ids = queries_df["query_id"].tolist()

    # ── 1. Translate queries ───────────────────────────────────────────────
    if preprocessor and cfg["retrieval"].get("use_translation", False):
        logger.info("Translating queries to German for BM25")
        queries_translated = preprocessor.translate_batch(queries)
    else:
        queries_translated = queries[:]

    # ── 2. Batch retrieve ─────────────────────────────────────────────────
    logger.info(f"Retrieving candidates for {len(queries)} queries")
    all_candidates = retriever.retrieve_batch(queries, queries_translated)

    # Build citation→text lookup for reranker
    citation_to_text: Dict[str, str] = {}
    if reranker:
        citation_to_text = dict(zip(corpus["citation"], corpus["text"]))

    # ── 3. Per-query: rerank + select ─────────────────────────────────────
    predictions: Dict[str, List[str]] = {}

    for i, (qid, query, candidates) in enumerate(
        tqdm(zip(query_ids, queries, all_candidates), total=len(query_ids), desc="Rerank+Select")
    ):
        if not candidates:
            predictions[qid] = []
            continue

        ranked = candidates  # [(citation, score)]

        # Rerank
        if reranker and ranked:
            top_candidates = ranked[:reranker_top_k]
            with_text = [
                (cite, citation_to_text.get(cite, ""))
                for cite, _ in top_candidates
            ]
            ranked = reranker.rerank(query, with_text)

        # Select
        final = select_citations(
            ranked,
            citation_vocab=citation_vocab,
            threshold_ratio=threshold,
            min_score=sel_cfg.get("min_score", 0.0),
            max_citations=max_k,
            cooccurrence_graph=cooccurrence_graph if sel_cfg.get("cooccurrence_boost") else None,
            cooccurrence_min_count=sel_cfg.get("cooccurrence_min_count", 3),
            cooccurrence_max_add=sel_cfg.get("cooccurrence_max_add", 3),
        )
        predictions[qid] = final

        if debug and i < 5:
            _debug_print(qid, query, ranked[:5], final)

    return predictions


def _debug_print(qid, query, top5, final):
    print(f"\n[DEBUG] {qid}: {query[:80]}")
    print(f"  Top-5 ranked:")
    for cite, score in top5:
        marker = "✓" if cite in final else " "
        print(f"    [{marker}] ({score:.3f}) {cite}")
    print(f"  Selected ({len(final)}): {final}")


def get_ranked_candidates(
    queries_df: pd.DataFrame,
    retriever: Retriever,
    reranker: Optional[CrossEncoderReranker],
    corpus: pd.DataFrame,
    cfg: dict,
    preprocessor: Optional[QueryPreprocessor] = None,
    citation_vocab: Optional[Set[str]] = None,
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Return raw ranked (citation, score) lists per query — used for tuning.
    Does retrieval + reranking but NOT thresholding.
    """
    queries = queries_df["query"].tolist()
    query_ids = queries_df["query_id"].tolist()
    reranker_top_k = cfg["reranker"]["top_k"]

    if preprocessor and cfg["retrieval"].get("use_translation", False):
        queries_translated = preprocessor.translate_batch(queries)
    else:
        queries_translated = queries[:]

    all_candidates = retriever.retrieve_batch(queries, queries_translated)

    citation_to_text: Dict[str, str] = {}
    if reranker:
        citation_to_text = dict(zip(corpus["citation"], corpus["text"]))

    ranked_per_query: Dict[str, List[Tuple[str, float]]] = {}
    for qid, query, candidates in tqdm(
        zip(query_ids, queries, all_candidates), total=len(query_ids), desc="Rerank"
    ):
        if not candidates:
            ranked_per_query[qid] = []
            continue

        if reranker:
            top_candidates = candidates[:reranker_top_k]
            with_text = [
                (cite, citation_to_text.get(cite, ""))
                for cite, _ in top_candidates
                if citation_vocab is None or cite in citation_vocab
            ]
            ranked = reranker.rerank(query, with_text)
        else:
            ranked = candidates

        ranked_per_query[qid] = ranked

    return ranked_per_query
