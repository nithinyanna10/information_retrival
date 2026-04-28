"""Citation co-occurrence graph built from training data."""

import itertools
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from .utils import get_logger, save_pickle, load_pickle, cache_exists

logger = get_logger(__name__)


CooccurrenceGraph = Dict[str, Dict[str, int]]


def build_cooccurrence(train_df: pd.DataFrame, save_path: str | None = None) -> CooccurrenceGraph:
    """Build pairwise citation co-occurrence counts from training labels."""
    if save_path and cache_exists(save_path):
        logger.info(f"Loading co-occurrence graph from {save_path}")
        return load_pickle(save_path)

    graph: CooccurrenceGraph = defaultdict(lambda: defaultdict(int))
    n_pairs = 0

    for cites in train_df["gold_list"]:
        if len(cites) < 2:
            continue
        for a, b in itertools.combinations(cites, 2):
            graph[a][b] += 1
            graph[b][a] += 1
            n_pairs += 1

    graph = {k: dict(v) for k, v in graph.items()}

    logger.info(
        f"Co-occurrence graph: {len(graph)} anchor citations, "
        f"{n_pairs} co-occurrence pairs"
    )

    if save_path:
        save_pickle(graph, save_path)
        logger.info(f"Co-occurrence graph saved → {save_path}")

    return graph


def boost_with_cooccurrence(
    retrieved_citations: List[str],
    retrieved_scores: List[float],
    full_retrieved_set: Set[str],
    graph: CooccurrenceGraph,
    min_count: int = 3,
    max_add: int = 3,
    alpha: float = 0.3,
) -> List[Tuple[str, float]]:
    """
    Boost scores of co-occurring citations, add top boosted from retrieved pool.

    - retrieved_citations: citations already selected (above threshold)
    - full_retrieved_set: all citations that were retrieved (candidate pool)
    - Only adds citations that are already in the candidate pool (closed vocab safety)
    """
    if not graph:
        return []

    boost: Dict[str, float] = defaultdict(float)
    for cite, score in zip(retrieved_citations, retrieved_scores):
        neighbors = graph.get(cite, {})
        for neighbor, count in neighbors.items():
            if count >= min_count and neighbor not in retrieved_citations:
                boost[neighbor] += score * count * alpha

    # Only promote from within the retrieved candidate pool
    candidates = [
        (cite, score)
        for cite, score in boost.items()
        if cite in full_retrieved_set
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[:max_add]
