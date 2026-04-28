"""Citation selection: threshold, co-occurrence boost, vocab guard."""

from typing import Dict, List, Optional, Set, Tuple

from .cooccurrence import CooccurrenceGraph, boost_with_cooccurrence
from .utils import get_logger

logger = get_logger(__name__)


def select_citations(
    ranked: List[Tuple[str, float]],
    citation_vocab: Optional[Set[str]] = None,
    threshold_ratio: float = 0.82,
    min_score: float = 0.0,
    max_citations: int = 10,
    cooccurrence_graph: Optional[CooccurrenceGraph] = None,
    cooccurrence_min_count: int = 3,
    cooccurrence_max_add: int = 3,
) -> List[str]:
    """
    Select final citation set from a scored ranked list.

    Strategy:
      1. Hard floor: drop anything below min_score.
      2. Ratio threshold: keep all within (max_score * threshold_ratio).
      3. Co-occurrence boost: add strongly co-occurring neighbors from candidate pool.
      4. Closed vocab guard: strip anything not in citation_vocab.
      5. Cap at max_citations.
    """
    if not ranked:
        return []

    # Apply vocabulary guard first
    if citation_vocab is not None:
        ranked = [(c, s) for c, s in ranked if c in citation_vocab]
        if not ranked:
            return []

    # Score floor
    ranked = [(c, s) for c, s in ranked if s >= min_score]
    if not ranked:
        return []

    max_score = ranked[0][1]
    floor = max_score * threshold_ratio

    selected_pairs = [(c, s) for c, s in ranked if s >= floor]
    selected = [c for c, _ in selected_pairs]
    selected_scores = [s for _, s in selected_pairs]
    full_pool = {c for c, _ in ranked}

    # Co-occurrence boost
    if cooccurrence_graph and selected:
        extras = boost_with_cooccurrence(
            selected,
            selected_scores,
            full_pool,
            cooccurrence_graph,
            min_count=cooccurrence_min_count,
            max_add=cooccurrence_max_add,
        )
        for extra_cite, _ in extras:
            if extra_cite not in selected:
                selected.append(extra_cite)

    return selected[:max_citations]


def calibrate_threshold(
    val_ranked: Dict[str, List[Tuple[str, float]]],
    val_gold: Dict[str, List[str]],
    threshold_ratios: List[float],
    max_citations_range: List[int],
    citation_vocab: Optional[Set[str]] = None,
    cooccurrence_graph: Optional[CooccurrenceGraph] = None,
) -> Tuple[float, int, float]:
    """
    Grid-search over threshold_ratio × max_citations to maximize Macro F1.

    Returns: (best_threshold_ratio, best_max_citations, best_f1)
    """
    from .metrics import compute_macro_f1

    best_f1 = -1.0
    best_threshold = 0.82
    best_max_k = 10

    for ratio in threshold_ratios:
        for max_k in max_citations_range:
            preds = {}
            for qid, ranked in val_ranked.items():
                preds[qid] = select_citations(
                    ranked,
                    citation_vocab=citation_vocab,
                    threshold_ratio=ratio,
                    max_citations=max_k,
                    cooccurrence_graph=cooccurrence_graph,
                )
            f1 = compute_macro_f1(preds, val_gold)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = ratio
                best_max_k = max_k

    logger.info(
        f"Best threshold_ratio={best_threshold:.2f}, "
        f"max_citations={best_max_k}, F1={best_f1:.4f}"
    )
    return best_threshold, best_max_k, best_f1
