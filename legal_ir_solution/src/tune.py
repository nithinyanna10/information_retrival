"""Hyperparameter sweep: find optimal threshold, max_citations, rrf_k."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .metrics import compute_macro_f1, evaluate_detailed, print_report
from .select import select_citations, calibrate_threshold
from .utils import get_logger

logger = get_logger(__name__)


def run_threshold_sweep(
    val_ranked: Dict[str, List[Tuple[str, float]]],
    val_gold: Dict[str, List[str]],
    cfg: dict,
    citation_vocab=None,
    cooccurrence_graph=None,
) -> Tuple[float, int, float]:
    """Run full grid search over threshold × max_citations."""
    ratios = cfg["tune"]["threshold_ratios"]
    max_ks = cfg["tune"]["max_citations_range"]

    logger.info(
        f"Sweeping {len(ratios)} threshold ratios × {len(max_ks)} max_citations = "
        f"{len(ratios)*len(max_ks)} combinations"
    )

    rows = []
    for ratio in ratios:
        for max_k in max_ks:
            preds = {}
            for qid, ranked in val_ranked.items():
                preds[qid] = select_citations(
                    ranked,
                    citation_vocab=citation_vocab,
                    threshold_ratio=ratio,
                    max_citations=max_k,
                    cooccurrence_graph=cooccurrence_graph,
                    cooccurrence_min_count=cfg["selection"]["cooccurrence_min_count"],
                    cooccurrence_max_add=cfg["selection"]["cooccurrence_max_add"],
                )
            f1 = compute_macro_f1(preds, val_gold)
            rows.append({"threshold_ratio": ratio, "max_citations": max_k, "macro_f1": f1})

    results_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    print("\nThreshold sweep results (top 10):")
    print(results_df.head(10).to_string(index=False))

    best = results_df.iloc[0]
    logger.info(
        f"Best: threshold_ratio={best['threshold_ratio']:.2f}, "
        f"max_citations={int(best['max_citations'])}, F1={best['macro_f1']:.4f}"
    )
    return float(best["threshold_ratio"]), int(best["max_citations"]), float(best["macro_f1"])


def run_rrf_weight_sweep(
    val_ranked_bm25: Dict[str, List[Tuple[str, float]]],
    val_ranked_dense: Dict[str, List[Tuple[str, float]]],
    val_gold: Dict[str, List[str]],
    cfg: dict,
    citation_vocab=None,
) -> Tuple[float, float, float]:
    """Find best BM25/dense weight ratio for RRF."""
    from .retrieve import reciprocal_rank_fusion

    weight_pairs = [
        (0.5, 1.0), (0.7, 1.0), (1.0, 1.0), (1.0, 0.7), (1.0, 0.5),
        (0.3, 1.0), (1.0, 0.3),
    ]
    best_f1, best_bw, best_dw = -1.0, 1.0, 1.0
    ratio = cfg["selection"]["threshold_ratio"]
    max_k = cfg["selection"]["max_citations"]
    rrf_k = cfg["retrieval"]["rrf_k"]

    for bw, dw in weight_pairs:
        preds = {}
        for qid in val_gold:
            bm25_cands = val_ranked_bm25.get(qid, [])
            dense_cands = val_ranked_dense.get(qid, [])
            fused = reciprocal_rank_fusion(
                [bm25_cands, dense_cands], weights=[bw, dw], k=rrf_k
            )
            preds[qid] = select_citations(
                fused,
                citation_vocab=citation_vocab,
                threshold_ratio=ratio,
                max_citations=max_k,
            )
        f1 = compute_macro_f1(preds, val_gold)
        logger.info(f"  BM25_w={bw:.1f}, Dense_w={dw:.1f} → F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_bw, best_dw = f1, bw, dw

    logger.info(f"Best RRF weights: BM25={best_bw}, Dense={best_dw}, F1={best_f1:.4f}")
    return best_bw, best_dw, best_f1


def analyze_recall_at_k(
    val_ranked: Dict[str, List[Tuple[str, float]]],
    val_gold: Dict[str, List[str]],
    k_values: List[int] = [10, 20, 50, 100, 150, 200],
) -> None:
    """Print recall@k to understand how much your retrieval ceiling is."""
    print("\nRecall@k analysis (retrieval ceiling):")
    for k in k_values:
        recalls = []
        for qid, gold in val_gold.items():
            ranked = val_ranked.get(qid, [])
            top_k = {c for c, _ in ranked[:k]}
            r = len(set(gold) & top_k) / len(gold) if gold else 1.0
            recalls.append(r)
        print(f"  Recall@{k:>4}: {np.mean(recalls):.4f}")
