"""Macro F1 evaluation for citation retrieval."""

from typing import Dict, List, Tuple

import numpy as np

from .utils import get_logger

logger = get_logger(__name__)


def compute_f1(predicted: List[str], gold: List[str]) -> float:
    if not gold and not predicted:
        return 1.0
    if not gold or not predicted:
        return 0.0
    pred_set, gold_set = set(predicted), set(gold)
    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def compute_macro_f1(
    predictions: Dict[str, List[str]],
    gold: Dict[str, List[str]],
) -> float:
    f1s = [compute_f1(predictions.get(qid, []), g) for qid, g in gold.items()]
    return float(np.mean(f1s)) if f1s else 0.0


def evaluate_detailed(
    predictions: Dict[str, List[str]],
    gold: Dict[str, List[str]],
) -> dict:
    per_query = {}
    for qid, gold_cites in gold.items():
        pred_cites = predictions.get(qid, [])
        pred_set, gold_set = set(pred_cites), set(gold_cites)
        tp = len(pred_set & gold_set)
        p = tp / len(pred_set) if pred_set else 0.0
        r = tp / len(gold_set) if gold_set else 0.0
        f1 = compute_f1(pred_cites, gold_cites)
        per_query[qid] = {
            "f1": f1,
            "precision": p,
            "recall": r,
            "tp": tp,
            "fp": len(pred_set - gold_set),
            "fn": len(gold_set - pred_set),
            "n_pred": len(pred_set),
            "n_gold": len(gold_set),
            "missed": sorted(gold_set - pred_set),
            "false_positives": sorted(pred_set - gold_set),
        }

    f1s = [m["f1"] for m in per_query.values()]
    return {
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "macro_precision": float(np.mean([m["precision"] for m in per_query.values()])),
        "macro_recall": float(np.mean([m["recall"] for m in per_query.values()])),
        "per_query": per_query,
    }


def print_report(results: dict, queries_df=None) -> None:
    print(f"\n{'='*65}")
    print(f"  Macro F1        : {results['macro_f1']:.4f}")
    print(f"  Macro Precision : {results['macro_precision']:.4f}")
    print(f"  Macro Recall    : {results['macro_recall']:.4f}")
    print(f"{'='*65}")

    pq = results["per_query"]
    worst = sorted(pq.items(), key=lambda x: x[1]["f1"])[:5]
    best = sorted(pq.items(), key=lambda x: x[1]["f1"], reverse=True)[:3]

    query_map = {}
    if queries_df is not None:
        query_map = dict(zip(queries_df["query_id"], queries_df["query"]))

    print("\nWorst 5 queries:")
    for qid, m in worst:
        q_snippet = query_map.get(qid, "")[:60] if query_map else ""
        print(
            f"  [{qid}] F1={m['f1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} "
            f"pred={m['n_pred']} gold={m['n_gold']}"
        )
        if q_snippet:
            print(f"    Query: {q_snippet}...")
        if m["missed"]:
            print(f"    Missed: {m['missed'][:3]}")
        if m["false_positives"]:
            print(f"    False+: {m['false_positives'][:2]}")

    print("\nBest 3 queries:")
    for qid, m in best:
        print(f"  [{qid}] F1={m['f1']:.3f} pred={m['n_pred']} gold={m['n_gold']}")
    print()
