#!/usr/bin/env python3
"""
Script 04: Run full pipeline on val.csv, sweep hyperparameters, print F1.

Usage:
  python scripts/04_validate.py
  python scripts/04_validate.py --no-reranker
  python scripts/04_validate.py --no-sweep --threshold 0.82 --max-citations 10
  python scripts/04_validate.py --debug
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bm25_index import build_bm25_index
from src.cooccurrence import build_cooccurrence
from src.dense_index import build_dense_index, load_encoder
from src.load_data import load_corpus, load_val, load_train, build_citation_index
from src.metrics import evaluate_detailed, print_report
from src.predict import get_ranked_candidates, run_pipeline
from src.preprocess import QueryPreprocessor
from src.rerank import build_reranker
from src.retrieve import Retriever
from src.tune import run_threshold_sweep, analyze_recall_at_k
from src.utils import load_config, get_logger, ensure_dir, load_pickle, cache_exists

logger = get_logger("04_validate")


def main(args):
    cfg = load_config(args.config)

    if args.no_reranker:
        cfg["reranker"]["enabled"] = False
    if args.mode:
        cfg["retrieval"]["mode"] = args.mode
    if args.dense_dir:
        cfg["artifacts"]["dense_dir"] = args.dense_dir

    # ── Load data ─────────────────────────────────────────────────────────
    corpus = load_corpus(
        laws_path=cfg["data"]["laws_path"],
        court_path=cfg["data"]["court_path"],
        cache_path=cfg["data"]["corpus_cache"],
    )
    val_df = load_val(cfg["data"]["val_path"])
    val_gold = dict(zip(val_df["query_id"], val_df["gold_list"]))
    citation_vocab = set(build_citation_index(corpus).keys())

    # ── Load co-occurrence ─────────────────────────────────────────────────
    cooccurrence_graph = None
    if cfg["selection"]["cooccurrence_boost"]:
        cooc_path = cfg["artifacts"]["cooccurrence_path"]
        if cache_exists(cooc_path):
            cooccurrence_graph = load_pickle(cooc_path)
        elif Path(cfg["data"]["train_path"]).exists():
            train_df = load_train(cfg["data"]["train_path"])
            cooccurrence_graph = build_cooccurrence(train_df, save_path=cooc_path)

    # ── Build indexes ──────────────────────────────────────────────────────
    bm25_index = None
    if cfg["retrieval"]["mode"] in ("bm25", "hybrid"):
        bm25_index = build_bm25_index(corpus, cfg["artifacts"]["bm25_dir"])

    encoder = None
    dense_index = None
    if cfg["retrieval"]["mode"] in ("dense", "hybrid"):
        encoder = load_encoder(cfg)
        dense_index = build_dense_index(corpus, encoder, cfg, cfg["artifacts"]["dense_dir"])

    retriever = Retriever(bm25_index, dense_index, encoder, cfg)

    # ── Build reranker ─────────────────────────────────────────────────────
    reranker = build_reranker(cfg)

    # ── Preprocessor / translator ─────────────────────────────────────────
    preprocessor = None
    if cfg["retrieval"].get("use_translation"):
        preprocessor = QueryPreprocessor(cfg["retrieval"].get("translation_model"))

    # ── Get ranked candidates for all val queries ─────────────────────────
    logger.info("Running retrieval + reranking on validation set")
    val_ranked = get_ranked_candidates(
        val_df, retriever, reranker, corpus, cfg,
        preprocessor=preprocessor,
        citation_vocab=citation_vocab,
    )

    # ── Recall@k analysis ─────────────────────────────────────────────────
    analyze_recall_at_k(val_ranked, val_gold)

    # ── Threshold sweep or fixed eval ─────────────────────────────────────
    if args.no_sweep:
        threshold = args.threshold or cfg["selection"]["threshold_ratio"]
        max_k = args.max_citations or cfg["selection"]["max_citations"]
        logger.info(f"Using fixed threshold={threshold}, max_citations={max_k}")
    else:
        threshold, max_k, best_f1 = run_threshold_sweep(
            val_ranked, val_gold, cfg,
            citation_vocab=citation_vocab,
            cooccurrence_graph=cooccurrence_graph,
        )

    # ── Full evaluation with best/chosen params ────────────────────────────
    from src.select import select_citations
    preds = {}
    for qid, ranked in val_ranked.items():
        preds[qid] = select_citations(
            ranked,
            citation_vocab=citation_vocab,
            threshold_ratio=threshold,
            max_citations=max_k,
            cooccurrence_graph=cooccurrence_graph,
            cooccurrence_min_count=cfg["selection"]["cooccurrence_min_count"],
            cooccurrence_max_add=cfg["selection"]["cooccurrence_max_add"],
        )

    results = evaluate_detailed(preds, val_gold)
    print_report(results, val_df)

    if args.debug:
        print("\nPer-query debug:")
        for qid, m in results["per_query"].items():
            q = val_df.loc[val_df["query_id"] == qid, "query"].values[0]
            print(f"\n[{qid}] {q}")
            print(f"  F1={m['f1']:.3f} | Pred={m['n_pred']} Gold={m['n_gold']}")
            if m["missed"]:
                print(f"  Missed: {m['missed']}")
            if m["false_positives"]:
                print(f"  FP: {m['false_positives']}")

    logger.info(f"Validation Macro F1: {results['macro_f1']:.4f}")
    return results["macro_f1"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate on val.csv")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--no-sweep", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max-citations", type=int, default=None)
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default=None)
    parser.add_argument("--dense-dir", default=None,
                        help="Override dense index dir (e.g. artifacts/dense_laws for laws-only)")
    parser.add_argument("--debug", action="store_true")
    main(parser.parse_args())
