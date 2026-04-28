#!/usr/bin/env python3
"""
Script 05: Run full pipeline on test.csv. Saves predictions to artifacts/test_predictions.pkl.

Usage:
  python scripts/05_predict_test.py
  python scripts/05_predict_test.py --threshold 0.82 --max-citations 10
"""

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bm25_index import build_bm25_index
from src.cooccurrence import build_cooccurrence
from src.dense_index import build_dense_index, load_encoder
from src.load_data import load_corpus, load_test, load_train, build_citation_index
from src.predict import run_pipeline
from src.preprocess import QueryPreprocessor
from src.rerank import build_reranker
from src.retrieve import Retriever
from src.utils import load_config, get_logger, ensure_dir, load_pickle, cache_exists, save_pickle

logger = get_logger("05_predict_test")


def main(args):
    cfg = load_config(args.config)
    ensure_dir("artifacts")

    # Override config with CLI args
    if args.threshold:
        cfg["selection"]["threshold_ratio"] = args.threshold
    if args.max_citations:
        cfg["selection"]["max_citations"] = args.max_citations
    if args.no_reranker:
        cfg["reranker"]["enabled"] = False
    if args.mode:
        cfg["retrieval"]["mode"] = args.mode

    # ── Load data ─────────────────────────────────────────────────────────
    corpus = load_corpus(
        laws_path=cfg["data"]["laws_path"],
        court_path=cfg["data"]["court_path"],
        cache_path=cfg["data"]["corpus_cache"],
    )
    test_df = load_test(cfg["data"]["test_path"])
    logger.info(f"Test queries: {len(test_df)}")
    citation_vocab = set(build_citation_index(corpus).keys())

    # ── Co-occurrence ─────────────────────────────────────────────────────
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
    reranker = build_reranker(cfg)

    preprocessor = None
    if cfg["retrieval"].get("use_translation"):
        preprocessor = QueryPreprocessor(cfg["retrieval"].get("translation_model"))

    # ── Predict ───────────────────────────────────────────────────────────
    logger.info("Running pipeline on test set")
    predictions = run_pipeline(
        test_df, retriever, reranker, corpus, cfg,
        citation_vocab=citation_vocab,
        cooccurrence_graph=cooccurrence_graph,
        preprocessor=preprocessor,
        debug=args.debug,
    )

    # Save predictions
    out_path = "artifacts/test_predictions.pkl"
    save_pickle(predictions, out_path)
    logger.info(f"Predictions saved → {out_path}")

    # Preview
    for qid, cites in list(predictions.items())[:3]:
        logger.info(f"  {qid}: {cites[:3]}{'...' if len(cites) > 3 else ''}")

    logger.info(
        f"Avg citations per query: "
        f"{sum(len(v) for v in predictions.values()) / max(len(predictions), 1):.1f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict on test.csv")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max-citations", type=int, default=None)
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default=None)
    parser.add_argument("--debug", action="store_true")
    main(parser.parse_args())
