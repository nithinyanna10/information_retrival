#!/usr/bin/env python3
"""
Script 02: Build BM25 index from corpus.
Outputs:
  - artifacts/bm25/bm25.pkl
  - artifacts/bm25/bm25_citations.pkl
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bm25_index import build_bm25_index
from src.load_data import load_corpus, build_citation_index
from src.utils import load_config, get_logger, ensure_dir

logger = get_logger("02_build_bm25")


def main(args):
    cfg = load_config(args.config)
    ensure_dir(cfg["artifacts"]["bm25_dir"])

    corpus = load_corpus(
        laws_path=cfg["data"]["laws_path"],
        court_path=cfg["data"]["court_path"],
        chunksize=cfg["data"].get("chunksize", 50_000),
        cache_path=cfg["data"]["corpus_cache"],
    )

    bm25_index = build_bm25_index(
        corpus=corpus,
        save_dir=cfg["artifacts"]["bm25_dir"],
        force_rebuild=args.force,
    )

    # Sanity-check: run a test query
    test_results = bm25_index.search_text("Obligationenrecht Vertrag", top_k=5)
    logger.info("BM25 sanity check (query: 'Obligationenrecht Vertrag'):")
    for cite, score in test_results:
        logger.info(f"  ({score:.2f}) {cite}")

    logger.info("BM25 index built successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build BM25 index")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true")
    main(parser.parse_args())
