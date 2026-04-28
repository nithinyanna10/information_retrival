#!/usr/bin/env python3
"""
Script 03: Encode corpus with multilingual embeddings and build FAISS index.
Outputs:
  - artifacts/dense/embeddings.mmap   (memory-mapped float32 matrix)
  - artifacts/dense/citations.npy
  - artifacts/dense/index.faiss

Speed guidance (Apple M-series MPS):
  BGE-M3      full corpus (2.16M): ~9h  | laws only (175K): ~45min
  E5-large    full corpus (2.16M): ~3h  | laws only (175K): ~14min

Quick validation:
  python scripts/03_build_dense.py --laws-only --model e5

Full submission (run overnight):
  python scripts/03_build_dense.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dense_index import build_dense_index, load_encoder, encode_queries
from src.load_data import load_corpus
from src.utils import load_config, get_logger, ensure_dir

logger = get_logger("03_build_dense")


def main(args):
    cfg = load_config(args.config)

    # ── Model override ─────────────────────────────────────────────────────
    if args.model == "e5":
        cfg["dense"]["model"] = cfg["dense"]["backup_model"]
        logger.info("Using backup model: multilingual-e5-large")

    # ── Save dir: separate for laws-only vs full ───────────────────────────
    save_dir = cfg["artifacts"]["dense_dir"]
    if args.laws_only:
        save_dir = save_dir + "_laws"
        logger.info("LAWS-ONLY mode: indexing 175K law snippets for quick validation")
    ensure_dir(save_dir)

    # ── Load corpus ────────────────────────────────────────────────────────
    corpus = load_corpus(
        laws_path=cfg["data"]["laws_path"],
        court_path=cfg["data"]["court_path"] if not args.laws_only else None,
        chunksize=cfg["data"].get("chunksize", 50_000),
        cache_path=cfg["data"]["corpus_cache"] if not args.laws_only else None,
    )

    logger.info(f"Model: {cfg['dense']['model']}")
    logger.info(f"Corpus: {len(corpus):,} documents")
    encoder = load_encoder(cfg)

    dense_index = build_dense_index(
        corpus=corpus,
        encoder=encoder,
        cfg=cfg,
        save_dir=save_dir,
        force_rebuild=args.force,
    )

    # Sanity-check
    test_query = "breach of contract obligation damages"
    logger.info(f"Dense sanity check (query: '{test_query}'):")
    qvec = encode_queries(encoder, [test_query], cfg)
    results = dense_index.search(qvec[0:1], top_k=5)
    for cite, score in results:
        logger.info(f"  ({score:.4f}) {cite}")

    if args.laws_only:
        logger.info(
            f"\nLaws-only index saved to {save_dir}. "
            "To use it for validation, set dense_dir to this path in config "
            "or pass --dense-dir to validation script.\n"
            "For full corpus, run: python scripts/03_build_dense.py"
        )
    else:
        logger.info("Dense index built successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build dense FAISS index")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--laws-only", action="store_true",
                        help="Index only laws_de.csv (175K docs, ~14min) for quick validation")
    parser.add_argument("--model", choices=["bge-m3", "e5"], default="bge-m3",
                        help="bge-m3 (default, best quality) or e5 (3x faster)")
    parser.add_argument("--force", action="store_true", help="Re-encode even if mmap exists")
    main(parser.parse_args())
