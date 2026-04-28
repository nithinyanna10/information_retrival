#!/usr/bin/env python3
"""
Script 01: Load and validate all data files.
Outputs:
  - artifacts/corpus.pkl  (merged, deduplicated corpus)
  - artifacts/cooccurrence.pkl
  - Console: corpus stats, citation vocab size
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.load_data import load_corpus, load_train, load_val, build_citation_index
from src.cooccurrence import build_cooccurrence
from src.utils import load_config, get_logger, ensure_dir

logger = get_logger("01_prepare_data")


def main(args):
    cfg = load_config(args.config)
    ensure_dir("artifacts")

    # ── Load corpus ────────────────────────────────────────────────────────
    corpus = load_corpus(
        laws_path=cfg["data"]["laws_path"],
        court_path=cfg["data"]["court_path"],
        chunksize=cfg["data"].get("chunksize", 50_000),
        cache_path=cfg["data"]["corpus_cache"] if not args.force else None,
    )

    # ── Citation vocabulary ────────────────────────────────────────────────
    vocab = build_citation_index(corpus)
    logger.info(f"Citation vocabulary size: {len(vocab):,}")

    source_counts = corpus["source"].value_counts()
    for src, cnt in source_counts.items():
        logger.info(f"  {src}: {cnt:,}")

    # ── Load and validate training labels ─────────────────────────────────
    train_path = Path(cfg["data"]["train_path"])
    if train_path.exists():
        train_df = load_train(str(train_path))
        logger.info(f"Train queries: {len(train_df)}")

        # Check how many gold citations are in vocab
        all_gold = [c for row in train_df["gold_list"] for c in row]
        in_vocab = sum(1 for c in all_gold if c in vocab)
        logger.info(
            f"Train gold citations: {len(all_gold)} total, "
            f"{in_vocab} ({100*in_vocab/max(len(all_gold),1):.1f}%) in corpus vocab"
        )
        if len(all_gold) - in_vocab > 0:
            oov_examples = [c for c in all_gold if c not in vocab][:5]
            logger.warning(f"OOV gold examples: {oov_examples}")

        # Build co-occurrence graph
        build_cooccurrence(
            train_df,
            save_path=cfg["artifacts"]["cooccurrence_path"],
        )
    else:
        logger.warning(f"Train file not found: {train_path}")

    val_path = Path(cfg["data"]["val_path"])
    if val_path.exists():
        val_df = load_val(str(val_path))
        logger.info(f"Val queries: {len(val_df)}")

    test_path = Path(cfg["data"]["test_path"])
    if test_path.exists():
        from src.load_data import load_test
        test_df = load_test(str(test_path))
        logger.info(f"Test queries: {len(test_df)}")

    logger.info("Data preparation complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare and validate data")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="Re-build even if cache exists")
    main(parser.parse_args())
