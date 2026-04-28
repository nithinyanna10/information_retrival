#!/usr/bin/env python3
"""
Script 06: Convert predictions dict → submission.csv.

Usage:
  python scripts/06_make_submission.py
  python scripts/06_make_submission.py --preds artifacts/test_predictions.pkl \
      --out submission.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.load_data import load_test, load_corpus, build_citation_index, validate_predictions_against_vocab
from src.utils import load_config, get_logger, load_pickle

logger = get_logger("06_make_submission")


def main(args):
    cfg = load_config(args.config)

    preds_path = args.preds or "artifacts/test_predictions.pkl"
    out_path = args.out or "submission.csv"

    if not Path(preds_path).exists():
        logger.error(f"Predictions file not found: {preds_path}")
        logger.error("Run script 05 first: python scripts/05_predict_test.py")
        sys.exit(1)

    predictions = load_pickle(preds_path)
    test_df = load_test(cfg["data"]["test_path"])

    # Final vocab guard: strip any OOV citations
    corpus = load_corpus(
        laws_path=cfg["data"]["laws_path"],
        court_path=cfg["data"]["court_path"],
        cache_path=cfg["data"]["corpus_cache"],
    )
    vocab = build_citation_index(corpus)
    predictions = validate_predictions_against_vocab(predictions, vocab)

    # Build submission DataFrame
    rows = []
    for _, row in test_df.iterrows():
        qid = row["query_id"]
        cites = predictions.get(qid, [])
        rows.append({
            "query_id": qid,
            "predicted_citations": ";".join(cites),
        })

    submission = pd.DataFrame(rows)

    # Validate format
    assert list(submission.columns) == ["query_id", "predicted_citations"]
    n_empty = (submission["predicted_citations"] == "").sum()
    n_total = len(submission)
    avg_cites = submission["predicted_citations"].apply(
        lambda x: len(x.split(";")) if x else 0
    ).mean()

    logger.info(f"Submission rows: {n_total}")
    logger.info(f"Empty predictions: {n_empty} ({100*n_empty/n_total:.1f}%)")
    logger.info(f"Avg citations per query: {avg_cites:.2f}")

    submission.to_csv(out_path, index=False)
    logger.info(f"Submission written → {out_path}")

    # Show sample
    print("\nSubmission preview:")
    print(submission.head(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate submission.csv")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--preds", default=None, help="Path to predictions pkl")
    parser.add_argument("--out", default="submission.csv")
    main(parser.parse_args())
