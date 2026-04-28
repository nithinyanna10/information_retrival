"""Load and validate all data files."""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .utils import get_logger, save_pickle, load_pickle, cache_exists, Timer

logger = get_logger(__name__)


def load_corpus(
    laws_path: str,
    court_path: str,
    chunksize: int = 50_000,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """Load and merge retrieval corpus, with disk caching."""
    if cache_path and cache_exists(cache_path):
        logger.info(f"Loading corpus from cache: {cache_path}")
        return load_pickle(cache_path)

    with Timer("corpus load", logger):
        frames = []

        if Path(laws_path).exists():
            logger.info(f"Reading laws: {laws_path}")
            laws = pd.read_csv(laws_path, dtype=str)
            laws["source"] = "law"
            logger.info(f"  {len(laws):,} law snippets")
            frames.append(laws)
        else:
            logger.warning(f"Laws file not found: {laws_path}")

        if court_path and Path(court_path).exists():
            logger.info(f"Reading court corpus (chunked): {court_path}")
            chunks = []
            for i, chunk in enumerate(
                pd.read_csv(court_path, dtype=str, chunksize=chunksize)
            ):
                chunks.append(chunk)
                if (i + 1) % 10 == 0:
                    logger.info(f"  ... loaded {(i+1)*chunksize:,} rows")
            court = pd.concat(chunks, ignore_index=True)
            court["source"] = "court"
            logger.info(f"  {len(court):,} court considerations")
            frames.append(court)
        else:
            logger.warning(
                f"Court file not found: {court_path}. Running laws-only mode."
            )

        if not frames:
            raise FileNotFoundError("No corpus files found. Place CSVs in data/")

        corpus = pd.concat(frames, ignore_index=True)

    # Validate and clean
    before = len(corpus)
    corpus = corpus.dropna(subset=["citation", "text"])
    corpus["citation"] = corpus["citation"].str.strip()
    corpus["text"] = corpus["text"].str.strip()
    corpus = corpus[corpus["citation"].str.len() > 0]
    corpus = corpus[corpus["text"].str.len() > 0]
    corpus = corpus.drop_duplicates(subset=["citation"])
    logger.info(
        f"Corpus ready: {len(corpus):,} unique citations "
        f"(dropped {before - len(corpus)} invalid/duplicate rows)"
    )

    corpus = corpus.reset_index(drop=True)

    if cache_path:
        save_pickle(corpus, cache_path)
        logger.info(f"Corpus cached → {cache_path}")

    return corpus


def load_queries(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["query"] = df["query"].str.strip()
    logger.info(f"Loaded {len(df)} queries from {path}")
    return df


def load_train(path: str) -> pd.DataFrame:
    df = load_queries(path)
    df["gold_citations"] = df["gold_citations"].fillna("")
    df["gold_list"] = df["gold_citations"].apply(_parse_citations)
    return df


def load_val(path: str) -> pd.DataFrame:
    return load_train(path)  # same schema


def load_test(path: str) -> pd.DataFrame:
    return load_queries(path)  # no gold labels


def _parse_citations(raw: str) -> List[str]:
    if not raw:
        return []
    return [c.strip() for c in raw.split(";") if c.strip()]


def build_citation_index(corpus: pd.DataFrame) -> Dict[str, int]:
    """Map citation string → integer row index in corpus."""
    return {row["citation"]: idx for idx, row in corpus.iterrows()}


def validate_predictions_against_vocab(
    predictions: Dict[str, List[str]],
    citation_vocab: Dict[str, int],
) -> Dict[str, List[str]]:
    """Strip any predicted citation not in the closed vocabulary."""
    clean = {}
    oov_total = 0
    for qid, cites in predictions.items():
        valid = [c for c in cites if c in citation_vocab]
        oov = len(cites) - len(valid)
        oov_total += oov
        clean[qid] = valid
    if oov_total:
        logger.warning(
            f"Dropped {oov_total} out-of-vocabulary citations across all queries"
        )
    return clean
