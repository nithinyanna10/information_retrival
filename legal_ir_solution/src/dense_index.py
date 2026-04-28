"""Dense FAISS index: encode corpus, build index, query."""

import gc
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .utils import get_logger, ensure_dir, cache_exists, Timer, get_device

logger = get_logger(__name__)


# ─── Encoder wrappers ────────────────────────────────────────────────────────


class BGEM3Encoder:
    """BGE-M3: dense + sparse in one model."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu"):
        from FlagEmbedding import BGEM3FlagModel

        logger.info(f"Loading BGE-M3: {model_name} on {device}")
        self.model = BGEM3FlagModel(
            model_name, use_fp16=(device == "cuda"), device=device
        )
        self.dim = 1024

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        max_length: int = 512,
        return_sparse: bool = False,
    ) -> np.ndarray:
        out = self.model.encode(
            texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=return_sparse,
            return_colbert_vecs=False,
        )
        return out["dense_vecs"].astype(np.float32)

    def encode_sparse(self, texts: List[str], batch_size: int = 32) -> List[dict]:
        """Return sparse weight dicts for lexical hybrid retrieval."""
        out = self.model.encode(
            texts,
            batch_size=batch_size,
            return_dense=False,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        return out["lexical_weights"]


class MultilingualE5Encoder:
    """Fallback: intfloat/multilingual-e5-large."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-large", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading SentenceTransformer: {model_name} on {device}")
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        self._query_prefix = "query: "
        self._doc_prefix = "passage: "

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        max_length: int = 512,
        is_query: bool = False,
    ) -> np.ndarray:
        prefix = self._query_prefix if is_query else self._doc_prefix
        prefixed = [prefix + t for t in texts]
        return self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)


def load_encoder(cfg: dict):
    device = get_device(cfg["dense"].get("device", "cpu"))
    model_name = cfg["dense"]["model"]
    if "bge-m3" in model_name.lower():
        return BGEM3Encoder(model_name, device=device)
    else:
        return MultilingualE5Encoder(model_name, device=device)


# ─── FAISS index ─────────────────────────────────────────────────────────────


class DenseIndex:
    """FAISS index with citation lookup."""

    def __init__(self, faiss_index, citations: List[str], dim: int):
        self.index = faiss_index
        self.citations = citations
        self.dim = dim

    def search(self, query_vec: np.ndarray, top_k: int = 100) -> List[Tuple[str, float]]:
        """query_vec: (1, dim) normalized float32."""
        if query_vec.ndim == 1:
            query_vec = query_vec[np.newaxis, :]
        scores, indices = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.citations[idx], float(score)))
        return results


def _encode_in_batches(
    encoder,
    texts: List[str],
    batch_size: int,
    max_length: int,
    emb_path: Path,
) -> np.ndarray:
    """Encode texts in chunks, accumulate on disk to avoid OOM."""
    n = len(texts)
    dim = encoder.dim
    emb_mmap = np.memmap(emb_path, dtype="float32", mode="w+", shape=(n, dim))

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = texts[start:end]
        vecs = encoder.encode(batch, batch_size=batch_size, max_length=max_length)
        # L2-normalize for cosine similarity via inner product
        norms = np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-9)
        vecs = vecs / norms
        emb_mmap[start:end] = vecs
        if (start // batch_size) % 20 == 0:
            logger.info(f"  encoded {end:,}/{n:,} docs")
        del vecs
        gc.collect()

    emb_mmap.flush()
    return emb_mmap


def build_dense_index(
    corpus: pd.DataFrame,
    encoder,
    cfg: dict,
    save_dir: str,
    force_rebuild: bool = False,
) -> DenseIndex:
    import faiss

    save_dir = Path(save_dir)
    ensure_dir(save_dir)

    faiss_path = save_dir / "index.faiss"
    citations_path = save_dir / "citations.npy"
    emb_path = save_dir / "embeddings.mmap"

    citations = corpus["citation"].tolist()
    texts = corpus["text"].tolist()
    n = len(texts)
    dim = encoder.dim
    batch_size = cfg["dense"]["batch_size"]
    max_length = cfg["dense"]["max_length"]
    index_type = cfg["dense"].get("index_type", "ivf")

    # ── Step 1: encode (or load from mmap) ────────────────────────────────
    if not force_rebuild and emb_path.exists():
        logger.info(f"Loading embeddings from {emb_path}")
        embeddings = np.memmap(emb_path, dtype="float32", mode="r", shape=(n, dim))
    else:
        logger.info(f"Encoding {n:,} corpus documents with {encoder.__class__.__name__}")
        with Timer("corpus encoding", logger):
            embeddings = _encode_in_batches(encoder, texts, batch_size, max_length, emb_path)

    np.save(citations_path, np.array(citations))

    # ── Step 2: build or load FAISS index ─────────────────────────────────
    if not force_rebuild and faiss_path.exists():
        logger.info(f"Loading FAISS index from {faiss_path}")
        index = faiss.read_index(str(faiss_path))
    else:
        logger.info(f"Building FAISS {index_type.upper()} index (dim={dim}, n={n:,})")
        with Timer("FAISS build", logger):
            if index_type == "flat" or n < 10_000:
                index = faiss.IndexFlatIP(dim)
                index.add(np.array(embeddings))
            else:
                nlist = cfg["dense"].get("ivf_nlist", 2048)
                nlist = min(nlist, n // 10)  # sanity cap
                quantizer = faiss.IndexFlatIP(dim)
                index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

                train_size = min(max(nlist * 40, 100_000), n)
                train_sample = np.array(embeddings[:train_size])
                logger.info(f"  Training IVF on {train_size:,} samples")
                index.train(train_sample)

                batch = 200_000
                for start in range(0, n, batch):
                    index.add(np.array(embeddings[start : start + batch]))
                    logger.info(f"  added {min(start + batch, n):,}/{n:,} to index")

                index.nprobe = cfg["dense"].get("ivf_nprobe", 128)

        faiss.write_index(index, str(faiss_path))
        logger.info(f"FAISS index saved → {faiss_path}")

    return DenseIndex(index, citations, dim)


def encode_queries(encoder, queries: List[str], cfg: dict) -> np.ndarray:
    """Encode query strings; returns (N, dim) normalized float32."""
    batch_size = cfg["dense"]["batch_size"]
    max_length = cfg["dense"]["max_length"]

    if isinstance(encoder, MultilingualE5Encoder):
        vecs = encoder.encode(queries, batch_size=batch_size, max_length=max_length, is_query=True)
    else:
        vecs = encoder.encode(queries, batch_size=batch_size, max_length=max_length)

    norms = np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-9)
    return (vecs / norms).astype(np.float32)
