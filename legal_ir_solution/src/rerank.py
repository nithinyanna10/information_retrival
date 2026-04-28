"""Cross-encoder reranking with bge-reranker-v2-m3."""

from typing import List, Tuple

from .utils import get_logger, Timer, get_device

logger = get_logger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 16):
        from FlagEmbedding import FlagReranker

        device = get_device(device)
        logger.info(f"Loading reranker: {model_name} on {device}")
        with Timer("reranker load", logger):
            self.model = FlagReranker(
                model_name,
                use_fp16=(device == "cuda"),
                device=device,
            )
        self.batch_size = batch_size
        logger.info("Reranker ready")

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[str, str]],  # [(citation, text), ...]
        top_k: int | None = None,
    ) -> List[Tuple[str, float]]:
        """
        Score (query, passage) pairs and return [(citation, score)] descending.
        candidates: list of (citation_string, passage_text)
        """
        if not candidates:
            return []

        pairs = [[query, text] for _, text in candidates]
        citations = [cite for cite, _ in candidates]

        scores = self.model.compute_score(
            pairs,
            normalize=True,
            batch_size=self.batch_size,
        )

        if not isinstance(scores, list):
            scores = scores.tolist()

        ranked = sorted(zip(citations, scores), key=lambda x: x[1], reverse=True)

        if top_k is not None:
            ranked = ranked[:top_k]

        return ranked


def build_reranker(cfg: dict) -> CrossEncoderReranker | None:
    if not cfg["reranker"].get("enabled", True):
        return None
    return CrossEncoderReranker(
        model_name=cfg["reranker"]["model"],
        device=cfg["reranker"].get("device", "cpu"),
        batch_size=cfg["reranker"].get("batch_size", 16),
    )
