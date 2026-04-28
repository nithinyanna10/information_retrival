#!/usr/bin/env python3
"""
Script 00: Download all required models from HuggingFace into models/.
Run this once before any other script.

Usage:
  python scripts/00_download_models.py
  python scripts/00_download_models.py --skip-translation   # if no internet issue
  python scripts/00_download_models.py --models-dir /path/to/models
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import get_logger, ensure_dir

logger = get_logger("00_download_models")

MODELS = {
    "embedder_primary": "BAAI/bge-m3",
    "embedder_backup": "intfloat/multilingual-e5-large",
    "reranker": "BAAI/bge-reranker-v2-m3",
    "translator": "Helsinki-NLP/opus-mt-en-de",
}


def download_model(repo_id: str, local_dir: Path, force: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    model_dir = local_dir / repo_id.replace("/", "--")
    if model_dir.exists() and any(model_dir.iterdir()) and not force:
        logger.info(f"  Already cached: {model_dir}")
        return model_dir

    logger.info(f"  Downloading {repo_id} → {model_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
    )
    logger.info(f"  Done: {model_dir}")
    return model_dir


def verify_model(model_dir: Path, model_name: str) -> bool:
    """Quick load check to confirm the model works."""
    try:
        if "reranker" in model_name.lower():
            from FlagEmbedding import FlagReranker
            m = FlagReranker(str(model_dir), use_fp16=False)
            score = m.compute_score(
                [["contract law question", "Vertragsrecht Obligationenrecht"]],
                normalize=True,
            )
            logger.info(f"  Reranker OK (score={score[0]:.3f})")

        elif "bge-m3" in model_name.lower():
            from FlagEmbedding import BGEM3FlagModel
            m = BGEM3FlagModel(str(model_dir), use_fp16=False)
            out = m.encode(["test legal query"], return_dense=True, return_sparse=False)
            logger.info(f"  BGE-M3 OK (dim={out['dense_vecs'].shape[-1]})")

        elif "opus-mt" in model_name.lower():
            from transformers import MarianMTModel, MarianTokenizer
            import torch
            tok = MarianTokenizer.from_pretrained(str(model_dir))
            mdl = MarianMTModel.from_pretrained(str(model_dir))
            inputs = tok(["This is a contract law question."], return_tensors="pt",
                         padding=True, truncation=True)
            with torch.no_grad():
                out = mdl.generate(**inputs, max_new_tokens=64)
            text = tok.decode(out[0], skip_special_tokens=True)
            logger.info(f"  Translator OK → '{text}'")

        else:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(str(model_dir), device="cpu")
            vec = m.encode(["test"])
            logger.info(f"  SentenceTransformer OK (dim={vec.shape[-1]})")

        return True
    except Exception as e:
        logger.warning(f"  Verification failed for {model_name}: {e}")
        return False


def update_config(models_dir: Path, skip_translation: bool, config_path: str) -> None:
    """Rewrite config to point model names at local dirs."""
    import yaml

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    embedder_dir = models_dir / MODELS["embedder_primary"].replace("/", "--")
    reranker_dir = models_dir / MODELS["reranker"].replace("/", "--")
    backup_dir = models_dir / MODELS["embedder_backup"].replace("/", "--")
    trans_dir = models_dir / MODELS["translator"].replace("/", "--")

    cfg["dense"]["model"] = str(embedder_dir)
    cfg["dense"]["backup_model"] = str(backup_dir)
    cfg["reranker"]["model"] = str(reranker_dir)

    if not skip_translation and trans_dir.exists():
        cfg["retrieval"]["translation_model"] = str(trans_dir)
    else:
        cfg["retrieval"]["use_translation"] = False
        logger.info("Translation disabled in config (skipped or not downloaded)")

    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

    logger.info(f"Config updated → {config_path}")


def main(args):
    models_dir = Path(args.models_dir)
    ensure_dir(models_dir)

    to_download = {k: v for k, v in MODELS.items()
                   if not (args.skip_translation and k == "translator")}

    logger.info(f"Downloading {len(to_download)} models to {models_dir}/")
    logger.info("This may take 10–30 minutes depending on connection speed.\n")

    failed = []
    downloaded_dirs = {}

    for role, repo_id in to_download.items():
        logger.info(f"[{role}] {repo_id}")
        try:
            model_dir = download_model(repo_id, models_dir, force=args.force)
            downloaded_dirs[role] = model_dir

            if args.verify:
                ok = verify_model(model_dir, repo_id)
                if not ok:
                    failed.append(repo_id)
        except Exception as e:
            logger.error(f"  FAILED {repo_id}: {e}")
            failed.append(repo_id)

    # Update config to point at local dirs
    update_config(
        models_dir,
        skip_translation=args.skip_translation,
        config_path=args.config,
    )

    print("\n" + "=" * 60)
    if failed:
        print(f"  {len(to_download) - len(failed)}/{len(to_download)} models downloaded")
        print(f"  FAILED: {failed}")
        print("  Re-run with --force to retry failed models.")
    else:
        print(f"  All {len(to_download)} models downloaded successfully.")
        print(f"  Config updated: {args.config}")
        print("\nNext step:")
        print("  python scripts/01_prepare_data.py")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download all required models")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models-dir", default="models", help="Local directory for model weights")
    parser.add_argument("--skip-translation", action="store_true",
                        help="Skip Helsinki EN→DE model (saves ~300MB; BM25 works without it)")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument("--verify", action="store_true",
                        help="Run a quick inference test after each download")
    main(parser.parse_args())
