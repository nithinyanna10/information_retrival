"""Text preprocessing: tokenization, translation, query expansion."""

import re
from typing import Dict, List, Optional

from .utils import get_logger, Timer

logger = get_logger(__name__)

# Swiss federal law abbreviation → German full name
LAW_ABBR = {
    "ZGB": "Zivilgesetzbuch",
    "OR": "Obligationenrecht",
    "StGB": "Strafgesetzbuch",
    "BV": "Bundesverfassung",
    "VwVG": "Verwaltungsverfahrensgesetz",
    "BGG": "Bundesgerichtsgesetz",
    "BGE": "Bundesgerichtsentscheid",
    "SchKG": "Schuldbetreibungs Konkursgesetz",
    "AHVG": "Alters Hinterlassenenversicherungsgesetz",
    "IVG": "Invalidenversicherungsgesetz",
    "KVG": "Krankenversicherungsgesetz",
    "UVG": "Unfallversicherungsgesetz",
    "ArG": "Arbeitsgesetz",
    "DSG": "Datenschutzgesetz",
    "RPG": "Raumplanungsgesetz",
    "USG": "Umweltschutzgesetz",
    "AuG": "Ausländergesetz",
    "EMRK": "Europäische Menschenrechtskonvention",
    "StPO": "Strafprozessordnung",
    "ZPO": "Zivilprozessordnung",
    "MSchG": "Markenschutzgesetz",
    "PatG": "Patentgesetz",
    "URG": "Urheberrechtsgesetz",
    "GmbHG": "Gesellschaft mit beschränkter Haftung",
    "FusG": "Fusionsgesetz",
    "FINMAG": "Finanzmarktaufsichtsgesetz",
    "BankG": "Bankengesetz",
    "VAG": "Versicherungsaufsichtsgesetz",
    "MWSTG": "Mehrwertsteuergesetz",
    "DBG": "Direkte Bundessteuer",
    "StHG": "Steuerharmonisierungsgesetz",
}


def expand_legal_abbreviations(text: str) -> str:
    """Insert German full name alongside known law abbreviations."""
    for abbr, expansion in LAW_ABBR.items():
        text = re.sub(
            rf"\b{re.escape(abbr)}\b",
            f"{abbr} ({expansion})",
            text,
        )
    return text


def tokenize_german(text: str) -> List[str]:
    """Whitespace + subword tokenization for BM25, preserving umlauts."""
    text = text.lower()
    tokens = re.findall(r"[a-zäöüß0-9]+", text)
    return [t for t in tokens if len(t) >= 2]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class QueryPreprocessor:
    """Handles translation and expansion of English legal queries."""

    def __init__(self, translation_model: Optional[str] = None):
        self._translator = None
        if translation_model:
            self._load_translator(translation_model)

    def _load_translator(self, model_name: str) -> None:
        try:
            from transformers import MarianMTModel, MarianTokenizer

            logger.info(f"Loading translation model: {model_name}")
            with Timer("translator load", logger):
                self._tokenizer = MarianTokenizer.from_pretrained(model_name)
                self._model = MarianMTModel.from_pretrained(model_name)
                self._model.eval()
            self._translator = True  # sentinel: model is loaded
            logger.info("Translation model ready")
        except Exception as exc:
            logger.warning(f"Translation model failed to load ({exc}); skipping translation")
            self._translator = None

    def _do_translate(self, texts: List[str]) -> List[str]:
        import torch
        inputs = self._tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=512,
        )
        with torch.no_grad():
            translated = self._model.generate(**inputs, max_new_tokens=512)
        return [
            self._tokenizer.decode(t, skip_special_tokens=True)
            for t in translated
        ]

    def translate(self, query: str) -> str:
        if not self._translator:
            return query
        try:
            return self._do_translate([query])[0]
        except Exception as exc:
            logger.warning(f"Translation failed for query ({exc})")
            return query

    def translate_batch(self, queries: List[str], batch_size: int = 16) -> List[str]:
        if not self._translator:
            return queries
        results = []
        try:
            for i in range(0, len(queries), batch_size):
                batch = queries[i : i + batch_size]
                results.extend(self._do_translate(batch))
        except Exception as exc:
            logger.warning(f"Batch translation failed ({exc})")
            return queries
        return results

    def process(self, query: str, translate: bool = True) -> Dict[str, str]:
        """Return multiple query formulations."""
        translated = self.translate(query) if translate else query
        expanded = expand_legal_abbreviations(query)
        translated_expanded = expand_legal_abbreviations(translated)
        return {
            "original": query,
            "translated": translated,
            "expanded": expanded,
            "translated_expanded": translated_expanded,
        }
