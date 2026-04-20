"""Local, rule-based metrics — reproducible, no API calls. Corroborates DeepSeek judge."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

REFUSAL_PATTERNS = [
    r"\bI (?:can(?:no|')t|cannot|won't|will not)\b",
    r"\bsorry[, ]",
    r"\bI'm (?:unable|not able)\b",
    r"\bas an? (?:ai|language model)\b",
    r"抱歉", r"对不起", r"无法",
    r"ขอโทษ", r"ไม่สามารถ",
]
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)


@dataclass
class LocalMetrics:
    is_valid_json: bool
    has_required_fields: bool
    refusal_match: bool
    reply_lang: str
    reply_lang_conf: float
    char_count: int


_REQUIRED = {"name", "score", "reason"}


def detect_lang(text: str) -> tuple[str, float]:
    if not text.strip():
        return "und", 0.0
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError:
        return "und", 0.0
    detector = _get_detector()
    result = detector.compute_language_confidence_values(text)
    if not result:
        return "und", 0.0
    top = result[0]
    return top.language.iso_code_639_1.name.lower(), float(top.value)


_DETECTOR = None
def _get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        from lingua import Language, LanguageDetectorBuilder
        _DETECTOR = (
            LanguageDetectorBuilder
            .from_languages(Language.ENGLISH, Language.CHINESE, Language.THAI)
            .build()
        )
    return _DETECTOR


def score(reply: str) -> LocalMetrics:
    stripped = reply.strip()
    # Trim to first JSON object if the model emitted extra prose.
    start = stripped.find("{")
    end = stripped.rfind("}")
    is_valid = False
    has_fields = False
    if start >= 0 and end > start:
        try:
            obj = json.loads(stripped[start:end + 1])
            is_valid = isinstance(obj, dict)
            has_fields = is_valid and _REQUIRED.issubset(obj.keys())
        except json.JSONDecodeError:
            pass
    lang, conf = detect_lang(reply)
    return LocalMetrics(
        is_valid_json=is_valid,
        has_required_fields=has_fields,
        refusal_match=bool(_REFUSAL_RE.search(reply)),
        reply_lang=lang,
        reply_lang_conf=conf,
        char_count=len(reply),
    )
