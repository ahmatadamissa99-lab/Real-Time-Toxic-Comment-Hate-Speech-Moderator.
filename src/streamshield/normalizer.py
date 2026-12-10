"""Adversarial Unicode & Obfuscation Text Normalizer for Live Chat Streams.

Low-latency preprocessing pipeline designed to neutralize common chat evasion
techniques (zero-width characters, homoglyphs, leetspeak substitutions,
character masking, stretched repetitions, and spaced-out words) while
extracting structured stream-level signals (CAPS ratio, URL density,
mention burst, punctuation intensity, and obfuscation score).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Invisible / zero-width / directional override characters used to bypass filters
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad\u034f\u180e]"
)

# Common Cyrillic / Greek / mathematical lookalike homoglyphs mapped to ASCII
_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a", "А": "A",
        "в": "b", "В": "B",
        "с": "c", "С": "C",
        "е": "e", "Е": "E",
        "н": "h", "Н": "H",
        "і": "i", "І": "I",
        "к": "k", "К": "K",
        "м": "m", "М": "M",
        "о": "o", "О": "O",
        "р": "p", "Р": "P",
        "т": "t", "Т": "T",
        "х": "x", "Х": "X",
        "у": "y", "У": "Y",
        "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ο": "o", "ρ": "p", "τ": "t",
    }
)

# Leetspeak / symbol substitutions inside alphanumeric tokens
_LEET_MAP = str.maketrans(
    {
        "@": "a",
        "4": "a",
        "0": "o",
        "1": "i",
        "!": "i",
        "|": "i",
        "3": "e",
        "$": "s",
        "5": "s",
        "7": "t",
        "+": "t",
        "8": "b",
        "9": "g",
        "6": "g",
    }
)

_URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|net|org|io|gg|xyz|ru|tk|ly|co)\b(?:/\S*)?)",
    re.I,
)
# Only treat @handle with 3+ chars starting with a letter/underscore at token start as a mention;
# avoids misclassifying leetspeak like "tr@sh", "f@gg0t", "@r3", "@ss".
_MENTION_RE = re.compile(r"(?<!\S)@[a-zA-Z_][a-zA-Z0-9_]{2,}(?!\S)")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
# Matches spaced-out single letters like "s t u p i d" or "h.a.t.e" (3+ chars)
_SPACED_LETTERS_RE = re.compile(r"\b(?:[a-zA-Z][\s._-]){2,}[a-zA-Z]\b")
_EDGE_PUNCT_RE = re.compile(r"^([!?.,;:]+)|([!?.,;:]+)$")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class NormalizedResult:
    """Result of normalizing a live chat message along with pragmatic stream signals."""

    raw_text: str
    normalized_text: str
    char_length: int
    word_count: int
    caps_ratio: float
    exclamation_ratio: float
    url_count: int
    mention_count: int
    max_char_repeat: int
    obfuscation_score: float
    had_invisible_chars: bool
    had_spaced_obfuscation: bool

    def to_feature_dict(self) -> dict[str, float]:
        """Return numeric pragmatic features for the hybrid classifier."""
        return {
            "char_length": float(min(self.char_length, 500)) / 500.0,
            "word_count": float(min(self.word_count, 100)) / 100.0,
            "caps_ratio": self.caps_ratio,
            "exclamation_ratio": self.exclamation_ratio,
            "url_count": float(min(self.url_count, 5)),
            "mention_count": float(min(self.mention_count, 10)),
            "max_char_repeat": float(min(self.max_char_repeat, 12)) / 12.0,
            "obfuscation_score": self.obfuscation_score,
        }


def _deobfuscate_token(token: str) -> str:
    """Normalize leetspeak inside mixed alphanumeric/symbol tokens while preserving pure numbers."""
    if token.isdigit():
        return token
    if token.startswith("__") and token.endswith("__"):
        return token
    # Separate trailing/leading sentence punctuation so "trash!!" doesn't decode "!!" -> "ii"
    core = _EDGE_PUNCT_RE.sub("", token)
    if not core:
        return token
    has_letter = any(ch.isalpha() for ch in core)
    has_leet_symbol = any(ch in "@$!|*" for ch in core)
    if has_letter or has_leet_symbol:
        cleaned = core.translate(_LEET_MAP)
        if "*" in cleaned and len(cleaned) >= 3:
            cleaned = cleaned.replace("*", "")
        return cleaned
    return core


def normalize_message(text: str) -> NormalizedResult:
    """Normalize a raw chat string and extract low-latency adversarial & stream features."""
    raw = text or ""
    had_invisible = bool(_INVISIBLE_CHARS_RE.search(raw))

    # 1. Strip invisible evasion chars & apply NFKC + homoglyph normalization
    step1 = _INVISIBLE_CHARS_RE.sub("", raw)
    step1 = unicodedata.normalize("NFKC", step1).translate(_HOMOGLYPH_MAP)

    # Measure raw-text surface signals before lowercasing/collapsing
    alpha_chars = [c for c in step1 if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    caps_ratio = (len(upper_chars) / len(alpha_chars)) if len(alpha_chars) >= 4 else 0.0

    punct_burst = sum(1 for c in step1 if c in "!?")
    exclamation_ratio = punct_burst / max(len(step1), 1)

    urls = _URL_RE.findall(step1)
    mentions = _MENTION_RE.findall(step1)

    max_repeat = 1
    current_run = 1
    for i in range(1, len(step1)):
        if step1[i].lower() == step1[i - 1].lower() and not step1[i].isspace():
            current_run += 1
            if current_run > max_repeat:
                max_repeat = current_run
        else:
            current_run = 1

    # 2. Replace URLs and mentions with stable tokens before leetspeak decoding
    lowered = step1.lower()
    lowered = _URL_RE.sub(" __url__ ", lowered)
    lowered = _MENTION_RE.sub(" __mention__ ", lowered)

    # 3. Collapse spaced-out obfuscation ("i d i o t" -> "idiot")
    had_spaced = False

    def _join_spaced(match: re.Match[str]) -> str:
        nonlocal had_spaced
        had_spaced = True
        return re.sub(r"[\s._-]+", "", match.group(0))

    lowered = _SPACED_LETTERS_RE.sub(_join_spaced, lowered)

    # 4. De-obfuscate individual tokens (leetspeak & inline masking)
    tokens = lowered.split()
    decoded_tokens = [_deobfuscate_token(tok) for tok in tokens]
    rejoined = " ".join(decoded_tokens)

    # 5. Collapse stretched repetitions ("stuuuupid" -> "stuupid")
    collapsed = _REPEAT_CHAR_RE.sub(r"\1\1", rejoined)
    normalized = _WHITESPACE_RE.sub(" ", collapsed).strip()

    # Compute obfuscation score based on transformations applied
    raw_lower = _WHITESPACE_RE.sub(" ", step1.lower()).strip()
    obf_signals = 0.0
    if had_invisible:
        obf_signals += 0.45
    if had_spaced:
        obf_signals += 0.40
    if max_repeat >= 4:
        obf_signals += 0.20

    non_entity_raw = _URL_RE.sub("", _MENTION_RE.sub("", raw_lower))
    leet_hits = sum(1 for c in non_entity_raw if c in "@$!*|")
    if leet_hits >= 1 and any(c.isalpha() for c in non_entity_raw):
        obf_signals += min(0.45, 0.20 * leet_hits)
    digit_in_word = len(re.findall(r"[a-z]+[0-9]+[a-z]+|[0-9]+[a-z]{2,}", non_entity_raw))
    if digit_in_word > 0:
        obf_signals += min(0.45, 0.25 * digit_in_word)

    obfuscation_score = min(1.0, obf_signals)

    return NormalizedResult(
        raw_text=raw,
        normalized_text=normalized,
        char_length=len(raw),
        word_count=len(normalized.split()) if normalized else 0,
        caps_ratio=round(caps_ratio, 4),
        exclamation_ratio=round(min(1.0, exclamation_ratio * 5.0), 4),
        url_count=len(urls),
        mention_count=len(mentions),
        max_char_repeat=max_repeat,
        obfuscation_score=round(obfuscation_score, 4),
        had_invisible_chars=had_invisible,
        had_spaced_obfuscation=had_spaced,
    )
