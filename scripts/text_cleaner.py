"""
text_cleaner.py — Light, meaning-preserving transcript cleaner.

Deliberately avoids lemmatization, stopword removal, or punctuation stripping
because those operations destroy conversational meaning that the LoRA model
needs to learn from.
"""
import re

# Timestamps in various formats: 0:03 / 1:23:45 / [00:05] / (1:30:00)
_TS_BRACKETS = re.compile(r"[\[\(]\d{1,2}:\d{2}(?::\d{2})?[\]\)]")
_TS_BARE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")

# Filler words — matched at word boundaries to avoid substring collisions.
# "like" is only removed when standing alone (not in "likely", "unlike", etc.)
_FILLERS = [
    r"\bum+\b",
    r"\buh+\b",
    r"\bahh?\b",
    r"\bhmm+\b",
    r"\byou know\b",
    r"\bbasically\b",
    r"\bactually\b",
    r"\bright[?!]?",          # "right" / "right?" / "right!" — also consume trailing ?/!
    r"\bkind of\b",
    r"\bsort of\b",
    r"\bI mean\b",
    r"\byou see\b",
    r"\bI guess\b",
    r"\bhonestly\b",
    r"\bI think,?\b",         # "I think" / "I think,"
    r"(?<!\w)like(?!\w)",     # standalone "like"
]
_FILLER_RE = re.compile("|".join(_FILLERS), re.IGNORECASE)

# Collapse runs of punctuation left by filler removal, e.g. ", ," → "," or "? ," → ","
_DOUBLE_PUNCT = re.compile(r"([,;?!])\s*[,;?!]+")
# Orphaned punctuation at start of string or after space: " ? word" → " word"
_ORPHAN_PUNCT = re.compile(r"(?<!\w)\s*[?!]\s+")
# Multiple spaces / newlines → single space
_WHITESPACE = re.compile(r"\s+")
# Leading punctuation artefacts after filler removal: ", text" → "Text"
_LEADING_PUNCT = re.compile(r"^\s*[,;?!]+\s*")


class TextCleaner:
    """
    Clean a single text string extracted from a meeting transcript.

    Parameters
    ----------
    remove_fillers : bool
        If True (default), remove common spoken filler words.
        Set to False to preserve all text exactly as transcribed.
    """

    def __init__(self, remove_fillers: bool = True):
        self.remove_fillers = remove_fillers

    def clean(self, text: str) -> str:
        """Apply the full cleaning pipeline and return the cleaned string."""
        # 1. Remove bracketed timestamps first
        text = _TS_BRACKETS.sub("", text)
        # 2. Remove bare timestamps (standalone digits:digits)
        text = _TS_BARE.sub("", text)
        # 3. Optionally remove fillers
        if self.remove_fillers:
            text = _FILLER_RE.sub("", text)
            # Tidy up double/orphaned punctuation left behind
            text = _DOUBLE_PUNCT.sub(r"\1", text)
            text = _ORPHAN_PUNCT.sub(" ", text)
        # 4. Normalise whitespace
        text = _WHITESPACE.sub(" ", text).strip()
        # 5. Remove leading punctuation artefacts
        text = _LEADING_PUNCT.sub("", text).strip()
        # 6. Capitalise first character if the string starts with a lowercase letter
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        return text
