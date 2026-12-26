"""Document-level cleaning used for the CPT corpus (Urdu) and the English replay buffer.

Pipeline for one document (each step is counted by prepare_cpt_data.py):
  1. fix_unicode      : repair UTF-8-read-as-Latin-1 mojibake, drop lines containing
                        U+FFFD (malformed bytes), remove C0/C1 control and private-use chars.
  2. strip_html       : remove <script>/<style> blocks, tags, comments; unescape entities.
  3. strip_noise      : URLs, e-mails, emoji/pictographs, box-drawing, repeated punctuation.
  4. normalize        : Urdu only - Assignment 1 normalisation (urdu_normalize.normalize):
                        Arabic->Urdu letters, presentation forms, digits, tatweel,
                        invisible marks, whitespace.
  5. line filter      : Urdu - keep lines with >= 50% Arabic-script letters (A1 rule);
                        English - keep lines with >= 50% Latin letters.
  6. quality filter   : length, letter fraction, duplicate-line fraction, top 3-gram repetition.
Corpus-level steps (prepare_cpt_data.py): exact dedup (hash) and MinHash-LSH near-dedup.
"""
import hashlib
import html
import re
import unicodedata
import zlib
from collections import Counter

import numpy as np

from .common import script_counts
from .urdu_normalize import normalize as urdu_normalize

# ----------------------------------------------------------------- 1. unicode
_MOJIBAKE = re.compile("[ØÙÚÛ][\x80-\xbf]")  # Arabic-script UTF-8 decoded as Latin-1/cp1252
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_PRIVATE = re.compile("[\ue000-\uf8ff\U000f0000-\U000fffff]")


def _to_byte(c: str):
    try:
        return c.encode("cp1252")
    except UnicodeEncodeError:
        return bytes([ord(c)]) if ord(c) < 256 else None


def _try_fix_mojibake(text: str) -> str:
    """Undo 'UTF-8 bytes shown as cp1252/latin-1' (e.g. 'Ù¾Ø§Ú©' -> 'پاک'), line by line."""
    if len(_MOJIBAKE.findall(text)) < 3:
        return text
    out = []
    for line in text.split("\n"):
        if len(_MOJIBAKE.findall(line)) >= 2:
            bs = [_to_byte(c) for c in line]
            if all(b is not None for b in bs):
                try:
                    line = b"".join(bs).decode("utf-8")
                except UnicodeDecodeError:
                    pass
        out.append(line)
    return "\n".join(out)


def fix_unicode(text: str) -> str:
    text = _try_fix_mojibake(text)
    text = unicodedata.normalize("NFC", text)
    text = "\n".join(ln for ln in text.split("\n") if "\ufffd" not in ln)
    text = _CONTROL.sub("", text)
    text = _PRIVATE.sub("", text)
    return text


# ----------------------------------------------------------------- 2. html
_SCRIPT_STYLE = re.compile(r"<(script|style|noscript)\b[^>]*>.*?</\1\s*>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_BLOCK_TAG = re.compile(r"</?(p|div|br|li|ul|ol|h[1-6]|tr|table|section|article|blockquote)\b[^>]*>", re.I)
_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(\s[^<>]*)?/?>")
_ENTITY = re.compile(r"&(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]{2,8});")


def strip_html(text: str) -> str:
    if "<" in text:
        text = _SCRIPT_STYLE.sub(" ", text)
        text = _COMMENT.sub(" ", text)
        text = _BLOCK_TAG.sub("\n", text)
        text = _TAG.sub(" ", text)
    if "&" in text and _ENTITY.search(text):
        text = html.unescape(text)
    return text


# ----------------------------------------------------------------- 3. noise
_URL = re.compile(r"(https?://|www\.)\S+", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF"
    "\u2500-\u259f\u25a0-\u25ff\u2190-\u21ff\ufe0f\u200d\u20e3]"
)
_REPEAT_PUNCT = re.compile(r"([!؟?۔.,،*=_\-~#|/\\])\1{3,}")
_SPACES = re.compile(r"[ \t]+")


def strip_noise(text: str) -> str:
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _EMOJI.sub("", text)
    text = _REPEAT_PUNCT.sub(r"\1\1\1", text)
    text = _SPACES.sub(" ", text)
    return text


# ----------------------------------------------------------------- 5. lines
def keep_line(line: str, lang: str, min_ratio: float = 0.5) -> bool:
    ar, la, n = script_counts(line)
    if n == 0:
        return False
    return (ar if lang == "ur" else la) / n >= min_ratio


# ----------------------------------------------------------------- 6. quality
def quality_reason(text: str, min_chars: int = 200):
    """None if the document passes, else a short reason string (used for statistics)."""
    if len(text) < min_chars:
        return "too_short"
    letters = sum(c.isalpha() for c in text)
    if letters / max(1, len(text)) < 0.6:
        return "low_letter_fraction"
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 4:
        dup = 1 - len(set(lines)) / len(lines)
        if dup > 0.3:
            return "repeated_lines"
    words = text.split()
    if len(words) >= 50:
        grams = Counter(zip(words, words[1:], words[2:]))
        top = grams.most_common(1)[0][1] * 3 / len(words)
        if top > 0.2:
            return "repeated_ngrams"
    return None


def clean_document(text: str, lang: str):
    """Return (clean_text or None, reason). reason is 'ok' or why it was dropped."""
    text = fix_unicode(text)
    text = strip_html(text)
    text = strip_noise(text)
    if lang == "ur":
        text = urdu_normalize(text)
    else:
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
    text = "\n".join(ln for ln in text.split("\n") if keep_line(ln, lang) or ln == "")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    reason = quality_reason(text)
    if reason:
        return None, reason
    return text, "ok"


# ----------------------------------------------------------------- dedup
def exact_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


_MERSENNE = np.uint64((1 << 61) - 1)
_MAX32 = np.uint64((1 << 32) - 1)


class MinHasher:
    """Vectorised MinHash over word n-gram shingles (same scheme as datasketch.MinHash,
    but with crc32 shingle hashing so it is fast and deterministic across processes)."""

    def __init__(self, num_perm: int = 128, ngram: int = 5, seed: int = 1):
        rng = np.random.RandomState(seed)
        self.a = rng.randint(1, (1 << 32) - 1, size=num_perm, dtype=np.uint64)
        self.b = rng.randint(0, (1 << 32) - 1, size=num_perm, dtype=np.uint64)
        self.num_perm, self.ngram = num_perm, ngram

    def __call__(self, text: str) -> np.ndarray:
        w = text.split()
        n = self.ngram
        shingles = {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
        hv = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in shingles), dtype=np.uint64,
                         count=len(shingles))
        phv = ((hv[:, None] * self.a[None, :] + self.b[None, :]) % _MERSENNE) & _MAX32
        return phv.min(axis=0).astype(np.uint32)


class LSHIndex:
    """Banded LSH. With 128 permutations split into 16 bands x 8 rows, a pair with
    Jaccard similarity s collides with probability 1-(1-s^8)^16: 0.98 at s=0.8, 0.10 at s=0.5."""

    def __init__(self, num_perm: int = 128, bands: int = 16):
        assert num_perm % bands == 0
        self.bands, self.rows = bands, num_perm // bands
        self.tables = [dict() for _ in range(bands)]

    def _keys(self, sig):
        r = self.rows
        return [sig[i * r:(i + 1) * r].tobytes() for i in range(self.bands)]

    def query_insert(self, key, sig, sigs, threshold: float = 0.8, insert: bool = True):
        """Return the key of a near-duplicate already in the index (verified by estimated
        Jaccard >= threshold), or None; inserts `key` when no duplicate is found."""
        cands = set()
        keys = self._keys(sig)
        for t, k in zip(self.tables, keys):
            hit = t.get(k)
            if hit is not None:
                cands.update(hit)
        for c in cands:
            if np.mean(sigs[c] == sig) >= threshold:
                return c
        if insert:
            for t, k in zip(self.tables, keys):
                t.setdefault(k, []).append(key)
        return None
