"""Urdu Unicode normalisation (own implementation, standard library only).

Decisions
  * Arabic yeh U+064A and alef maksura U+0649 -> Urdu yeh U+06CC.
    Arabic yeh-with-hamza-above U+0626 is left alone (it is a real Urdu letter).
  * Arabic kaf U+0643 -> Urdu kaf U+06A9.
  * Arabic heh U+0647 -> gol heh U+06C1. Gol heh U+06C1 and do-chashmi heh U+06BE
    are different letters and are kept apart. Heh-goal-with-hamza U+06C2 is
    decomposed-equivalent to U+06C1 U+0654 and is folded into the precomposed form.
  * Teh marbuta U+0629 -> Urdu teh marbuta goal U+06C3.
  * Arabic presentation forms (U+FB50-FDFF, U+FE70-FEFF) -> base letters via NFKC
    applied only to those characters (NFKC on the whole text would also rewrite
    ligatures and Urdu digits we want to control ourselves).
  * Precomposed letters: alef-madda, hamza combinations are put in NFC.
  * Tatweel U+0640 removed.
  * Invisible characters removed: ZWJ U+200D, ZWSP U+200B, LRM/RLM U+200E/F,
    ALM U+061C, bidi embeddings/isolates U+202A-202E, U+2066-2069, BOM U+FEFF,
    soft hyphen U+00AD.
  * ZWNJ U+200C is KEPT (collapsed to a single one): Urdu typists use it on
    purpose to stop a letter from joining the next one inside compounds
    (e.g. between the parts of a compound word). Removing it would merge the
    visual parts and change spelling; the pre-tokeniser keeps it inside words.
  * Digits: one convention, ASCII 0-9. Arabic-Indic U+0660-0669 and extended
    (Urdu/Persian) U+06F0-06F9 map to ASCII. Most of the web corpus already
    uses ASCII digits, and this lets numbers share tokens with code-mixed text.
  * Arabic punctuation is kept (، ؛ ؟ ۔) because it is meaningful in Urdu.
    Arabic full stop look-alike: ASCII '.' at the end of an Urdu sentence is
    left alone (it may be a decimal point).
  * Whitespace: NBSP/narrow NBSP/other Unicode spaces and tabs -> ' ';
    runs of spaces -> one space; spaces around newlines trimmed;
    \r\n and \r -> \n; 3+ newlines -> 2 newlines (paragraph break).
"""
import re
import unicodedata

_CHAR_MAP = {
    0x064A: "ی",  # Arabic yeh -> Urdu yeh
    0x0649: "ی",  # alef maksura -> Urdu yeh
    0x0643: "ک",  # Arabic kaf -> keheh (Urdu kaf)
    0x0647: "ہ",  # Arabic heh -> heh goal
    0x0629: "ۃ",  # teh marbuta -> teh marbuta goal
    0x06D5: "ہ",  # Arabic ae -> heh goal (common mis-typing)
    0x0640: None,      # tatweel
    0x200B: None, 0x200D: None, 0x200E: None, 0x200F: None, 0x061C: None,
    0x202A: None, 0x202B: None, 0x202C: None, 0x202D: None, 0x202E: None,
    0x2066: None, 0x2067: None, 0x2068: None, 0x2069: None,
    0xFEFF: None, 0x00AD: None,
    0x00A0: " ", 0x202F: " ", 0x2007: " ", 0x2009: " ", 0x200A: " ",
    0x2002: " ", 0x2003: " ", 0x3000: " ", 0x0009: " ",
    0x2028: "\n", 0x2029: "\n",
}
for _i in range(10):
    _CHAR_MAP[0x0660 + _i] = str(_i)
    _CHAR_MAP[0x06F0 + _i] = str(_i)

_PRESENTATION = re.compile("[ﭐ-﷿ﹰ-﻿]")
_SPACES = re.compile(r"[ \f\v]+")
_SPACE_NL = re.compile(r" *\n *")
_MANY_NL = re.compile(r"\n{3,}")
_MANY_ZWNJ = re.compile("‌+")


def _presentation_to_base(m):
    return unicodedata.normalize("NFKC", m.group(0))


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _PRESENTATION.sub(_presentation_to_base, text)
    text = text.translate(_CHAR_MAP)
    text = unicodedata.normalize("NFC", text)
    # NFC composes U+06C1 U+0654 -> U+06C2; fold back to heh goal + hamza form used in Urdu text
    text = text.replace("ۂ", "ۂ")
    text = _MANY_ZWNJ.sub("‌", text)
    text = _SPACES.sub(" ", text)
    text = _SPACE_NL.sub("\n", text)
    text = _MANY_NL.sub("\n\n", text)
    return text.strip()


if __name__ == "__main__":
    tests = {
        "Arabic yeh": ("علي", "علی"),
        "Arabic kaf": ("كتاب", "کتاب"),
        "Arabic heh": ("الله", "اللہ"),
        "tatweel": ("پاکســتان", "پاکستان"),
        "digits": ("۱۲۳ ١٢٣", "123 123"),
        "spaces": ("a   b \n\n\n\nc", "a b\n\nc"),
        "invisible": ("﻿اردو‍‏", "اردو"),
        "zwnj kept": ("نیم‌‌شب", "نیم‌شب"),
        "do-chashmi kept": ("بھائی", "بھائی"),
    }
    for name, (src, want) in tests.items():
        got = normalize(src)
        print(("OK  " if got == want else "FAIL"), name, repr(got))
