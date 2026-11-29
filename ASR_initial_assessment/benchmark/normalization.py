"""Symmetric zh_v1 scoring normalization (OpenCC t2s, 0.1.7 Python dictionaries)."""
import unicodedata
from functools import lru_cache

from opencc import OpenCC


NORMALIZATION_VERSION = "zh_v1"


@lru_cache(maxsize=1)
def _converter():
    return OpenCC("t2s")


def normalize(text):
    """Keep numeric spelling, decimal points and signs before decimal numerals."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = _converter().convert(unicodedata.normalize("NFKC", text).lower())
    text = "".join(text.split()).replace("−", "-")
    chars = []
    for index, char in enumerate(text):
        following = text[index + 1:index + 3]
        digit_follows = bool(following) and following[0].isdecimal()
        decimal_follows = following.startswith(".") and following[1:].isdecimal()
        if char == "-" and (digit_follows or decimal_follows):
            chars.append(char)
        elif char == "." and digit_follows:
            chars.append(char)
        elif not unicodedata.category(char).startswith("P"):
            chars.append(char)
    return "".join(chars)
