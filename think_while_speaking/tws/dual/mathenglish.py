"""A formula's internal (Chinese) words in English, for ``mathspeech.speak_latex``.

``mathspeech`` always works a formula out in its Chinese words, whose order and characters
its structural checks rely on; for English it only puts fractions ("{num}分之{den}") and
powers ("的次方{exp}", a compound exponent in brackets) in English order. This pass then
turns the words into English, longest first: no other Chinese reaches it, because a formula
with Chinese inside is read in Chinese.
"""

from __future__ import annotations

import re

ENGLISH = {"小于等于": "is less than or equal to", "大于等于": "is greater than or equal to", "不等于": "does not equal",
           "约等于": "is approximately", "等于": "equals", "小于": "is less than", "大于": "is greater than",
           "正负": "plus or minus", "无穷大": "infinity", "除以": "divided by", "乘": "times", "加": "plus", "减": "minus",
           "正": "positive", "负": "negative", "分之": "over", "的平方": "squared", "的立方": "cubed",
           "的次方": "to the power of", "摄氏度": "degrees Celsius", "度": "degrees", "又": "and",
           "根号": "square root of", "π": "pi"}
WORD = re.compile("|".join(map(re.escape, sorted(ENGLISH, key=len, reverse=True))))
LOG = re.compile(r"(?<!除)以(.*?)为底的对数")  # \log_2: "log base 2" (not the 以 of 除以)
ROOT = re.compile(r"([A-Za-z0-9.π]*)次根号")  # \sqrt[3]: "cube root of", \sqrt[n]: "nth root of"


def ordinal(index: str) -> str:
    """A root's index in English: cube, 4th, 21st, nth."""
    if index == "3":
        return "cube"
    if not index.isdigit():
        return index + "th"
    return index + ("th" if index[-2:-1] == "1" else {"1": "st", "2": "nd", "3": "rd"}.get(index[-1], "th"))


def english(said: str) -> str:
    s = LOG.sub(r" log base \1 ", said)
    s = ROOT.sub(lambda m: f" {ordinal(m.group(1))} root of ", s)
    s = WORD.sub(lambda m: f" {ENGLISH[m.group()]} ", s).replace("（", "(").replace("）", ")")
    s = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", s))
    return re.sub(r"\s+", " ", s).strip()
