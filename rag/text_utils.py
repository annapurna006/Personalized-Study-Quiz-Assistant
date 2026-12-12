"""Small text helpers shared by retrieval, agents and verification."""
import re

STOPWORDS = set("""
a an the and or of to in on for with by from as at is are was were be been being this that these those it its
into than then there their they them which who whom what when where why how can could should would will may might
must do does did done has have had not no nor so such also about over under between within without each any all
some more most other another using used use based both either following statement best described describes correct
complete according answer work works explain describe define mean means tell give show example examples
""".split())

_SUFFIXES = ("ations", "ation", "ings", "ing", "ions", "ion", "ies", "ed", "es", "ly", "s")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def stem(word: str) -> str:
    if word.isdigit():
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[: -len(suf)]
            break
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]
    return word


def content_stems(text: str) -> set[str]:
    return {stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1 or t.isdigit()}


def coverage(statement: str, source: str) -> float:
    """Share of the statement's key terms (stemmed) that also occur in the source text."""
    a = content_stems(statement)
    if not a:
        return 0.0
    return len(a & content_stems(source)) / len(a)


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"(])', text) if s.strip()]


def extract_numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text)
