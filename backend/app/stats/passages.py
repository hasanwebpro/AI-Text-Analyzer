"""Passages: the fixed-size unit the model scores.

The two groups in the dataset differ hugely in length, so scoring whole texts lets length leak into the
score. Cutting every text into passages of about the same size removes that. Passages follow sentence
boundaries so the sentence-based features stay meaningful.
"""

from __future__ import annotations

from app.stats.text_features import sentence_spans, tokenize_words

DEFAULT_PASSAGE_WORDS = 40

__all__ = ["DEFAULT_PASSAGE_WORDS", "sentence_spans", "split_into_passages"]


def split_into_passages(text: str, target_words: int = DEFAULT_PASSAGE_WORDS) -> list[tuple[int, int]]:
    """(start, end) offsets of passages made of whole sentences.

    Sentences are added until a passage has at least ``target_words`` words. A shorter leftover is merged into
    the previous passage, so every passage has at least ``target_words`` words unless the whole text is shorter.
    """
    sentences = [(a, b, len(tokenize_words(text[a:b]))) for a, b in sentence_spans(text)]
    if not sentences:
        return []

    passages: list[list[int]] = []  # [start, end]
    start, words = sentences[0][0], 0
    for _, b, n in sentences:
        words += n
        if words >= target_words:
            passages.append([start, b])
            start, words = b, 0
    leftover = [(a, b) for a, b, _ in sentences if a >= start]
    if leftover:
        if passages and words < target_words:
            passages[-1][1] = leftover[-1][1]
        else:
            passages.append([leftover[0][0], leftover[-1][1]])
    return [(a, b) for a, b in passages] or [(sentences[0][0], sentences[-1][1])]
