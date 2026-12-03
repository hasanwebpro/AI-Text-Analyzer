"""The two word tables learned from the study texts, kept together because every scored passage needs both.

ML STEP: feature engineering.
SOLID: Single Responsibility (keeps the two learned word tables together).
"""

from __future__ import annotations

from dataclasses import dataclass

from app.features.word_evidence import WordEvidence
from app.features.word_model import WordModel


@dataclass(frozen=True)
class WordTables:
    """The two word tables learned from the study texts."""
    frequency: WordModel  # how common each word is overall -> the "word surprise" measurement
    evidence: WordEvidence  # which group uses each common word more -> the "word evidence" measurement
