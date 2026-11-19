"""The two word tables learned from the study texts, kept together because every scored passage needs both."""

from __future__ import annotations

from dataclasses import dataclass

from app.stats.word_evidence import WordEvidence
from app.stats.word_model import WordModel


@dataclass(frozen=True)
class WordTables:
    frequency: WordModel  # how common each word is overall -> the "word surprise" measurement
    evidence: WordEvidence  # which group uses each common word more -> the "word evidence" measurement
