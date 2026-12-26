"""Align inline LLM [cite:id] claims and quotes back to exact source character offsets."""
from .core import (
    AlignedCitation,
    AlignmentReport,
    CitationAlignError,
    SourceChunk,
    align_citations,
)

__version__ = "0.1.0"
__all__ = [
    "AlignedCitation",
    "AlignmentReport",
    "CitationAlignError",
    "SourceChunk",
    "align_citations",
]
