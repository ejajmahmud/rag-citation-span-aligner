"""Exact and fuzzy character-span citation alignment for RAG answers."""
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Tuple


_CITE_RE = re.compile(r"\[cite:([A-Za-z0-9_.-]+)\]")
_QUOTE_RE = re.compile(r'"([^"]{4,300})"')
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "that", "the", "they", "this", "to",
}


class CitationAlignError(ValueError):
    """Raised when source chunks or alignment parameters are invalid."""


@dataclass(frozen=True)
class SourceChunk:
    """Retrieved source chunk indexed by unique chunk_id."""

    chunk_id: str
    text: str

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise CitationAlignError("SourceChunk.chunk_id cannot be empty")
        if not self.text:
            raise CitationAlignError(f"SourceChunk '{self.chunk_id}' text cannot be empty")


@dataclass(frozen=True)
class AlignedCitation:
    """Alignment result for a single inline [cite:id] reference."""

    cite_id: str
    claim_text: str
    quoted_text: str
    status: str  # "exact" | "normalized_exact" | "fuzzy_aligned" | "low_overlap" | "fabricated_quote" | "out_of_range_id"
    grounded: bool
    start_char: Optional[int]
    end_char: Optional[int]
    matched_span: str
    overlap_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cite_id": self.cite_id,
            "claim_text": self.claim_text,
            "quoted_text": self.quoted_text,
            "status": self.status,
            "grounded": self.grounded,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "matched_span": self.matched_span,
            "overlap_score": round(self.overlap_score, 4),
        }


@dataclass(frozen=True)
class AlignmentReport:
    """Summary of all citation alignments and flagged hallucinations."""

    total_citations: int
    grounded_count: int
    flagged_count: int
    grounded_precision: float
    alignments: Tuple[AlignedCitation, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_citations": self.total_citations,
            "grounded_count": self.grounded_count,
            "flagged_count": self.flagged_count,
            "grounded_precision": round(self.grounded_precision, 4),
            "alignments": [a.to_dict() for a in self.alignments],
        }


def _normalize_with_index_map(text: str) -> Tuple[str, List[int]]:
    """Collapse whitespace & lowercase while recording each char's original index."""
    norm_chars: List[str] = []
    index_map: List[int] = []
    prev_space = True
    for idx, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                index_map.append(idx)
                prev_space = True
        else:
            norm_chars.append(ch.lower())
            index_map.append(idx)
            prev_space = False
    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        index_map.pop()
    return "".join(norm_chars), index_map


def _find_normalized_span(needle: str, haystack: str) -> Optional[Tuple[int, int]]:
    norm_hay, idx_map = _normalize_with_index_map(haystack)
    norm_ndl, _ = _normalize_with_index_map(needle)
    if not norm_ndl or not norm_hay:
        return None
    pos = norm_hay.find(norm_ndl)
    if pos == -1:
        return None
    orig_start = idx_map[pos]
    orig_end = idx_map[pos + len(norm_ndl) - 1] + 1
    return orig_start, orig_end


def _stem_token(tok: str) -> str:
    for suffix in ("ingly", "ally", "edly", "ing", "ed", "es", "s"):
        if len(tok) > len(suffix) + 2 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    return tok


def _best_fuzzy_window(query: str, source: str) -> Tuple[Optional[int], Optional[int], float]:
    raw_q = _TOKEN_RE.findall(query.lower())
    q_tokens = [_stem_token(t) for t in raw_q if t not in _STOPWORDS] or [_stem_token(t) for t in raw_q]
    if not q_tokens:
        return None, None, 0.0
    q_set = set(q_tokens)

    raw_spans = [(_stem_token(m.group(0).lower()), m.start(), m.end()) for m in _TOKEN_RE.finditer(source)]
    raw_tokens = [(m.group(0).lower(), m.start(), m.end()) for m in _TOKEN_RE.finditer(source)]
    word_spans = [s for s, raw in zip(raw_spans, raw_tokens) if raw[0] not in _STOPWORDS] or raw_spans
    if not word_spans:
        return None, None, 0.0

    win_size = min(len(word_spans), max(len(q_tokens), 4))
    best_score = 0.0
    best_range: Tuple[Optional[int], Optional[int]] = (None, None)

    for start_idx in range(0, len(word_spans) - win_size + 1):
        window = word_spans[start_idx:start_idx + win_size]
        w_tokens = [w[0] for w in window]
        w_set = set(w_tokens)
        inter = len(q_set & w_set)
        union = len(q_set | w_set)
        jac = inter / union if union else 0.0
        recall = inter / len(q_set) if q_set else 0.0
        seq = SequenceMatcher(None, " ".join(q_tokens), " ".join(w_tokens)).ratio()
        score = 0.45 * jac + 0.30 * recall + 0.25 * seq
        if score > best_score:
            best_score = score
            best_range = (window[0][1], window[-1][2])

    return best_range[0], best_range[1], best_score


def _extract_claim_context(answer: str, match_start: int) -> Tuple[str, str]:
    prefix = answer[:match_start]
    # Trim back to previous citation or sentence boundary
    prev_end = max(prefix.rfind("]"), prefix.rfind("."), prefix.rfind("\n"))
    claim = prefix[prev_end + 1:].strip() if prev_end != -1 else prefix.strip()
    quotes = _QUOTE_RE.findall(claim)
    quoted = quotes[-1] if quotes else ""
    return claim, quoted


def align_citations(
    answer_text: str,
    chunks: Iterable[Any],
    min_overlap: float = 0.42,
) -> AlignmentReport:
    """Align inline `[cite:id]` spans in `answer_text` to character offsets in `chunks`."""
    if not isinstance(answer_text, str):
        raise CitationAlignError("answer_text must be a string")
    if not 0.0 < min_overlap <= 1.0:
        raise CitationAlignError("min_overlap must be in (0.0, 1.0]")

    chunk_map: Dict[str, SourceChunk] = {}
    for idx, item in enumerate(chunks):
        ch = item if isinstance(item, SourceChunk) else SourceChunk(**item)
        if ch.chunk_id in chunk_map:
            raise CitationAlignError(f"Duplicate chunk_id '{ch.chunk_id}' at index {idx}")
        chunk_map[ch.chunk_id] = ch

    alignments: List[AlignedCitation] = []
    for m in _CITE_RE.finditer(answer_text):
        cite_id = m.group(1)
        claim_text, quoted_text = _extract_claim_context(answer_text, m.start())

        if cite_id not in chunk_map:
            alignments.append(
                AlignedCitation(
                    cite_id=cite_id,
                    claim_text=claim_text,
                    quoted_text=quoted_text,
                    status="out_of_range_id",
                    grounded=False,
                    start_char=None,
                    end_char=None,
                    matched_span="",
                    overlap_score=0.0,
                )
            )
            continue

        src = chunk_map[cite_id].text

        if quoted_text:
            exact_idx = src.find(quoted_text)
            if exact_idx != -1:
                end_idx = exact_idx + len(quoted_text)
                alignments.append(
                    AlignedCitation(
                        cite_id=cite_id,
                        claim_text=claim_text,
                        quoted_text=quoted_text,
                        status="exact",
                        grounded=True,
                        start_char=exact_idx,
                        end_char=end_idx,
                        matched_span=src[exact_idx:end_idx],
                        overlap_score=1.0,
                    )
                )
                continue

            norm_span = _find_normalized_span(quoted_text, src)
            if norm_span is not None:
                s_idx, e_idx = norm_span
                alignments.append(
                    AlignedCitation(
                        cite_id=cite_id,
                        claim_text=claim_text,
                        quoted_text=quoted_text,
                        status="normalized_exact",
                        grounded=True,
                        start_char=s_idx,
                        end_char=e_idx,
                        matched_span=src[s_idx:e_idx],
                        overlap_score=0.96,
                    )
                )
                continue

            s_idx, e_idx, score = _best_fuzzy_window(quoted_text, src)
            alignments.append(
                AlignedCitation(
                    cite_id=cite_id,
                    claim_text=claim_text,
                    quoted_text=quoted_text,
                    status="fabricated_quote",
                    grounded=False,
                    start_char=s_idx,
                    end_char=e_idx,
                    matched_span=src[s_idx:e_idx] if s_idx is not None and e_idx is not None else "",
                    overlap_score=score,
                )
            )
            continue

        # Unquoted paraphrase claim alignment
        query = claim_text or answer_text[max(0, m.start() - 120):m.start()]
        s_idx, e_idx, score = _best_fuzzy_window(query, src)
        grounded = score >= min_overlap
        alignments.append(
            AlignedCitation(
                cite_id=cite_id,
                claim_text=claim_text,
                quoted_text="",
                status="fuzzy_aligned" if grounded else "low_overlap",
                grounded=grounded,
                start_char=s_idx,
                end_char=e_idx,
                matched_span=src[s_idx:e_idx] if s_idx is not None and e_idx is not None else "",
                overlap_score=score,
            )
        )

    total = len(alignments)
    grounded_cnt = sum(1 for a in alignments if a.grounded)
    precision = (grounded_cnt / total) if total > 0 else 1.0
    return AlignmentReport(
        total_citations=total,
        grounded_count=grounded_cnt,
        flagged_count=total - grounded_cnt,
        grounded_precision=precision,
        alignments=tuple(alignments),
    )
