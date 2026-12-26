"""Unit tests for rag-citation-span-aligner."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rag_citation_span_aligner import CitationAlignError, SourceChunk, align_citations
from rag_citation_span_aligner.cli import main as cli_main


class TestRagCitationSpanAligner(unittest.TestCase):
    def test_exact_quote_returns_character_offsets(self) -> None:
        chunk = SourceChunk("s1", "Prefix text. Maximum payload size is 64 MB per upload. Suffix.")
        ans = 'The limit is "Maximum payload size is 64 MB" [cite:s1].'
        rep = align_citations(ans, [chunk])
        self.assertEqual(rep.total_citations, 1)
        a = rep.alignments[0]
        self.assertEqual(a.status, "exact")
        self.assertTrue(a.grounded)
        self.assertEqual(chunk.text[a.start_char:a.end_char], "Maximum payload size is 64 MB")

    def test_normalized_quote_handles_case_and_whitespace(self) -> None:
        chunk = SourceChunk("s1", "Cache   TTL   defaults to\n  300 seconds globally.")
        ans = 'Set to "cache ttl defaults to 300 seconds" [cite:s1].'
        rep = align_citations(ans, [chunk])
        self.assertEqual(rep.alignments[0].status, "normalized_exact")
        self.assertTrue(rep.alignments[0].grounded)

    def test_flags_fabricated_quote_and_out_of_range_id(self) -> None:
        chunk = SourceChunk("s1", "Only TLS 1.3 is permitted for external endpoints.")
        ans = 'Legacy mode "allows plain HTTP traffic" [cite:s1]. Also [cite:missing-9].'
        rep = align_citations(ans, [chunk])
        self.assertEqual(rep.flagged_count, 2)
        self.assertEqual(rep.alignments[0].status, "fabricated_quote")
        self.assertEqual(rep.alignments[1].status, "out_of_range_id")

    def test_fuzzy_alignment_and_low_overlap_detection(self) -> None:
        chunk = SourceChunk("s1", "Workers pull jobs from the Redis priority queue with exponential backoff.")
        ans_ok = "Jobs are fetched from the Redis priority queue using exponential backoff [cite:s1]."
        ans_bad = "Quantum neural compilers optimize Fortran loops automatically [cite:s1]."
        rep_ok = align_citations(ans_ok, [chunk], min_overlap=0.4)
        rep_bad = align_citations(ans_bad, [chunk], min_overlap=0.4)
        self.assertEqual(rep_ok.alignments[0].status, "fuzzy_aligned")
        self.assertEqual(rep_bad.alignments[0].status, "low_overlap")

    def test_rejects_duplicate_chunk_ids_or_invalid_threshold(self) -> None:
        with self.assertRaises(CitationAlignError):
            align_citations("hi", [SourceChunk("dup", "a"), SourceChunk("dup", "b")])
        with self.assertRaises(CitationAlignError):
            align_citations("hi", [], min_overlap=0.0)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["report"]["total_citations"], 4)
        self.assertEqual(data["report"]["grounded_count"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cite.json"
            p.write_text(
                json.dumps({
                    "chunks": [{"chunk_id": "k1", "text": "Port 8080 is open by default."}],
                    "answer": 'Uses "Port 8080 is open" [cite:k1].',
                }),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            out = json.loads(buf2.getvalue())
            self.assertEqual(out["grounded_precision"], 1.0)
