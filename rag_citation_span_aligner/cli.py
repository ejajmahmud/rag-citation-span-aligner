"""CLI entrypoint for rag-citation-span-aligner."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import CitationAlignError, SourceChunk, align_citations


def _demo_payload() -> dict:
    return {
        "chunks": [
            {
                "chunk_id": "doc-1",
                "text": "The gateway enforces a strict 120 requests per minute rate limit for free tier keys.",
            },
            {
                "chunk_id": "doc-2",
                "text": "Refresh tokens rotate on every use and expire after 14 days of inactivity.",
            },
        ],
        "answer": (
            'Free tier keys allow "120 requests per minute" [cite:doc-1]. '
            'Refresh tokens rotate automatically every time they are used [cite:doc-2]. '
            'Admin keys bypass limits "unlimited burst mode" [cite:doc-1]. '
            'Missing ref [cite:doc-99].'
        ),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-citation-span-aligner",
        description="Align inline LLM [cite:id] claims to exact source character offsets.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in citation alignment demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with 'answer' and 'chunks'")
    parser.add_argument("--min-overlap", type=float, default=0.42, help="Fuzzy overlap threshold")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            raw = _demo_payload()
        elif args.input:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            parser.error("Provide --input <file.json> or --demo")

        chunks = [SourceChunk(**c) for c in raw["chunks"]]
        report = align_citations(raw["answer"], chunks, min_overlap=args.min_overlap)
        out = report.to_dict()
        if args.demo:
            out = {"demo": True, "report": out}
        print(json.dumps(out, indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, CitationAlignError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
