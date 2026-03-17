from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

from .io_utils import iter_pdf_members, read_cases_csv, write_output_csv
from .openai_pipeline import CaseExtractionPipeline, build_user_prompt
from .retriever import ExampleRetriever, format_examples
from .schema import CSV_HEADERS, CaseRecord


DEFAULT_CSV = Path("/Users/bhuvaneshperumal/Desktop/RA project/cases.csv")
DEFAULT_ZIP = Path("/Users/bhuvaneshperumal/Desktop/RA project/Files 1-200.ZIP")
DEFAULT_OUTPUT = Path("outputs/extracted_cases.csv")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract case rows from a ZIP of court-opinion PDFs.")
    parser.add_argument("--cases-csv", type=Path, default=DEFAULT_CSV, help="Reference CSV with the target schema.")
    parser.add_argument("--input-zip", type=Path, default=DEFAULT_ZIP, help="ZIP archive containing case PDFs.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT, help="Where to write extracted rows.")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5-mini"))
    parser.add_argument("--case-filter", default="", help="Only process PDFs whose filename contains this text.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of PDFs to process.")
    parser.add_argument("--dry-run", action="store_true", help="Print prompts without calling the API.")
    parser.add_argument(
        "--reasoning-effort",
        default="low",
        choices=["low", "medium", "high", "none"],
        help="Model reasoning effort. Use 'none' to omit the parameter.",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    rows = read_cases_csv(args.cases_csv)
    retriever = ExampleRetriever(rows)
    members = list(iter_pdf_members(args.input_zip, args.case_filter or None))
    if args.limit > 0:
        members = members[: args.limit]

    if not members:
        raise SystemExit("No matching PDFs were found in the ZIP archive.")

    if args.dry_run:
        _run_dry(members, retriever)
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Export it or add it to your environment before running.")

    pipeline = CaseExtractionPipeline(
        model=args.model,
        retriever=retriever,
        reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort,
    )

    records: List[CaseRecord] = []
    for index, member in enumerate(members, start=1):
        print(f"[{index}/{len(members)}] Extracting {member.file_name}")
        with member.as_tempfile() as pdf_path:
            result = pipeline.extract_case(pdf_path, member.file_name)
            records.append(result.record)

    write_output_csv(args.output_csv, records)
    print(f"Wrote {len(records)} extracted rows to {args.output_csv}")
    return 0


def _run_dry(members, retriever: ExampleRetriever) -> None:
    for member in members:
        examples = retriever.retrieve(
            query_text=member.file_name,
            top_k=3,
            exclude_case_name=member.case_name_hint,
        )
        prompt = build_user_prompt(
            file_name=member.file_name,
            examples_block=format_examples(examples),
            known_headers=CSV_HEADERS,
        )
        preview = {
            "file_name": member.file_name,
            "retrieved_examples": [example.row.get("Case Name", "") for example in examples],
            "prompt_preview": prompt,
        }
        print(json.dumps(preview, indent=2))


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
