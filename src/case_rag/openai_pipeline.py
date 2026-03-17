from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List

if TYPE_CHECKING:
    from openai import OpenAI

from .retriever import ExampleRetriever, format_examples
from .schema import CASE_JSON_SCHEMA, CSV_HEADERS, CaseRecord


SYSTEM_PROMPT = """You extract a single case record from one court-opinion PDF.

Use the PDF as the primary source of truth.
Use the retrieved CSV examples only as pattern guidance for how values are formatted.

Rules:
- Return exactly one JSON object matching the provided schema.
- Every field must be present.
- Use empty strings when the document does not support a value.
- Keep strings short and literal when possible; do not add commentary.
- Preserve dollar signs, commas, case captions, and citations as they appear.
- `Case Name` should include the caption and citation when the document title does.
- `Citation` should be the short legal citation string.
- `Year` should be a 4-digit year string.
- `Count Outcome` should usually mirror the encoded outcome count from the dataset style; use an empty string if uncertain.
- `Outcome_Code_3` must be one of "", "0", "1", or "2".
- `Disposition_Category` must be one of "Affirmed", "Dismissed", "Partial", "Remanded", "Reversed", "Unknown", or "Vacated".
- `Law_Category` should follow the dataset labels when possible:
  Antitrust & Competition, Bankruptcy, Civil Rights & Constitutional, Common Law (Contract/Tort),
  Consumer Protection, Employment & Labor, Immigration, Intellectual Property, Other, Securities, Tax, Unknown.
- `Decision Summary` should be a concise extraction-oriented summary, not a full opinion summary.
"""


def build_user_prompt(
    *,
    file_name: str,
    examples_block: str,
    known_headers: Iterable[str],
) -> str:
    return f"""Target PDF file: {file_name}

Extract the following CSV columns:
{", ".join(known_headers)}

Retrieved examples from the existing dataset:
{examples_block or "No similar examples were retrieved."}

Work from the PDF and produce one JSON object only.
"""


@dataclass(slots=True)
class ExtractionResult:
    record: CaseRecord
    raw_response: str


class CaseExtractionPipeline:
    def __init__(
        self,
        *,
        model: str,
        retriever: ExampleRetriever,
        api_key: str | None = None,
        reasoning_effort: str | None = "low",
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.retriever = retriever
        self.reasoning_effort = reasoning_effort
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def extract_case(self, pdf_path: Path, file_name: str) -> ExtractionResult:
        examples = self.retriever.retrieve(
            query_text=file_name,
            top_k=3,
            exclude_case_name=Path(file_name).stem,
        )
        user_prompt = build_user_prompt(
            file_name=file_name,
            examples_block=format_examples(examples),
            known_headers=CSV_HEADERS,
        )

        vector_store = self.client.vector_stores.create(name=f"case-extraction::{Path(file_name).stem[:48]}")
        try:
            with pdf_path.open("rb") as handle:
                self.client.vector_stores.files.upload_and_poll(
                    vector_store_id=vector_store.id,
                    file=handle,
                )

            request: Dict[str, object] = {
                "model": self.model,
                "input": [
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": user_prompt}],
                    },
                ],
                "tools": [
                    {
                        "type": "file_search",
                        "vector_store_ids": [vector_store.id],
                    }
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "case_record",
                        "schema": CASE_JSON_SCHEMA,
                        "strict": True,
                    }
                },
            }
            if self.reasoning_effort:
                request["reasoning"] = {"effort": self.reasoning_effort}

            response = self.client.responses.create(**request)
            raw_response = getattr(response, "output_text", "") or self._coerce_response_text(response)
            payload = json.loads(raw_response)
            return ExtractionResult(record=CaseRecord.from_payload(payload), raw_response=raw_response)
        finally:
            self.client.vector_stores.delete(vector_store.id)

    @staticmethod
    def _coerce_response_text(response: object) -> str:
        output = getattr(response, "output", None)
        if not output:
            raise ValueError("The model response did not include output text.")

        text_parts: List[str] = []
        for item in output:
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", "") == "output_text":
                    text_parts.append(getattr(content, "text", ""))
        text = "".join(text_parts).strip()
        if not text:
            raise ValueError("Unable to reconstruct JSON text from the model response.")
        return text
