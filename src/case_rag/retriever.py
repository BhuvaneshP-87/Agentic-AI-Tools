from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


@dataclass(slots=True)
class RetrievedExample:
    score: float
    row: Dict[str, str]


class ExampleRetriever:
    def __init__(self, rows: Sequence[Dict[str, str]]) -> None:
        self.rows = list(rows)
        self.documents = [self._build_document(row) for row in self.rows]
        self.token_sets = [set(tokenize(doc)) for doc in self.documents]

    def retrieve(
        self,
        query_text: str,
        *,
        top_k: int = 3,
        exclude_case_name: str | None = None,
    ) -> List[RetrievedExample]:
        query_tokens = set(tokenize(query_text))
        if not query_tokens:
            return []

        exclude = (exclude_case_name or "").strip().lower()
        scored: List[RetrievedExample] = []
        for row, token_set in zip(self.rows, self.token_sets):
            case_name = (row.get("Case Name", "") or "").strip().lower()
            if "doclist" in case_name:
                continue
            if exclude and case_name == exclude:
                continue
            shared = query_tokens & token_set
            if not shared:
                continue
            score = len(shared) / math.sqrt(len(query_tokens) * max(len(token_set), 1))
            scored.append(RetrievedExample(score=score, row=row))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    @staticmethod
    def _build_document(row: Dict[str, str]) -> str:
        parts = [
            row.get("Case Name", ""),
            row.get("Citation", ""),
            row.get("Law_Citation", ""),
            row.get("Jurisdiction", ""),
            row.get("State", ""),
            row.get("Decision Summary", ""),
            row.get("Disposition_Text", ""),
            row.get("Plaintiff", ""),
            row.get("Defendant", ""),
        ]
        return " ".join(part for part in parts if part)


def format_examples(examples: Iterable[RetrievedExample]) -> str:
    chunks: List[str] = []
    for index, example in enumerate(examples, start=1):
        row = example.row
        chunks.append(
            "\n".join(
                [
                    f"Example {index} (similarity={example.score:.3f})",
                    f"Case Name: {row.get('Case Name', '')}",
                    f"Citation: {row.get('Citation', '')}",
                    f"Law_Category: {row.get('Law_Category', '')}",
                    f"Law_Citation: {row.get('Law_Citation', '')}",
                    f"Disposition_Category: {row.get('Disposition_Category', '')}",
                    f"Disposition_Text: {row.get('Disposition_Text', '')}",
                    f"Outcome_Code_3: {row.get('Outcome_Code_3', '')}",
                    f"Count Outcome: {row.get('Count Outcome', '')}",
                    f"Jurisdiction: {row.get('Jurisdiction', '')}",
                    f"Judge: {row.get('Judge', '')}",
                    f"Plaintiff: {row.get('Plaintiff', '')}",
                    f"Defendant: {row.get('Defendant', '')}",
                    f"Decision Summary: {row.get('Decision Summary', '')}",
                    f"Damages Awarded: {row.get('Damages Awarded', '')}",
                    f"State: {row.get('State', '')}",
                ]
            )
        )
    return "\n\n".join(chunks)
