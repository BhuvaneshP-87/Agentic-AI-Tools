from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List


CSV_HEADERS: List[str] = [
    "Law_Category",
    "Law_Citation",
    "Disposition_Text",
    "Disposition_Category",
    "Outcome_Code_3",
    "Count Outcome",
    "Year",
    "Jurisdiction",
    "Case Name",
    "Case ID",
    "Judge",
    "Plaintiff",
    "Defendant",
    "Decision Summary",
    "Damages Awarded",
    "Citation",
    "State",
]


CASE_JSON_SCHEMA: Dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        header: {
            "type": "string",
            "description": f"CSV value for column {header}. Use an empty string when unknown.",
        }
        for header in CSV_HEADERS
    },
    "required": CSV_HEADERS,
}


@dataclass(slots=True)
class CaseRecord:
    values: Dict[str, str]

    def to_ordered_dict(self) -> OrderedDict[str, str]:
        ordered = OrderedDict()
        for header in CSV_HEADERS:
            ordered[header] = str(self.values.get(header, "") or "")
        return ordered

    @classmethod
    def from_payload(cls, payload: Dict[str, object]) -> "CaseRecord":
        normalized: Dict[str, str] = {}
        for header in CSV_HEADERS:
            value = payload.get(header, "")
            normalized[header] = "" if value is None else str(value)
        return cls(values=normalized)


def blank_record() -> CaseRecord:
    return CaseRecord({header: "" for header in CSV_HEADERS})


def coerce_rows(rows: Iterable[Dict[str, object]]) -> List[CaseRecord]:
    return [CaseRecord.from_payload(row) for row in rows]
