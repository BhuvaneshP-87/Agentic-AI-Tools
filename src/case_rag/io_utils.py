from __future__ import annotations

import csv
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List

from .schema import CSV_HEADERS, CaseRecord


@dataclass(slots=True)
class ZipMember:
    archive_path: Path
    member_name: str

    @property
    def file_name(self) -> str:
        return Path(self.member_name).name

    @property
    def case_name_hint(self) -> str:
        return Path(self.member_name).stem

    @contextmanager
    def as_tempfile(self) -> Iterator[Path]:
        suffix = Path(self.member_name).suffix or ".bin"
        with zipfile.ZipFile(self.archive_path) as zf:
            with zf.open(self.member_name) as source:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                    handle.write(source.read())
                    temp_path = Path(handle.name)
        try:
            yield temp_path
        finally:
            temp_path.unlink(missing_ok=True)


def read_cases_csv(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [header for header in CSV_HEADERS if header not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Missing required columns in {csv_path}: {missing}")
        return [dict(row) for row in reader]


def iter_pdf_members(zip_path: Path, case_filter: str | None = None) -> Iterator[ZipMember]:
    filter_text = (case_filter or "").lower().strip()
    with zipfile.ZipFile(zip_path) as zf:
        for member_name in zf.namelist():
            if not member_name.lower().endswith(".pdf"):
                continue
            file_name = Path(member_name).name.lower()
            if "doclist" in file_name:
                continue
            if filter_text and filter_text not in file_name:
                continue
            yield ZipMember(archive_path=zip_path, member_name=member_name)


def write_output_csv(output_path: Path, records: Iterable[CaseRecord]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADERS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_ordered_dict())
