from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import Any

from openpyxl import load_workbook

_DIGITS_RE = re.compile(r"\D")
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def normalize_indian_phone(raw_phone: str | None) -> str | None:
    """Normalize valid Indian mobile numbers to `+91XXXXXXXXXX`, else return None."""
    if not raw_phone:
        return None
    digits = _DIGITS_RE.sub("", str(raw_phone))
    if len(digits) == 12 and digits.startswith("91"):
        ten = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        ten = digits[1:]
    elif len(digits) == 10:
        ten = digits
    else:
        return None

    if ten[0] not in {"6", "7", "8", "9"}:
        return None
    return f"+91{ten}"


def mask_phone_number(phone: str | None) -> tuple[str, str]:
    """Return `(masked_phone, last4)` safe for tabular listings."""
    if not phone:
        return "Unavailable", ""
    digits = _DIGITS_RE.sub("", phone)
    if len(digits) < 4:
        return "****", digits
    last4 = digits[-4:]
    return f"+91-******{last4}", last4


@dataclass
class ParsedRow:
    row_number: int
    raw: dict[str, str]


def parse_uploaded_spreadsheet(filename: str, content: bytes) -> list[ParsedRow]:
    """Parse `.csv` or `.xlsx` uploads safely into uniform row mappings."""
    lower = (filename or "").lower().strip()
    if lower.endswith(".csv"):
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("CSV file must be UTF-8 encoded.") from exc
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")
        rows: list[ParsedRow] = []
        for idx, raw_row in enumerate(reader, start=2):
            cleaned = {
                str(k).strip(): ("" if v is None else str(v).strip())
                for k, v in raw_row.items()
                if k is not None
            }
            if any(cleaned.values()):
                rows.append(ParsedRow(row_number=idx, raw=cleaned))
        return rows

    if lower.endswith(".xlsx"):
        try:
            wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Unable to read XLSX workbook: {exc}") from exc

        try:
            ws = wb.active
            if ws is None:
                raise ValueError("XLSX workbook has no active worksheet.")
            iterator = ws.iter_rows(values_only=True)
            header_row = next(iterator, None)
            if not header_row:
                raise ValueError("XLSX worksheet has no header row.")
            headers = [str(cell or "").strip() for cell in header_row]
            if not any(headers):
                raise ValueError("XLSX header row is empty.")

            rows = []
            for idx, values in enumerate(iterator, start=2):
                cleaned: dict[str, str] = {}
                for col_idx, header in enumerate(headers):
                    if not header:
                        continue
                    cell_val = values[col_idx] if col_idx < len(values) else None
                    cleaned[header] = "" if cell_val is None else str(cell_val).strip()
                if any(cleaned.values()):
                    rows.append(ParsedRow(row_number=idx, raw=cleaned))
            return rows
        finally:
            wb.close()

    raise ValueError("Unsupported file extension. Only .csv and .xlsx files are accepted.")


def extract_spreadsheet_headers(rows: list[ParsedRow]) -> list[str]:
    headers: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.raw.keys():
            cleaned = str(key or "").strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                headers.append(cleaned)
    return headers


def auto_map_headers_to_schema(headers: list[str], schema: Any) -> dict[str, str]:
    """Suggest `{canonical_field_key: source_column_header}` mapping from spreadsheet headers."""
    normalized_lookup: dict[str, str] = {}
    for h in headers:
        norm_h = re.sub(r"[^a-z0-9]+", "_", h.strip().lower()).strip("_")
        if norm_h and norm_h not in normalized_lookup:
            normalized_lookup[norm_h] = h

    mapping: dict[str, str] = {}
    for field_def in schema.fields:
        candidates = [
            field_def.key,
            field_def.label,
            *field_def.aliases,
        ]
        # Extra spreadsheet convenience aliases
        if field_def.key == "program_name":
            candidates.extend(["course", "course_name"])
        elif field_def.key == "university_name":
            candidates.extend(["university"])
        elif field_def.key == "preferred_university":
            candidates.extend(["university", "university_name"])
        elif field_def.key == "specialization":
            candidates.extend(["diploma_specialization", "branch"])
        elif field_def.key == "documents_known":
            candidates.extend(["documents_status_known"])
        elif field_def.key == "assigned_mentor_name":
            candidates.extend(["mentor_name", "mentor"])

        for cand in candidates:
            norm_c = re.sub(r"[^a-z0-9]+", "_", str(cand).strip().lower()).strip("_")
            if norm_c in normalized_lookup:
                mapping[field_def.key] = normalized_lookup[norm_c]
                break
    return mapping


def validate_agent_spreadsheet_row(
    row: ParsedRow,
    *,
    schema: Any,
    column_map: dict[str, str],
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Map one CSV/XLSX row using `column_map` and validate strictly via `schema`."""
    from app.services.agent_schemas import validate_and_normalize_agent_data

    raw_mapped: dict[str, Any] = {}
    used_source_cols: set[str] = set()

    for field_def in schema.fields:
        src_col = column_map.get(field_def.key)
        if src_col and src_col in row.raw:
            raw_mapped[field_def.key] = row.raw[src_col]
            used_source_cols.add(src_col)
            continue
        # Fallback direct canonical or alias column lookup if explicit mapping not supplied
        if field_def.key in row.raw and row.raw[field_def.key] != "":
            raw_mapped[field_def.key] = row.raw[field_def.key]
            used_source_cols.add(field_def.key)
            continue
        for alias in field_def.aliases:
            if alias in row.raw and row.raw[alias] != "":
                raw_mapped[field_def.key] = row.raw[alias]
                used_source_cols.add(alias)
                break

    # Normalize email aliases and university/course convenience keys
    normalized, missing_required, errors = validate_and_normalize_agent_data(
        schema,
        raw_mapped,
        strict_required=True,
    )
    if errors:
        return None, missing_required, errors

    extra = {k: v for k, v in row.raw.items() if k not in used_source_cols and v != ""}
    if extra:
        normalized["_extra_columns"] = extra
    return normalized, [], []


def validate_student_row(
    row: ParsedRow,
    column_map: dict[str, str],
) -> tuple[dict[str, Any] | None, str | None]:
    """Map and validate one uploaded row into normalized student fields or error reason."""
    name_col = column_map.get("student_name", "student_name")
    phone_col = column_map.get("phone_number", "phone_number")
    email_col = column_map.get("email", "email")
    course_col = column_map.get("course", "course_name")
    univ_col = column_map.get("university", "university_name")
    qual_col = column_map.get("qualification", "qualification")

    student_name = (row.raw.get(name_col) or row.raw.get("full_name") or "").strip()
    raw_phone = (row.raw.get(phone_col) or row.raw.get("phone") or "").strip()
    email = (row.raw.get(email_col) or "").strip() or None
    course = (row.raw.get(course_col) or row.raw.get("program_name") or "").strip() or None
    university = (row.raw.get(univ_col) or "").strip() or None
    qualification = (row.raw.get(qual_col) or "").strip() or None

    if not student_name:
        return None, "Missing required student_name."
    normalized_phone = normalize_indian_phone(raw_phone)
    if not normalized_phone:
        return None, "Invalid or missing Indian mobile number."
    if email and not _EMAIL_RE.match(email):
        return None, "Invalid email address format."

    mapped_cols = {name_col, phone_col, email_col, course_col, univ_col, qual_col}
    extra = {k: v for k, v in row.raw.items() if k not in mapped_cols and v != ""}
    return {
        "student_name": student_name,
        "phone_number": normalized_phone,
        "email": email,
        "course": course,
        "university": university,
        "qualification": qualification,
        "additional_data": extra,
    }, None
