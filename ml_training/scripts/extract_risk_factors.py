"""Add the numbered risk factors of one RHP to ml_training/datasets/risk_factors.csv, unlabelled.

Run from the repo root:
    backend\\.venv\\Scripts\\python ml_training\\scripts\\extract_risk_factors.py "documents\\raw\\X_RHP.pdf" --company "X"

How risks are found: backend/app/risks/parser.py. Re-running is safe: rows already in the file keep their label, source and notes.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import fitz

# The parsing code lives in the backend, which runs it on every uploaded RHP: one copy for both.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from app.risks.parser import extract, find_section, read_lines  # noqa: E402

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "risk_factors.csv"
FIELDS = ["id", "company", "document", "page", "heading", "text", "label", "label_source", "labeler_notes"]
LABEL_FIELDS = ["label", "label_source", "labeler_notes"]
HEADER_FOOTER = 50  # points at the bottom of a page searched for the printed page number


def printed_page_number(page: fitz.Page) -> str:
    footer = fitz.Rect(0, page.rect.height - HEADER_FOOTER, page.rect.width, page.rect.height)
    numbers = re.findall(r"(?m)^\s*(\d+)\s*$", page.get_text(clip=footer, sort=True))
    return numbers[-1] if numbers else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--company", required=True)
    parser.add_argument("--first-page", type=int, help="1-based PDF page where risk 1 starts, if it is not found")
    parser.add_argument("--last-page", type=int)
    args = parser.parse_args()

    with fitz.open(args.pdf) as pdf:
        section = find_section(pdf) if args.first_page is None else (args.first_page - 1, args.last_page - 1)
        if section is None:
            sys.exit("Could not find the first risk factor; pass --first-page and --last-page")
        first, last = section
        risks = extract(read_lines(pdf, first, last))
        printed = {page: printed_page_number(pdf[page]) for page in {r["page"] for r in risks}}

    existing = {}
    if DATASET.exists():
        with DATASET.open(encoding="utf-8-sig", newline="") as file:
            existing = {row["id"]: row for row in csv.DictReader(file)}
    slug = re.sub(r"[^a-z0-9]+", "-", args.company.lower()).strip("-")
    for risk in risks:
        row_id = f"{slug}-{risk['number']}"
        old = existing.get(row_id, {})
        existing[row_id] = {
            "id": row_id,
            "company": args.company,
            "document": args.pdf.name,
            "page": printed[risk["page"]],
            "heading": risk["heading"],
            "text": f"{risk['heading']} {risk['body']}".strip(),
            **{field: old.get(field, "") for field in LABEL_FIELDS},
        }
    # utf-8-sig so that Excel shows the rupee sign correctly
    with DATASET.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(existing.values())
    print(f"{len(risks)} risks found on PDF pages {first + 1}-{last + 1}; {len(existing)} rows in {DATASET.name}")


if __name__ == "__main__":
    main()
