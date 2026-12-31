"""Add the numbered risk factors of one RHP to ml_training/datasets/risk_factors.csv, unlabelled.

Run from the repo root:
    backend\\.venv\\Scripts\\python ml_training\\scripts\\extract_risk_factors.py "documents\\raw\\X_RHP.pdf" --company "X"

A risk starts at a bold line carrying the next number in sequence ("14. We may not ..."). Its text is the heading
plus the first paragraph. Re-running is safe: rows already in the file keep their label, source and notes.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import fitz

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "risk_factors.csv"
FIELDS = ["id", "company", "document", "page", "heading", "text", "label", "label_source", "labeler_notes"]
LABEL_FIELDS = ["label", "label_source", "labeler_notes"]
BOLD = 16  # PyMuPDF span flag
HEADER_FOOTER = 50  # points at the top and bottom of a page where a bare number is a page number, not text
PARAGRAPH_GAP = 1.6  # a step larger than this many font sizes starts a new paragraph
_BARE_NUMBER = re.compile(r"^\d{1,3}\.$")
_NUMBERED = re.compile(r"^(\d{1,3})\.(?!\d)\s*(.+)$")  # not "17.51%"
_END = re.compile(r"(?m)^\s*(SECTION\s+[IVX]+\b.*INTRODUCTION|THE (ISSUE|OFFER))\s*$")


def read_lines(pdf: fitz.Document, first_page: int, last_page: int) -> list[dict]:
    lines = []
    for index in range(first_page, last_page + 1):
        page = pdf[index]
        found = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                y = line["bbox"][1]
                text = " ".join("".join(s["text"] for s in line["spans"]).split())
                in_margin = y <= HEADER_FOOTER or y >= page.rect.height - HEADER_FOOTER
                if spans and not (in_margin and text.isdigit()):
                    found.append(
                        {
                            "page": index,
                            "y": y,
                            "x": line["bbox"][0],
                            "size": round(spans[0]["size"], 1),
                            # Mostly bold: a heading may hold one character, such as ₹, in a regular font.
                            "bold": _bold_share(spans) >= 0.8,
                            "text": text,
                        }
                    )
        found.sort(key=lambda item: (round(item["y"]), item["x"]))
        for item in found:
            # Some filings place the number "14." in its own text box beside the heading: join the two.
            alone = lines and lines[-1]["page"] == index and _BARE_NUMBER.match(lines[-1]["text"])
            if alone and abs(lines[-1]["y"] - item["y"]) < 3:
                item["text"] = f"{lines[-1]['text']} {item['text']}"
                lines[-1] = item
            else:
                lines.append(item)
    return lines


def _bold_share(spans: list[dict]) -> float:
    total = sum(len(s["text"].strip()) for s in spans)
    return sum(len(s["text"].strip()) for s in spans if s["flags"] & BOLD) / total if total else 0.0


def printed_page_number(page: fitz.Page) -> str:
    footer = fitz.Rect(0, page.rect.height - HEADER_FOOTER, page.rect.width, page.rect.height)
    numbers = re.findall(r"(?m)^\s*(\d+)\s*$", page.get_text(clip=footer, sort=True))
    return numbers[-1] if numbers else ""


def find_section(pdf: fitz.Document) -> tuple[int, int]:
    """First and last page of the Risk Factors section, from where risk 1 and the next section start."""
    start = None
    for index in range(1, len(pdf)):
        # The title can be on the page before risk 1, above an introduction.
        titled = re.search(r"RISK FACTORS", pdf[index - 1].get_text() + pdf[index].get_text())
        if titled and any(line["bold"] and line["text"].startswith("1.") for line in read_lines(pdf, index, index)):
            start = index
            break
    if start is None:
        sys.exit("Could not find the first risk factor; pass --first-page and --last-page")
    end = next((i for i in range(start + 1, len(pdf)) if _END.search(pdf[i].get_text())), None)
    return start, end if end is not None else min(start + 80, len(pdf) - 1)


def _first_paragraph(lines: list[dict], i: int, size: float) -> tuple[list[str], int]:
    body = []
    while i < len(lines) and not lines[i]["bold"] and lines[i]["size"] == size:
        if body:
            same_page = lines[i]["page"] == lines[i - 1]["page"]
            if same_page and lines[i]["y"] - lines[i - 1]["y"] > PARAGRAPH_GAP * size:
                break
            if not same_page and body[-1].endswith((".", ":")):
                break
        body.append(lines[i]["text"])
        i += 1
    return body, i


def extract(lines: list[dict]) -> list[dict]:
    def starts(line: dict, number: int) -> re.Match | None:
        # Requiring the exact next number keeps a wrapped heading line such as "73.20%, 80.93%" from matching.
        match = _NUMBERED.match(line["text"]) if line["bold"] else None
        return match if match and int(match[1]) == number else None

    risks = []
    i = 0
    while i < len(lines):
        match = starts(lines[i], len(risks) + 1)
        if not match:
            i += 1
            continue
        start, size = lines[i], lines[i]["size"]
        heading = [match[2]]
        i += 1
        while i < len(lines) and lines[i]["bold"] and lines[i]["size"] == size and not starts(lines[i], len(risks) + 2):
            heading.append(lines[i]["text"])
            i += 1
        # Sometimes the last line of a heading is not bold. An unfinished heading runs to the end of its paragraph.
        while (
            not re.search(r"[.”]$", heading[-1])
            and i < len(lines)
            and lines[i]["page"] == lines[i - 1]["page"]
            and lines[i]["size"] == size
            and 0 < lines[i]["y"] - lines[i - 1]["y"] <= PARAGRAPH_GAP * size
        ):
            heading.append(lines[i]["text"])
            i += 1
        body, i = _first_paragraph(lines, i, size)
        risks.append({"number": len(risks) + 1, "page": start["page"], "heading": " ".join(heading), "body": " ".join(body)})
    return risks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--company", required=True)
    parser.add_argument("--first-page", type=int, help="1-based PDF page where risk 1 starts, if it is not found")
    parser.add_argument("--last-page", type=int)
    args = parser.parse_args()

    with fitz.open(args.pdf) as pdf:
        first, last = find_section(pdf) if args.first_page is None else (args.first_page - 1, args.last_page - 1)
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
