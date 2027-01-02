"""Load the labelled risk statements and split them by company. Plumbing only: no model code here."""
import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "risk_factors.csv"

LABELS = [
    "financial", "customer", "operational", "legal_regulatory", "promoter_related", "industry", "competition",
    "technology", "supply_chain",
]
# For the model used in the app only: rows without a label (about the shares, the offer or general disclaimers) get
# this label, so the live model can set them aside instead of forcing them into a business category. The scores in
# the dataset README are measured on the nine LABELS, without it.
GENERAL = "general"
LABELS_WITH_GENERAL = [*LABELS, GENERAL]


@dataclass(frozen=True)
class Example:
    id: str
    company: str
    text: str
    label: str
    checked_by_human: bool


def load_examples(path: Path = DATASET, include_general: bool = False) -> list[Example]:
    """Every row that has a label. Rows without one are about the shares or the offer, not a risk type.

    include_general: keep those rows too, labelled GENERAL.
    """
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if include_general or row["label"].strip()]
    for row in rows:
        row["label"] = row["label"].strip() or GENERAL
    if unknown := {row["label"] for row in rows} - set(LABELS_WITH_GENERAL if include_general else LABELS):
        raise ValueError(f"Labels that are not in the list: {sorted(unknown)}")
    return [
        Example(row["id"], row["company"], row["text"], row["label"], row["label_source"] == "human") for row in rows
    ]


def leave_one_company_out(examples: list[Example]) -> Iterator[tuple[str, list[Example], list[Example]]]:
    """Yield (held-out company, training examples, test examples), once for each company."""
    for company in sorted({e.company for e in examples}):
        train = [e for e in examples if e.company != company]
        test = [e for e in examples if e.company == company]
        yield company, train, test
