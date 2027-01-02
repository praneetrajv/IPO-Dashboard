"""One feature vector per company and full financial year, read from the backend database.

The ratios come from the backend's own calculator (backend/app/financial/calculator.py), so the detector sees the same
numbers the dashboard shows. Only full years (12 months) are used: an interim quarter is never compared with a year.
A year needs the year before it for growth, so an RHP with three years gives two rows.

Run from the repo root (the database must be running):
    backend/.venv/Scripts/python ml_training/anomaly_detector/features.py
It writes ml_training/datasets/financial_features.csv (git-ignored, like every dataset).
"""
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUTPUT = REPO / "ml_training" / "datasets" / "financial_features.csv"


def _signed_log(x: float) -> float:
    """Keeps the sign, squeezes long tails: 300% growth or 190x interest cover no longer dwarf everything else."""
    return math.copysign(math.log1p(abs(x)), x)


# name -> (what it measures, transform). The spec (section 8.2) lists these; the gaps replace "X growth" by
# "X growth minus revenue growth", because receivables growing with revenue is normal and growing faster is not.
FEATURES: dict[str, tuple[str, object]] = {
    "revenue_growth": ("Revenue growth, %", _signed_log),
    "pat_growth": ("PAT growth, %", _signed_log),
    "ebitda_margin": ("EBITDA / revenue, %", None),
    "net_profit_margin": ("PAT / revenue, %", None),
    "operating_cash_margin": ("Cash flow from operations / revenue, %", None),
    "debt_to_equity": ("Borrowings / equity, times", _signed_log),
    "receivable_days": ("Trade receivables / revenue x 365", _signed_log),
    "receivables_gap": ("Receivables growth - revenue growth, points", _signed_log),
    "inventory_gap": ("Inventory growth - revenue growth, points", _signed_log),
    "interest_coverage": ("EBIT / finance costs, times", _signed_log),
}
# Companies whose statements are not comparable with the rest, and why. Found by reading the feature table.
EXCLUDED = {
    "Social_Worth_Technologies": "a lender: loans it pays out count as operating cash outflow, so its cash flow and "
    "receivables mean something else than for a manufacturer",
}
MIN_PRESENT = 0.6  # a row with fewer than 60% of the features is dropped: it would be mostly filled-in medians


@dataclass
class CompanyYear:
    document_id: int
    company: str
    period: str
    raw: dict[str, float | None] = field(default_factory=dict)  # before the transform, for explanations

    @property
    def present(self) -> float:
        return sum(v is not None for v in self.raw.values()) / len(FEATURES)


def _ratio_values(db, document_id: int):
    sys.path.insert(0, str(REPO / "backend"))
    from app.financial.calculator import compute_ratios
    from app.financial.figures import load_period_figures

    _, periods = load_period_figures(db, document_id)
    ratios = compute_ratios(periods)
    for period in periods:
        if not period.is_annual:
            continue
        # A number built from a figure that failed the validator's checks (verification_status "check_failed") is
        # treated as missing: an extraction error must never look like an anomaly. Shriram Food's "total expenses",
        # for example, was read from the profit-after-tax row.
        values = {
            r.name: None if r.value is None or any(i.figure.verification_status == "check_failed" for i in r.inputs)
            else float(r.value)
            for r in ratios if r.period_label == period.label
        }
        figures = {name: float(f.value) for name, f in period.figures.items() if f.verification_status != "check_failed"}
        yield period.label, values, figures


def _gap(values: dict, name: str) -> float | None:
    growth, revenue = values.get(f"{name}_growth"), values.get("revenue_growth")
    return None if growth is None or revenue is None else growth - revenue


def company_years(db) -> list[CompanyYear]:
    """Every full year that has a growth figure, from every processed document."""
    sys.path.insert(0, str(REPO / "backend"))
    from app.database.models import Document, ProcessingStatus

    rows = []
    documents = db.query(Document).filter(Document.processing_status == ProcessingStatus.COMPLETED).order_by(Document.id)
    for document in documents:
        company = Path(document.original_filename).stem
        if company in EXCLUDED:
            continue
        for period, values, figures in _ratio_values(db, document.id):
            if values.get("revenue_growth") is None:
                continue  # the earliest year: nothing to compare it with
            revenue, cash = figures.get("revenue_from_operations"), figures.get("cash_flow_from_operations")
            raw = {
                "revenue_growth": values.get("revenue_growth"),
                "pat_growth": values.get("pat_growth"),
                "ebitda_margin": values.get("ebitda_margin"),
                "net_profit_margin": values.get("net_profit_margin"),
                "operating_cash_margin": None if not revenue or cash is None else 100 * cash / revenue,
                "debt_to_equity": values.get("debt_to_equity"),
                "receivable_days": values.get("receivable_days"),
                "receivables_gap": _gap(values, "receivables"),
                "inventory_gap": _gap(values, "inventory"),
                "interest_coverage": values.get("interest_coverage"),
            }
            rows.append(CompanyYear(document.id, company, period, raw))
    return rows


def transformed(row: CompanyYear) -> list[float]:
    """The row's features after the transform, NaN where missing."""
    out = []
    for name, (_, transform) in FEATURES.items():
        value = row.raw[name]
        out.append(math.nan if value is None else (transform(value) if transform else value))
    return out


def feature_matrix(rows: list[CompanyYear]) -> tuple[np.ndarray, np.ndarray]:
    """(X, missing): X with each missing value replaced by that feature's median over the rows; missing marks them.

    Filling in the median makes a missing value look perfectly ordinary, so it can never cause an alert by itself.
    """
    X = np.array([transformed(r) for r in rows], dtype=float).reshape(len(rows), len(FEATURES))
    missing = np.isnan(X)
    medians = np.nanmedian(np.where(missing.all(axis=0), 0.0, X), axis=0) if len(rows) else np.zeros(len(FEATURES))
    return np.where(missing, medians, X), missing


def usable(rows: list[CompanyYear]) -> list[CompanyYear]:
    return [r for r in rows if r.present >= MIN_PRESENT]


def read_csv(path: Path = OUTPUT) -> list[CompanyYear]:
    with path.open(encoding="utf8", newline="") as f:
        return [
            CompanyYear(int(r["document_id"]), r["company"], r["period"],
                        {n: (float(r[n]) if r[n] != "" else None) for n in FEATURES})
            for r in csv.DictReader(f)
        ]


def main() -> None:
    sys.path.insert(0, str(REPO / "backend"))
    from app.database.session import SessionLocal

    with SessionLocal() as db:
        rows = company_years(db)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf8", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["document_id", "company", "period", *FEATURES])
        for r in rows:
            writer.writerow([r.document_id, r.company, r.period,
                             *("" if r.raw[n] is None else round(r.raw[n], 4) for n in FEATURES)])
    kept = usable(rows)
    print(f"{len(rows)} company-years from {len({r.company for r in rows})} companies; "
          f"{len(kept)} have at least {MIN_PRESENT:.0%} of the features. Written to {OUTPUT}")
    for r in rows:
        print(f"  {r.company[:28]:28} {r.period:8} {r.present:4.0%}")


if __name__ == "__main__":
    main()
