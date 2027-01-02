"""Checks for the anomaly detector, on synthetic company-years (pipeline checks, not evidence of accuracy)."""
import numpy as np
import pytest

import detector
from features import FEATURES, CompanyYear, feature_matrix, usable

RNG = np.random.default_rng(0)
TYPICAL = {  # a plausible, unremarkable company-year
    "revenue_growth": 15, "pat_growth": 18, "ebitda_margin": 14, "net_profit_margin": 7,
    "operating_cash_margin": 9, "debt_to_equity": 0.6, "receivable_days": 60, "receivables_gap": 0,
    "inventory_gap": 0, "interest_coverage": 6,
}
SPREAD = {"revenue_growth": 6, "pat_growth": 8, "ebitda_margin": 3, "net_profit_margin": 2,
          "operating_cash_margin": 3, "debt_to_equity": 0.2, "receivable_days": 12, "receivables_gap": 8,
          "inventory_gap": 8, "interest_coverage": 2}


def population(companies=12, years=2):
    return [
        CompanyYear(c, f"company {c}", f"FY{2025 + y}",
                    {n: TYPICAL[n] + SPREAD[n] * RNG.standard_normal() for n in FEATURES})
        for c in range(companies) for y in range(years)
    ]


def test_missing_values_get_the_median_and_are_marked():
    rows = population(3, 1)
    rows[0].raw["debt_to_equity"] = None
    X, missing = feature_matrix(rows)
    column = list(FEATURES).index("debt_to_equity")
    assert missing[0, column] and missing.sum() == 1
    assert X[0, column] == pytest.approx(np.median(X[1:, column]))


def test_rows_missing_most_features_are_dropped():
    rows = population(2, 1)
    for name in list(FEATURES)[:5]:
        rows[0].raw[name] = None
    assert usable(rows) == rows[1:]


def test_scaler_survives_a_constant_column():
    X = np.array([[1.0, 5.0], [1.0, 7.0], [1.0, 9.0]])
    assert np.isfinite(detector.RobustScaler.fit(X).transform(X)).all()


@pytest.mark.parametrize("make", [detector.RobustZ, detector.Forest, lambda: detector.Autoencoder(epochs=300)])
def test_a_planted_warning_sign_stands_out(make):
    rows = population()
    reference = detector.feature_matrix(rows)[0]
    threshold = np.quantile(detector.out_of_sample_scores(rows, make), 0.9)
    normal = detector._fit_and_score(rows, population(1, 1), make)[0]
    planted = detector._fit_and_score(rows, [detector.plant(rows[0])], make)[0]
    assert planted[0] > threshold
    assert planted[0] > normal[0]
    assert reference.shape == (24, len(FEATURES))


def test_findings_never_blame_a_missing_number():
    rows = population(4)
    rows[0].raw["receivable_days"] = None
    findings = detector.leave_one_company_out(rows, detector.RobustZ)
    assert len(findings) == len(rows)
    first = next(f for f in findings if f.company == "company 0" and f.period == "FY2025")
    assert first.missing == ["receivable_days"] and "receivable_days" not in first.supporting_metrics
    assert all(0 <= f.percentile <= 100 and len(f.supporting_metrics) == detector.TOP for f in findings)
