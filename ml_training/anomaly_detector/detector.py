"""Financial anomaly detection: which company-years look unlike the others, and in which numbers.

Three methods, as the spec (section 8.2) asks:
  - robust z-scores: how many "typical spreads" each number is from the median company-year. No training.
  - Isolation Forest: random splits isolate unusual rows in fewer steps.
  - an autoencoder (PyTorch): squeezes the 10 numbers through 2 and rebuilds them. It learns the patterns that the
    company-years share; a row it rebuilds badly breaks those patterns.

Each company is scored by a detector fitted on the OTHER companies only, as a new IPO would be. Scores are turned into
a percentile: "more unusual than N% of the company-years the detector was fitted on".

What this is not: there are no labelled anomalies, so nothing here measures accuracy on real cases. With a few dozen
company-years from unrelated industries, "unusual" mostly means "unlike this small set". The synthetic check below
only shows the pipeline can find an anomaly that was planted; it is not evidence of real-world performance.

Run from the repo root, after features.py:
    backend/.venv/Scripts/python ml_training/anomaly_detector/detector.py
"""
from dataclasses import dataclass

import numpy as np
from features import FEATURES, CompanyYear, feature_matrix, read_csv, usable

NAMES = list(FEATURES)
SEED = 0
TOP = 3  # supporting metrics reported per row


# ---------- scaling ----------


@dataclass
class RobustScaler:
    """Centre on the median, divide by the median absolute deviation (scaled to match a standard deviation)."""

    centre: np.ndarray
    spread: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "RobustScaler":
        centre = np.median(X, axis=0)
        spread = 1.4826 * np.median(np.abs(X - centre), axis=0)
        fallback = X.std(axis=0)  # when more than half the rows share one value, the MAD is 0
        spread = np.where(spread > 1e-9, spread, np.where(fallback > 1e-9, fallback, 1.0))
        return cls(centre, spread)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.centre) / self.spread


# ---------- the three detectors: fit(X_reference) then deviations(X) -> [rows, features] ----------


class RobustZ:
    name = "robust z-score"

    def fit(self, X: np.ndarray) -> "RobustZ":
        self.scaler = RobustScaler.fit(X)
        return self

    def deviations(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X) ** 2

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.deviations(X).mean(axis=1)


class Forest:
    name = "isolation forest"

    def fit(self, X: np.ndarray) -> "Forest":
        from sklearn.ensemble import IsolationForest

        self.scaler = RobustScaler.fit(X)
        self.model = IsolationForest(n_estimators=500, random_state=SEED).fit(self.scaler.transform(X))
        return self

    def deviations(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X) ** 2  # the forest gives no per-feature split, so explain with z-scores

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(self.scaler.transform(X))  # higher = more unusual


class Autoencoder:
    name = "autoencoder"

    # 500 epochs: the training loss levels off by then on the real company-years
    def __init__(self, latent: int = 2, hidden: int = 6, epochs: int = 500, learning_rate: float = 1e-2,
                 weight_decay: float = 1e-3, seed: int = SEED):
        self.settings = dict(latent=latent, hidden=hidden, epochs=epochs, learning_rate=learning_rate,
                             weight_decay=weight_decay)
        self.seed = seed

    def fit(self, X: np.ndarray) -> "Autoencoder":
        import torch
        from torch import nn

        s = self.settings
        torch.set_num_threads(1)  # a network this small runs 5x faster without threads to coordinate
        torch.manual_seed(self.seed)
        self.scaler = RobustScaler.fit(X)
        data = torch.tensor(np.clip(self.scaler.transform(X), -5, 5), dtype=torch.float32)
        d = X.shape[1]
        self.model = nn.Sequential(  # encoder: d -> hidden -> latent, decoder: latent -> hidden -> d
            nn.Linear(d, s["hidden"]), nn.Tanh(), nn.Linear(s["hidden"], s["latent"]),
            nn.Tanh(), nn.Linear(s["latent"], s["hidden"]), nn.Tanh(), nn.Linear(s["hidden"], d),
        )
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"])
        self.losses = []
        for _ in range(s["epochs"]):  # a few dozen rows: one full batch per step
            optimizer.zero_grad()
            loss = ((self.model(data) - data) ** 2).mean()
            loss.backward()
            optimizer.step()
            self.losses.append(loss.item())
        self.model.eval()
        return self

    def deviations(self, X: np.ndarray) -> np.ndarray:
        import torch

        scaled = np.clip(self.scaler.transform(X), -5, 5)
        with torch.no_grad():
            rebuilt = self.model(torch.tensor(scaled, dtype=torch.float32)).numpy()
        return (rebuilt - scaled) ** 2  # reconstruction error, feature by feature

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.deviations(X).mean(axis=1)


DETECTORS = [RobustZ, Forest, Autoencoder]


# ---------- scoring a company against the others ----------


def _fit_and_score(train_rows: list[CompanyYear], test_rows: list[CompanyYear], make_detector):
    """Fit on train_rows, return (scores, deviations, missing) for test_rows. Gaps in the test rows get the
    training medians, so a missing number looks ordinary."""
    reference, _ = feature_matrix(train_rows)
    detector = make_detector().fit(reference)
    X, missing = feature_matrix(test_rows)
    X = np.where(missing, np.median(reference, axis=0), X)
    return detector.score(X), detector.deviations(X), missing


def out_of_sample_scores(rows: list[CompanyYear], make_detector) -> np.ndarray:
    """Each company's scores from a detector fitted without it.

    A new company is always scored out of sample, so it must be compared with out-of-sample scores: a detector
    rebuilds the rows it was fitted on too well (the autoencoder almost perfectly), which would make every new
    company look unusual.
    """
    scores = []
    for company in sorted({r.company for r in rows}):
        test = [r for r in rows if r.company == company]
        scores += list(_fit_and_score([r for r in rows if r.company != company], test, make_detector)[0])
    return np.array(scores)


@dataclass
class Finding:
    company: str
    period: str
    score: float
    percentile: float  # share of the reference company-years with a lower score, 0-100
    supporting_metrics: list[str]  # the features furthest from what the detector expected
    missing: list[str]  # filled in with the median, so they cannot be the reason for an alert


def evaluate(rows: list[CompanyYear], make_detector, planted: bool = False):
    """(findings, planted caught, real flagged). Each company is scored by a detector fitted on the others, against
    the others' out-of-sample scores. With planted=True, a planted copy of each row (see plant) is scored by the
    same detector; "caught" and "flagged" mean above the 90th percentile of the others."""
    findings, caught, flagged = [], [], []
    for company in sorted({r.company for r in rows}):
        test = [r for r in rows if r.company == company]
        others = [r for r in rows if r.company != company]
        reference_scores = out_of_sample_scores(others, make_detector)
        threshold = np.quantile(reference_scores, 0.9)
        reference, _ = feature_matrix(others)
        detector = make_detector().fit(reference)
        centre = np.median(reference, axis=0)

        def scored(group):
            X, missing = feature_matrix(group)
            X = np.where(missing, centre, X)
            return detector.score(X), detector.deviations(X), missing

        scores, deviations, missing = scored(test)
        flagged += list(scores > threshold)
        if planted:
            caught += list(scored([plant(r) for r in test])[0] > threshold)
        for row, score, deviation, gaps in zip(test, scores, deviations, missing):
            order = [NAMES[i] for i in np.argsort(-deviation) if not gaps[i]]
            findings.append(Finding(row.company, row.period, float(score),
                                    float(100 * np.mean(reference_scores < score)), order[:TOP],
                                    [NAMES[i] for i in np.flatnonzero(gaps)]))
    return findings, float(np.mean(caught)) if caught else None, float(np.mean(flagged))


def leave_one_company_out(rows: list[CompanyYear], make_detector) -> list[Finding]:
    return evaluate(rows, make_detector)[0]


# ---------- checks ----------


def plant(row: CompanyYear) -> CompanyYear:
    """A copy with a textbook warning sign: profit up, but cash from operations negative and receivables ballooning."""
    raw = dict(row.raw)
    raw.update(pat_growth=abs(raw["pat_growth"] or 0) + 60, operating_cash_margin=-25.0,
               receivables_gap=120.0, receivable_days=3 * (raw["receivable_days"] or 60))
    return CompanyYear(row.document_id, row.company, row.period + " (planted)", raw)


def planted_check(rows: list[CompanyYear], make_detector) -> tuple[float, float]:
    """(share of planted copies scored above the 90th percentile, same share for the real rows).

    Pipeline check only: the planted pattern is ours, and real anomalies are rarely this blunt.
    """
    _, caught, flagged = evaluate(rows, make_detector, planted=True)
    return caught, flagged


def rank_agreement(a: list[Finding], b: list[Finding]) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr([f.score for f in a], [f.score for f in b]).statistic)


def main() -> None:
    rows = usable(read_csv())
    print(f"{len(rows)} company-years from {len({r.company for r in rows})} companies\n")
    results = {}
    for make in DETECTORS:
        findings, caught, false_alarms = evaluate(rows, make, planted=True)
        results[make.name] = findings
        print(f"{make.name}: planted anomalies caught {caught:.0%}, real company-years flagged {false_alarms:.0%} "
              "(above the 90th percentile of the others)")
    print("\nAgreement between the methods (Spearman rank correlation of the scores, 1 = same order):")
    names = list(results)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            print(f"  {a} vs {b}: {rank_agreement(results[a], results[b]):.2f}")
    other_seed = leave_one_company_out(rows, lambda: Autoencoder(seed=1))
    print(f"  autoencoder, seed 0 vs seed 1: {rank_agreement(results['autoencoder'], other_seed):.2f}")
    print("\nPercentile against the other companies (higher = more unusual), and the numbers that stand out "
          "to the autoencoder:")
    for findings in zip(*results.values()):
        f = findings[-1]
        cells = "".join(f"{x.percentile:6.0f}" for x in findings)
        print(f"  {f.company[:26]:26} {f.period:8}{cells}   {', '.join(f.supporting_metrics)}")
    print(f"  {'':35}" + "".join(f"{n.split()[0][:6]:>6}" for n in names))


if __name__ == "__main__":
    main()
