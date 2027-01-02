"""Checks for the average of the baseline and the transformer. No model is trained beyond the small baseline."""
import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
import ensemble
from risk_data import LABELS, leave_one_company_out
from test_baseline import EXAMPLES


def test_baseline_columns_follow_the_label_order():
    train = [e for e in EXAMPLES if e.company != "A"]
    test = [e for e in EXAMPLES if e.company == "A"]
    probabilities = ensemble.baseline_probabilities(train, test)
    assert probabilities.shape == (len(test), len(LABELS))
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert ensemble.labels_of(probabilities) == [e.label for e in test]
    assert probabilities[:, LABELS.index("competition")].max() == 0  # never seen in training


def save_rounds(path, rounds):
    path.write_text("\n".join(json.dumps(r) for r in rounds) + "\n", encoding="utf8")


def test_saved_probabilities_are_lined_up_with_the_risks(tmp_path, monkeypatch):
    monkeypatch.setattr(ensemble, "RESULTS_DIR", tmp_path)
    rounds = []
    for company, _, test in leave_one_company_out(EXAMPLES):
        sure = np.eye(len(LABELS))[[LABELS.index(e.label) for e in test]]  # a transformer that is always right
        rounds.append({"company": company, "ids": [e.id for e in test], "probabilities": sure.tolist()})
    save_rounds(tmp_path / "tiny.jsonl", rounds)
    true, baseline, transformer = ensemble.held_out_probabilities(EXAMPLES, "tiny")
    assert baseline.shape == transformer.shape == (len(EXAMPLES), len(LABELS))
    assert ensemble.labels_of(transformer) == true


def test_rounds_without_probabilities_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ensemble, "RESULTS_DIR", tmp_path)
    save_rounds(tmp_path / "old.jsonl", [{"company": "A", "ids": [], "predicted": []}])
    with pytest.raises(SystemExit, match="transformer.py --fresh"):
        ensemble.held_out_probabilities(EXAMPLES, "old")
