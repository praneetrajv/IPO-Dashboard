"""Checks for the labelling tool: saving, resuming, agreement and applying. Uses temporary files only."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import label_test_set as tool

DATASET = [
    {"id": f"acme-{i}", "company": "Acme", "document": "acme.pdf", "page": str(i), "heading": f"Risk {i}",
     "text": f"Risk number {i}", "label": label, "label_source": "claude", "labeler_notes": ""}
    for i, label in enumerate(["financial", "customer", "", "operational"], start=1)
]


def test_answers_are_saved_and_a_second_answer_replaces_the_first(tmp_path):
    path = tmp_path / "human.csv"
    tool.save_answer(path, "Acme", "acme-1", "financial")
    tool.save_answer(path, "Acme", "acme-1", "operational", unsure=True)
    saved = tool.labelled(path, "Acme")
    assert list(saved) == ["acme-1"]
    assert (saved["acme-1"]["label"], saved["acme-1"]["unsure"]) == ("operational", "yes")


def test_order_is_shuffled_but_the_same_every_time():
    first = [r["id"] for r in tool.company_rows(DATASET, "Acme")]
    assert first == [r["id"] for r in tool.company_rows(DATASET, "Acme")]
    assert sorted(first) == sorted(r["id"] for r in DATASET)


def test_labelling_resumes_where_it_stopped(tmp_path, monkeypatch):
    path = tmp_path / "human.csv"
    order = [r["id"] for r in tool.company_rows(DATASET, "Acme")]
    answers = iter(["2", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    tool.label_company("Acme", DATASET, path)
    assert list(tool.labelled(path, "Acme")) == [order[0]]
    answers = iter(["x", "0", "q"])  # an unknown key is refused, then the next risk gets "none"
    tool.label_company("Acme", DATASET, path)
    assert tool.labelled(path, "Acme")[order[1]]["label"] == ""


def test_agreement_and_kappa():
    assert tool.agreement([("a", "a"), ("b", "b")]) == (1.0, 1.0)
    observed, kappa = tool.agreement([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")])
    assert observed == 0.5 and kappa == pytest.approx(0.0)  # no better than chance


def test_apply_marks_rows_human_and_keeps_a_backup(tmp_path):
    dataset, human = tmp_path / "risk_factors.csv", tmp_path / "human.csv"
    tool.write_rows(dataset, list(DATASET[0]), DATASET)
    tool.save_answer(human, "Acme", "acme-2", "industry", unsure=True)
    tool.apply("Acme", dataset, human)
    rows = {r["id"]: r for r in tool.read_rows(dataset)}
    assert (rows["acme-2"]["label"], rows["acme-2"]["label_source"]) == ("industry", "human")
    assert rows["acme-2"]["labeler_notes"].startswith("unsure")
    assert rows["acme-1"]["label_source"] == "claude"
    assert len(list(tmp_path.glob("risk_factors.before-human-*.csv"))) == 1
