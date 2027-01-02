"""Average the probabilities of the TF-IDF baseline and the fine-tuned DistilBERT, and score the average.

The two models make different mistakes: the baseline keys on words such as "supplier", DistilBERT reads the whole
sentence (it is much better on `customer`). Averaging their probabilities lets one model's confidence outvote the
other's doubt. Evaluated exactly like the two models: leave one company out, macro F1 over the nine labels.

DistilBERT's probabilities come from the rounds transformer.py saves, so run that first:
    backend/.venv/Scripts/python ml_training/risk_classifier/transformer.py
    backend/.venv/Scripts/python ml_training/risk_classifier/ensemble.py [--model=distilbert-base-uncased]

The weight is fixed at 0.5 in advance. Picking the weight that scores best on the held-out companies would tune on
the test data and overstate the score, so the other weights are printed for information only.
"""
import json
import sys

import numpy as np
from baseline import build_model, macro_f1
from risk_data import LABELS, Example, leave_one_company_out, load_examples
from transformer import MODEL_NAME, RESULTS_DIR

WEIGHT = 0.5  # share of DistilBERT in the average; the baseline gets the rest


def baseline_probabilities(train: list[Example], test: list[Example]) -> np.ndarray:
    """[len(test), len(LABELS)], columns in LABELS order. A label absent from the training data gets 0."""
    model = build_model()
    model.fit([e.text for e in train], [e.label for e in train])
    found = model.predict_proba([e.text for e in test])
    columns = list(model.classes_)
    probabilities = np.zeros((len(test), len(LABELS)))
    for j, label in enumerate(LABELS):
        if label in columns:
            probabilities[:, j] = found[:, columns.index(label)]
    return probabilities


def transformer_rounds(model_name: str = MODEL_NAME) -> dict[str, dict]:
    """The saved rounds of transformer.py, by test company. Only rounds that saved probabilities."""
    path = RESULTS_DIR / (model_name.replace("/", "__") + ".jsonl")
    if not path.exists():
        sys.exit(f"No saved rounds in {path}. Run transformer.py first.")
    rounds = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    return {r["company"]: r for r in rounds if "probabilities" in r}


def held_out_probabilities(examples: list[Example], model_name: str = MODEL_NAME):
    """(true labels, baseline probabilities, transformer probabilities), for every company held out in turn."""
    saved = transformer_rounds(model_name)
    true, baseline, transformer = [], [], []
    for company, train, test in leave_one_company_out(examples):
        saved_round = saved.get(company)
        if saved_round is None or saved_round["ids"] != [e.id for e in test]:
            sys.exit(f"{company}: no saved round with probabilities for these risks. Run transformer.py --fresh.")
        true += [e.label for e in test]
        baseline.append(baseline_probabilities(train, test))
        transformer.append(np.array(saved_round["probabilities"]))
    return true, np.vstack(baseline), np.vstack(transformer)


def labels_of(probabilities: np.ndarray) -> list[str]:
    return [LABELS[i] for i in probabilities.argmax(axis=1)]


def main() -> None:
    model_name = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), MODEL_NAME)
    true, baseline, transformer = held_out_probabilities(load_examples(), model_name)
    average = WEIGHT * transformer + (1 - WEIGHT) * baseline
    from sklearn.metrics import classification_report, f1_score

    print(classification_report(true, labels_of(average), digits=2, zero_division=0))
    rows = [("baseline", baseline), (model_name, transformer), (f"average, weight {WEIGHT}", average)]
    per_label = {name: f1_score(true, labels_of(p), labels=LABELS, average=None, zero_division=0) for name, p in rows}
    print(f"{'label':18}" + "".join(f"{name[:22]:>24}" for name, _ in rows))
    for i, label in enumerate(LABELS):
        print(f"{label:18}" + "".join(f"{per_label[name][i]:24.2f}" for name, _ in rows))
    print(f"{'macro F1':18}" + "".join(f"{macro_f1(true, labels_of(p)):24.2f}" for _, p in rows))
    print("\nOther weights, for information only (choosing one of these would tune on the test companies):")
    print("  " + "  ".join(f"{w:.1f}: {macro_f1(true, labels_of(w * transformer + (1 - w) * baseline)):.3f}"
                           for w in np.linspace(0, 1, 11)))
    agree = np.mean(baseline.argmax(axis=1) == transformer.argmax(axis=1))
    print(f"The two models agree on {agree:.0%} of the {len(true)} risks.")


if __name__ == "__main__":
    main()
