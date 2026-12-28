"""Baseline risk classifier: TF-IDF features and logistic regression. The owner writes the three TODOs.

Run from the repo root:
    backend/.venv/Scripts/python ml_training/risk_classifier/baseline.py
Check your work, one step at a time:
    backend/.venv/Scripts/python -m pytest ml_training -rs
"""

from risk_data import Example, leave_one_company_out, load_examples
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def build_model() -> Pipeline:
    """Return an untrained model that takes a list of texts and predicts a list of labels.

    TODO 1. Chain two parts in a Pipeline:
      - TfidfVectorizer (sklearn.feature_extraction.text) turns each text into numbers.
      - LogisticRegression (sklearn.linear_model) learns which words point to which label.
    Questions to answer for yourself:
      - "operational" has 89 examples and "competition" 6. Which LogisticRegression option makes rare labels count?
      - Is "customers" alone as useful as "top customers"? See ngram_range.
      - Should a word that appears in one risk only be a feature? See min_df.
    """
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range = (1,2),
            min_df = 2
        )),
        ("classifier", LogisticRegression(
            class_weight = "balanced",
            max_iter = 1000
        ))
    ])

    return model


def predict_held_out(examples: list[Example]) -> tuple[list[str], list[str]]:
    """Predict every example with a model that never saw its company. Return (true labels, predicted labels).

    TODO 2. For each (company, train, test) from leave_one_company_out(examples):
      - build a NEW model, so that nothing learned in the previous round is kept
      - fit it on the training texts and labels
      - predict the test texts, and add the true and predicted labels to two lists
    """
    all_true, all_predicted = [], []
    for _ , train, test in leave_one_company_out(examples):
        model = build_model()  # fresh model each round
        model.fit([e.text for e in train], [e.label for e in train])
        guesses = model.predict([e.text for e in test])
        all_true.extend(e.label for e in test)
        all_predicted.extend(guesses)
    return all_true, all_predicted


def macro_f1(true: list[str], predicted: list[str]) -> float:
    """Return the F1 score of each label, averaged so that every label counts the same.

    TODO 3. Write it by hand once, without sklearn. For each label that occurs in `true`:
      - precision: of the risks predicted as this label, how many were right?
      - recall: of the risks that really have this label, how many were found?
      - F1 = 2 * precision * recall / (precision + recall), or 0 when nothing was right
    Return the average of the F1 scores.
    """
    labels = sorted(set(true))
    if not labels:
        return 0.0

    f1_scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(true, predicted) if t == label and p == label)
        fp = sum(1 for t, p in zip(true, predicted) if t != label and p == label)
        fn = sum(1 for t, p in zip(true, predicted) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2 * precision * recall / (precision + recall))

    return sum(f1_scores) / len(f1_scores)


def main() -> None:
    examples = load_examples()
    true, predicted = predict_held_out(examples)
    print(f"{len(true)} risks, macro F1 {macro_f1(true, predicted):.2f}")
    # When this works, print sklearn.metrics.classification_report and confusion_matrix too, and read them:
    # which labels does the model mix up, and would a person mix them up as well?


if __name__ == "__main__":
    main()
