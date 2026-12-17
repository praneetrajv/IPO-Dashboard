"""Checks for the owner's baseline. A step that is not written yet is skipped, so the next one to do is easy to see."""
import functools

import baseline
import pytest
from risk_data import Example


def needs_step(test):
    @functools.wraps(test)
    def run(*args, **kwargs):
        try:
            return test(*args, **kwargs)
        except NotImplementedError as todo:
            pytest.skip(f"not written yet: {todo}")

    return run


THEMES = {
    "financial": "our bank loans and interest payments are high",
    "customer": "our largest customers may stop placing orders",
    "technology": "our software and servers may be attacked by hackers",
}
EXAMPLES = [
    Example(f"{company}-{label}-{i}", company, f"{text} in region {i}", label, True)
    for company in ("A", "B", "C")
    for label, text in THEMES.items()
    for i in range(3)
]


@needs_step
def test_step_1_model_learns_an_easy_example():
    model = baseline.build_model()
    model.fit([e.text for e in EXAMPLES], [e.label for e in EXAMPLES])
    assert list(model.predict(["interest on loans", "attacked by hackers"])) == ["financial", "technology"]


@needs_step
def test_step_2_every_example_is_predicted_once():
    true, predicted = baseline.predict_held_out(EXAMPLES)
    assert sorted(true) == sorted(e.label for e in EXAMPLES)
    assert list(predicted) == list(true)  # this example is easy enough to get fully right


@needs_step
def test_step_2_never_trains_on_the_company_it_predicts(monkeypatch):
    fitted = []

    class Spy:
        def fit(self, texts, labels):
            self.seen = set(texts)
            fitted.append(self)
            return self

        def predict(self, texts):
            assert not self.seen & set(texts), "the model was trained on the texts it is tested on"
            return ["financial"] * len(texts)

    monkeypatch.setattr(baseline, "build_model", Spy)
    unique = [Example(e.id, e.company, e.id, e.label, True) for e in EXAMPLES]
    baseline.predict_held_out(unique)
    assert len(fitted) == 3, "build and fit one new model for each company"


@needs_step
@pytest.mark.parametrize(
    ("true", "predicted", "expected"),
    [
        (["a", "b"], ["a", "b"], 1.0),
        (["a", "b"], ["b", "a"], 0.0),
        # a: precision 3/4, recall 3/3, F1 6/7. b: never predicted, F1 0.
        (["a", "a", "a", "b"], ["a", "a", "a", "a"], 3 / 7),
        # a: precision 1, recall 1/2, F1 2/3. b: precision 1/2, recall 1, F1 2/3.
        (["a", "a", "b"], ["a", "b", "b"], 2 / 3),
    ],
)
def test_step_3_macro_f1(true, predicted, expected):
    assert baseline.macro_f1(true, predicted) == pytest.approx(expected)
