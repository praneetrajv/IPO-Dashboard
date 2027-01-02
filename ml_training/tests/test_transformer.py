"""Checks for the transformer classifier. They build a tiny, untrained BERT locally, so nothing is downloaded."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
import transformer
from risk_data import LABELS
from test_baseline import EXAMPLES
from text_data import tokenize

TEXTS = [e.text for e in EXAMPLES]
LABEL_IDS = [LABELS.index(e.label) for e in EXAMPLES]


@pytest.fixture
def tiny(tmp_path):
    words = sorted({t for text in TEXTS for t in tokenize(text)})
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]), encoding="utf8")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    config = transformers.BertConfig(
        vocab_size=len(words) + 5, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, num_labels=len(LABELS),
    )
    torch.manual_seed(0)
    return tokenizer, transformers.BertForSequenceClassification(config)


def test_batches_cover_every_text_once():
    seen = [t for batch, _ in transformer.text_batches(TEXTS, LABEL_IDS, batch_size=4, shuffle=True) for t in batch]
    assert sorted(seen) == sorted(TEXTS)


def test_training_learns_the_easy_examples(tiny):
    tokenizer, model = tiny
    losses = transformer.train_model(model, tokenizer, TEXTS, LABEL_IDS, epochs=30, learning_rate=5e-3,
                                     batch_size=8, warmup_share=0.0, patience=None)
    assert len(losses) == 30 and losses[-1] < losses[0] / 4
    predicted = transformer.predict(model, tokenizer, TEXTS)
    assert all(isinstance(i, int) for i in predicted)
    assert sum(p == t for p, t in zip(predicted, LABEL_IDS)) >= 0.9 * len(TEXTS)


def test_early_stopping_keeps_the_best_epoch(tiny, capsys):
    tokenizer, model = tiny
    transformer.train_model(model, tokenizer, TEXTS, LABEL_IDS, epochs=8, learning_rate=1e-3, batch_size=8,
                            patience=None, validation=(TEXTS[:9], LABEL_IDS[:9]), verbose=True)
    printed = [float(line.rsplit(" ", 1)[1]) for line in capsys.readouterr().out.splitlines() if "epoch" in line]
    assert printed[model.best_epoch - 1] == max(printed)
    final = transformer.macro_f1(LABEL_IDS[:9], transformer.predict(model, tokenizer, TEXTS[:9]))
    assert round(final, 2) == max(printed), "after training, the model must hold the weights of its best epoch"


def test_predict_does_not_change_the_model(tiny):
    tokenizer, model = tiny
    before = [p.clone() for p in model.parameters()]
    transformer.predict(model, tokenizer, TEXTS, batch_size=5)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_saved_rounds_are_reused_only_with_the_same_settings(tmp_path):
    import json
    path = tmp_path / "model.jsonl"
    same = {"model": "m", "seed": 0, "epochs": 6}
    rows = [{"company": "A", "settings": same, "ids": ["a-1"], "true": ["financial"], "predicted": ["financial"],
             "best_epoch": 4},
            {"company": "B", "settings": {**same, "epochs": 3}, "ids": ["b-1"], "true": ["customer"],
             "predicted": ["industry"], "best_epoch": 2}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf8")
    assert set(transformer._saved_rounds(path, same)) == {"A"}
    assert transformer._saved_rounds(tmp_path / "missing.jsonl", same) == {}
