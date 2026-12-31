"""Checks for the neural classifier, one step at a time. A step that is not written yet is skipped."""
import pytest

torch = pytest.importorskip("torch")
import neural
from test_baseline import EXAMPLES, needs_step
from text_data import Vocabulary, encode_labels, encode_texts

TEXTS = [e.text for e in EXAMPLES]
VOCABULARY = Vocabulary(TEXTS)
IDS = encode_texts(VOCABULARY, TEXTS)
LABELS = encode_labels([e.label for e in EXAMPLES])


def new_model():
    torch.manual_seed(0)
    return neural.RiskClassifier(len(VOCABULARY), 9, embedding_dim=16, hidden_dim=16)


@needs_step
def test_step_1_one_score_per_label():
    scores = new_model()(IDS[:4])
    assert scores.shape == (4, 9)
    assert scores.dtype == torch.float32


@needs_step
def test_step_1_padding_does_not_change_the_scores():
    model = new_model().eval()
    text = IDS[:1, :5]
    padded = torch.cat([text, torch.zeros(1, 7, dtype=torch.long)], dim=1)
    with torch.no_grad():
        assert torch.allclose(model(text), model(padded), atol=1e-5), (
            "Extra padding changed the scores: padding is being treated as words. See the hint about masks and "
            "pack_padded_sequence in the TODO."
        )


@needs_step
def test_step_1_every_layer_learns():
    model = new_model()
    model(IDS[:4]).sum().backward()
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"these layers are created but never used in forward: {missing}"


@needs_step
def test_step_2_loss_goes_down():
    losses = neural.train_model(new_model(), IDS, LABELS, epochs=20, learning_rate=0.01, batch_size=8)
    assert len(losses) == 20
    assert losses[-1] < losses[0] / 2


@needs_step
def test_step_3_trained_model_predicts_the_easy_examples():
    model = new_model()
    neural.train_model(model, IDS, LABELS, epochs=20, learning_rate=0.01, batch_size=8)
    before = [p.clone() for p in model.parameters()]
    predicted = neural.predict(model, IDS, batch_size=5)
    assert predicted == LABELS.tolist()
    assert all(isinstance(i, int) for i in predicted)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters())), "predict must not change the model"


@needs_step
def test_step_2_validation_prints_every_epoch_and_keeps_training(capsys):
    model = new_model()
    losses = neural.train_model(model, IDS, LABELS, epochs=5, learning_rate=0.01, batch_size=8,
                                validation=(IDS[:4], LABELS[:4]), verbose=True)
    lines = [line for line in capsys.readouterr().out.splitlines() if "epoch" in line]
    assert len(losses) == 5 and len(lines) == 5
    assert "05/05" in lines[-1] and "validation macro F1" in lines[-1]
    # predict() switched the model to eval mode after each epoch; the next epoch must switch it back.
    model.eval()
    neural.train_model(model, IDS, LABELS, epochs=1, learning_rate=0.01, batch_size=8)
    assert model.training, "train_model must call model.train() at the start of every epoch"


def test_validation_company_is_never_the_test_company():
    companies = ["A", "B", "C"]
    assert [neural.validation_company(companies, c) for c in companies] == ["B", "C", "A"]


@needs_step
def test_step_2_early_stopping_keeps_the_best_epoch(capsys):
    model = new_model()
    neural.train_model(model, IDS, LABELS, epochs=12, learning_rate=0.01, batch_size=8,
                       validation=(IDS[:6], LABELS[:6]), verbose=True)
    printed = [float(line.rsplit(" ", 1)[1]) for line in capsys.readouterr().out.splitlines() if "epoch" in line]
    assert printed[model.best_epoch - 1] == max(printed)
    final = neural.macro_f1(LABELS[:6].tolist(), neural.predict(model, IDS[:6]))
    assert round(final, 2) == max(printed), "after training, the model must hold the weights of its best epoch"


@needs_step
def test_step_2_patience_stops_training():
    model = new_model()
    # Validating on the training data: the score reaches 1.0 quickly and cannot beat it, so training stops early.
    losses = neural.train_model(model, IDS, LABELS, epochs=60, learning_rate=0.01, batch_size=8,
                                validation=(IDS, LABELS), patience=3)
    assert len(losses) == model.best_epoch + 3 < 60


def test_dropout_is_off_in_eval_mode():
    model = new_model().eval()
    with torch.no_grad():
        assert torch.equal(model(IDS[:4]), model(IDS[:4])), "two eval-mode runs must give the same scores"


FAKE_VECTORS = {"loans": [1.0, 2.0, 3.0, 4.0], "customers": [0.5, 0.5, 0.5, 0.5]}


def test_pretrained_embeddings_copies_known_words_and_zeroes_padding():
    from text_data import PAD_INDEX, pretrained_embeddings
    vocabulary = Vocabulary(["our loans and customers"] * 2)
    matrix, known = pretrained_embeddings(vocabulary, FAKE_VECTORS, dim=4)
    assert matrix.shape == (len(vocabulary), 4) and known == 2
    assert matrix[vocabulary.encode("loans")[0]].tolist() == FAKE_VECTORS["loans"]
    assert matrix[PAD_INDEX].abs().sum() == 0
    assert matrix[vocabulary.encode("our")[0]].abs().sum() > 0, "unknown words start random, not zero"


@needs_step
def test_frozen_embeddings_do_not_change():
    from text_data import pretrained_embeddings
    matrix, _ = pretrained_embeddings(VOCABULARY, FAKE_VECTORS, dim=4)
    torch.manual_seed(0)
    model = neural.RiskClassifier(len(VOCABULARY), 9, hidden_dim=16, pretrained=matrix, freeze_embeddings=True)
    neural.train_model(model, IDS, LABELS, epochs=3, learning_rate=0.01, batch_size=8, weight_decay=1e-2)
    assert torch.equal(model.embedding.weight, matrix)
    assert not model.embedding.weight.requires_grad


def test_vocabulary_extra_words_are_kept_even_if_rare():
    vocabulary = Vocabulary(["loans loans rare"], min_count=2, extra=["unseen", "<unk>"])
    assert "loans" in vocabulary.tokens and "unseen" in vocabulary.tokens and "rare" not in vocabulary.tokens
    assert vocabulary.tokens[:2] == ["<pad>", "<unk>"] and vocabulary.tokens.count("<unk>") == 1
