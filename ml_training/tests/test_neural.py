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
                                validation=(IDS[:4], LABELS[:4]))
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
