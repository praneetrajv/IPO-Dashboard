"""Neural risk classifier in PyTorch. The owner writes the three TODOs.

Run from the repo root (prints the score next to the baseline's):
    backend/.venv/Scripts/python ml_training/risk_classifier/neural.py
Check your work, one step at a time:
    backend/.venv/Scripts/python -m pytest ml_training -rs

Shape of the network (spec section 8.1):
    word ids -> embedding -> BiLSTM (or CNN) -> pooling -> linear layer -> one score per label
"""
import torch
from baseline import macro_f1
from risk_data import LABELS, Example, leave_one_company_out, load_examples
from text_data import PAD_INDEX, Vocabulary, batches, class_weights, encode_labels, encode_texts
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 0
TRAINING = {"epochs": 30, "learning_rate": 1e-3, "batch_size": 16}


class RiskClassifier(nn.Module):
    """Word ids in, one raw score per label out. Raw scores are called logits.

    TODO 1. In __init__ create the layers and keep them as attributes (self.something = ...):
      - nn.Embedding: one vector of embedding_dim numbers per word. Pass padding_idx=PAD_INDEX.
      - nn.LSTM with batch_first=True and bidirectional=True: reads the words in order, both ways.
        (Or nn.Conv1d, which looks at a few neighbouring words at a time. Pick one; try the other later.)
      - nn.Linear: from the pooled vector to num_labels scores.
    In forward:
      - embed the ids, run the LSTM, then pool: turn one vector per word into one vector per text
        (an average, or the maximum of each number)
      - return the Linear layer's output. Do NOT apply softmax: nn.CrossEntropyLoss in TODO 2 does that itself.
    The hard part: padding (id 0) is not a word. A short text padded with zeros must get the same scores as
    without them. The step-1 checks test this. Two tools: a mask (token_ids != PAD_INDEX) to leave padding out of
    the pooling, and nn.utils.rnn.pack_padded_sequence so the LSTM's backward pass does not start on padding.
    Print the shape of every tensor while you work: most mistakes show up there.
    """

    def __init__(self, vocab_size: int, num_labels: int, embedding_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        raise NotImplementedError("TODO 1: RiskClassifier.__init__")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids: [batch, length], 0 = padding. Returns [batch, num_labels]."""
        raise NotImplementedError("TODO 1: RiskClassifier.forward")


def train_model(
    model: nn.Module, token_ids: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None,
    epochs: int = 30, learning_rate: float = 1e-3, batch_size: int = 16,
) -> list[float]:
    """Train the model in place. Return the average loss of each epoch (one pass over all examples).

    TODO 2. The training loop:
      - loss function: nn.CrossEntropyLoss(weight=weights). The weights do what class_weight="balanced" did.
      - optimizer: torch.optim.Adam(model.parameters(), lr=learning_rate)
      - model.train(), then for each epoch, for each batch from batches(token_ids, labels, batch_size,
        shuffle=True, seed=epoch):
          clear old gradients -> scores = model(batch) -> loss -> loss.backward() -> optimizer step
      - add up the loss (loss.item()) to report the epoch's average
    The model and the tensors are already on the same device (CPU or GPU). Do not move them here.
    """
    raise NotImplementedError("TODO 2: train_model")


def predict(model: nn.Module, token_ids: torch.Tensor, batch_size: int = 64) -> list[int]:
    """Return the index of the predicted label for every text.

    TODO 3.
      - model.eval(): switches off training-only behaviour (such as dropout, if you add it)
      - inside `with torch.no_grad():` (no gradients needed: faster, less memory), for each batch from
        batches(token_ids, batch_size=batch_size), take the label with the highest score (argmax over dim 1)
      - return plain Python ints (.tolist())
    """
    raise NotImplementedError("TODO 3: predict")


def predict_held_out(examples: list[Example]) -> tuple[list[str], list[str]]:
    """Same test as the baseline: train on four companies, predict the fifth. Everything is rebuilt every round."""
    true, predicted = [], []
    for company, train, test in leave_one_company_out(examples):
        torch.manual_seed(SEED)  # the same starting weights every run, so results can be compared
        vocabulary = Vocabulary([e.text for e in train])
        train_ids = encode_texts(vocabulary, [e.text for e in train]).to(DEVICE)
        train_labels = encode_labels([e.label for e in train]).to(DEVICE)
        model = RiskClassifier(len(vocabulary), len(LABELS)).to(DEVICE)
        losses = train_model(model, train_ids, train_labels, class_weights(train_labels), **TRAINING)
        guesses = predict(model, encode_texts(vocabulary, [e.text for e in test]).to(DEVICE))
        true += [e.label for e in test]
        predicted += [LABELS[i] for i in guesses]
        print(f"{company}: {len(vocabulary)} words known, loss {losses[0]:.2f} -> {losses[-1]:.2f}")
    return true, predicted


def main() -> None:
    print(f"Training on {DEVICE}")
    true, predicted = predict_held_out(load_examples())
    print(f"{len(true)} risks, macro F1 {macro_f1(true, predicted):.2f} (baseline: 0.80)")


if __name__ == "__main__":
    main()
