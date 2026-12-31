"""Neural risk classifier in PyTorch. Written by Claude at the owner's request (2026-12-31); the TODO notes are kept
as explanations.

Run from the repo root (prints the score next to the baseline's):
    backend/.venv/Scripts/python ml_training/risk_classifier/neural.py
Watch every epoch (training loss and the macro F1 of the validation company, which is not trained on):
    backend/.venv/Scripts/python ml_training/risk_classifier/neural.py --watch
Choose how the word vectors start (default glove; GloVe must be downloaded, see text_data.VECTORS_FILE):
    backend/.venv/Scripts/python ml_training/risk_classifier/neural.py --embeddings=random|glove|frozen
Also give every word GloVe knows a place in the vocabulary, not only words seen twice in training:
    backend/.venv/Scripts/python ml_training/risk_classifier/neural.py --every-glove-word
Check your work, one step at a time:
    backend/.venv/Scripts/python -m pytest ml_training -rs

Shape of the network (spec section 8.1):
    word ids -> embedding -> BiLSTM (or CNN) -> pooling -> linear layer -> one score per label
"""
import torch
from baseline import macro_f1
from risk_data import LABELS, Example, leave_one_company_out, load_examples
from text_data import (
    PAD_INDEX, Vocabulary, batches, class_weights, encode_labels, encode_texts, load_word_vectors,
    pretrained_embeddings, tokenize,
)
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 0
# patience 8: the validation score moves about 0.03 from epoch to epoch, and still rose until epoch 20-25 in the
# rounds watched on 2026-12-31, so stopping at the first dip would stop too early.
# How the embedding layer starts: "random" (learned from our data only), "glove" (starts from GloVe, then learns)
# or "frozen" (GloVe, never changed). Choose with --embeddings=... on the command line.
EMBEDDINGS = "glove"
# With GloVe: also give every word GloVe knows a place in the vocabulary, even if it occurs once or only in held-out
# companies (its vector comes from GloVe, not from our labels). Turn on with --every-glove-word. Off by default:
# on 2026-12-31 it scored the same as training words only (macro F1 0.72), so the simpler setup is kept.
GLOVE_VOCABULARY = False
TRAINING = {"epochs": 40, "learning_rate": 1e-3, "batch_size": 16, "weight_decay": 1e-4, "patience": 8}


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

    def __init__(
        self, vocab_size: int, num_labels: int, embedding_dim: int = 64, hidden_dim: int = 64, dropout: float = 0.4,
        pretrained: torch.Tensor | None = None, freeze_embeddings: bool = False,
    ):
        """pretrained: optional [vocab_size, dim] starting vectors (GloVe, see text_data.pretrained_embeddings); it
        sets embedding_dim. freeze_embeddings=True keeps them fixed, so only the LSTM and the last layer learn."""
        super().__init__()
        if pretrained is None:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_INDEX)
        else:
            self.embedding = nn.Embedding.from_pretrained(pretrained, freeze=freeze_embeddings, padding_idx=PAD_INDEX)
            embedding_dim = pretrained.shape[1]
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        # Dropout sets a random share of the numbers to 0 during training (and scales up the rest), so the model
        # cannot depend on any single word or feature: a defence against memorising. model.eval() switches it off.
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * hidden_dim, num_labels)  # 2x: one half per reading direction

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids: [batch, length], 0 = padding. Returns [batch, num_labels]."""
        is_word = token_ids != PAD_INDEX  # [batch, length]
        lengths = is_word.sum(dim=1).clamp(min=1)  # [batch]
        vectors = self.dropout(self.embedding(token_ids))  # [batch, length, embedding_dim]
        # Packing tells the LSTM where each text ends, so the backward direction starts on the last real word.
        packed = nn.utils.rnn.pack_padded_sequence(vectors, lengths.cpu(), batch_first=True, enforce_sorted=False)
        states, _ = self.lstm(packed)
        states, _ = nn.utils.rnn.pad_packed_sequence(states, batch_first=True, total_length=token_ids.shape[1])
        # Average over real words only: padding positions are multiplied by 0 and not counted.
        pooled = (states * is_word.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)  # [batch, 2 * hidden_dim]
        return self.output(self.dropout(pooled))  # [batch, num_labels]


def train_model(
    model: nn.Module, token_ids: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None,
    epochs: int = 30, learning_rate: float = 1e-3, batch_size: int = 16, weight_decay: float = 0.0,
    validation: tuple[torch.Tensor, torch.Tensor] | None = None, patience: int | None = None, verbose: bool = False,
) -> list[float]:
    """Train the model in place. Return the average loss of each epoch (one pass over all examples).

    weight_decay: pulls every weight a little towards 0 at each step, so the model prefers small, simple weights
    over large ones that fit single examples. AdamW applies it apart from Adam's per-weight step sizes, which is
    what makes it work as intended (plain Adam's weight_decay mixes the two). 0 gives plain Adam.

    validation: optional (token ids, labels) of examples the model does not train on. Never pass the test company
    here: choosing epochs or settings from its score would leak the test set into training (see predict_held_out).
    With validation, training keeps the weights of the epoch with the best validation macro F1 (early stopping),
    and stops once `patience` epochs in a row have not beaten it. The score is noisy from epoch to epoch, so a
    patience of several epochs avoids stopping at the first dip. The best epoch (1-based) is kept in
    model.best_epoch. verbose: print every epoch.

    TODO 2. The training loop:
      - loss function: nn.CrossEntropyLoss(weight=weights). The weights do what class_weight="balanced" did.
      - optimizer: torch.optim.Adam(model.parameters(), lr=learning_rate)
      - model.train(), then for each epoch, for each batch from batches(token_ids, labels, batch_size,
        shuffle=True, seed=epoch):
          clear old gradients -> scores = model(batch) -> loss -> loss.backward() -> optimizer step
      - add up the loss (loss.item()) to report the epoch's average
    The model and the tensors are already on the same device (CPU or GPU). Do not move them here.
    """
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history = []
    best_score, best_state, model.best_epoch = -1.0, None, epochs
    for epoch in range(epochs):
        model.train()  # inside the loop: predict() below switches to eval mode, so switch back every epoch
        total, count = 0.0, 0
        for batch_ids, batch_labels in batches(token_ids, labels, batch_size, shuffle=True, seed=epoch):
            optimizer.zero_grad()
            loss = loss_function(model(batch_ids), batch_labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_labels)
            count += len(batch_labels)
        history.append(total / count)
        if validation is None:
            continue
        validation_ids, validation_labels = validation
        score = macro_f1(validation_labels.tolist(), predict(model, validation_ids))
        if verbose:
            print(f"  epoch {epoch + 1:02d}/{epochs:02d} | train loss {history[-1]:.3f} | "
                  f"validation macro F1 {score:.2f}", flush=True)
        if score > best_score:
            # A copy, not a reference: state_dict() returns the live tensors, which the next steps would change.
            best_score, model.best_epoch = score, epoch + 1
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        elif patience is not None and epoch + 1 - model.best_epoch >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def predict(model: nn.Module, token_ids: torch.Tensor, batch_size: int = 64) -> list[int]:
    """Return the index of the predicted label for every text.

    TODO 3.
      - model.eval(): switches off training-only behaviour (such as dropout, if you add it)
      - inside `with torch.no_grad():` (no gradients needed: faster, less memory), for each batch from
        batches(token_ids, batch_size=batch_size), take the label with the highest score (argmax over dim 1)
      - return plain Python ints (.tolist())
    """
    model.eval()
    predicted = []
    with torch.no_grad():
        for batch_ids, _ in batches(token_ids, batch_size=batch_size):
            predicted += model(batch_ids).argmax(dim=1).tolist()
    return predicted


def validation_company(companies: list[str], test_company: str) -> str:
    """The company after the test company in sorted order: a different one each round, and never the test company."""
    ordered = sorted(companies)
    return ordered[(ordered.index(test_company) + 1) % len(ordered)]


def predict_held_out(
    examples: list[Example], watch: bool = False, embeddings: str = EMBEDDINGS,
    glove_vocabulary: bool = GLOVE_VOCABULARY,
) -> tuple[list[str], list[str]]:
    """Same test as the baseline: train on all companies but one, predict that one. Everything is rebuilt every round.

    Each round also holds out one *training* company as a validation set, used for early stopping: the model keeps
    the weights of its best epoch on that company. So the model trains on one company fewer than the baseline. The
    test company is still predicted only once, at the end. watch=True prints every epoch.
    embeddings: "random", "glove" or "frozen" (see EMBEDDINGS). glove_vocabulary: see GLOVE_VOCABULARY.
    """
    assert embeddings in ("random", "glove", "frozen"), embeddings
    vectors = None if embeddings == "random" else load_word_vectors()
    glove_words = set()
    if vectors is not None and glove_vocabulary:
        glove_words = {t for e in examples for t in tokenize(e.text) if t in vectors}
    companies = sorted({e.company for e in examples})
    true, predicted = [], []
    for company, train, test in leave_one_company_out(examples):
        held = validation_company(companies, company)
        validation = [e for e in train if e.company == held]
        train = [e for e in train if e.company != held]
        if watch:
            print(f"{company} (validating on {held}):", flush=True)
        torch.manual_seed(SEED)  # the same starting weights every run, so results can be compared
        vocabulary = Vocabulary([e.text for e in train], extra=glove_words)
        train_ids = encode_texts(vocabulary, [e.text for e in train]).to(DEVICE)
        train_labels = encode_labels([e.label for e in train]).to(DEVICE)
        validation_data = (encode_texts(vocabulary, [e.text for e in validation]).to(DEVICE),
                           encode_labels([e.label for e in validation]))
        pretrained, known = None, 0
        if vectors is not None:
            pretrained, known = pretrained_embeddings(vocabulary, vectors, vectors.vector_size, seed=SEED)
        model = RiskClassifier(len(vocabulary), len(LABELS), pretrained=pretrained,
                               freeze_embeddings=embeddings == "frozen").to(DEVICE)
        losses = train_model(model, train_ids, train_labels, class_weights(train_labels), **TRAINING,
                             validation=validation_data, verbose=watch)
        guesses = predict(model, encode_texts(vocabulary, [e.text for e in test]).to(DEVICE))
        true += [e.label for e in test]
        predicted += [LABELS[i] for i in guesses]
        print(f"{company}: {len(vocabulary)} words known ({known} in GloVe), loss {losses[0]:.2f} -> {losses[-1]:.2f}, "
              f"best epoch {model.best_epoch} of {len(losses)} on {held}", flush=True)
    return true, predicted


def main() -> None:
    import sys
    watch = "--watch" in sys.argv
    embeddings = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--embeddings=")), EMBEDDINGS)
    glove_vocabulary = GLOVE_VOCABULARY or "--every-glove-word" in sys.argv
    print(f"Training on {DEVICE}, embeddings: {embeddings}"
          + (", every GloVe word" if glove_vocabulary and embeddings != "random" else "")
          + (", printing every epoch" if watch else ""), flush=True)
    true, predicted = predict_held_out(load_examples(), watch=watch, embeddings=embeddings,
                                       glove_vocabulary=glove_vocabulary)
    print(f"{len(true)} risks, macro F1 {macro_f1(true, predicted):.2f} (baseline: 0.83)")


if __name__ == "__main__":
    main()
