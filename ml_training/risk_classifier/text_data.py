"""Turn risk statements into tensors for the neural classifier. Plumbing only: no model code here.

A neural network cannot read words, so each word gets a number (its index in the vocabulary):

    "Our loans are high" -> ["our", "loans", "are", "high"] -> [812, 1093, 57, 640]

Texts have different lengths. A batch is a rectangle, so shorter texts are filled up with 0 (padding):

    [[812, 1093, 57, 640],
     [ 31,  417,  0,   0]]   <- 0 means "no word here": the model must ignore it
"""
import re
from collections import Counter
from collections.abc import Iterator

import torch
from risk_data import LABELS

PAD_INDEX, UNKNOWN_INDEX = 0, 1
MAX_TOKENS = 300  # 90% of the risks are shorter; the end of a longer one is cut off
_TOKEN = re.compile(r"[a-z]+|\d[\d,.]*")


def tokenize(text: str) -> list[str]:
    """Lower-case words. Every number becomes "<num>": "73.20%" says nothing about the topic."""
    return ["<num>" if token[0].isdigit() else token for token in _TOKEN.findall(text.lower())]


class Vocabulary:
    """The words the model knows. Build it from the TRAINING texts only: a word that appears only in the test
    company must be unknown to the model, as it would be for a new RHP."""

    def __init__(self, texts: list[str], min_count: int = 2):
        counts = Counter(token for text in texts for token in tokenize(text))
        self.tokens = ["<pad>", "<unk>"] + sorted(t for t, n in counts.items() if n >= min_count)
        self._index = {token: i for i, token in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, text: str) -> list[int]:
        ids = [self._index.get(token, UNKNOWN_INDEX) for token in tokenize(text)][:MAX_TOKENS]
        return ids or [UNKNOWN_INDEX]


def encode_texts(vocabulary: Vocabulary, texts: list[str]) -> torch.Tensor:
    """[number of texts, longest text] of word ids, padded with PAD_INDEX."""
    rows = [vocabulary.encode(text) for text in texts]
    ids = torch.full((len(rows), max(map(len, rows))), PAD_INDEX, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
    return ids


def encode_labels(labels: list[str]) -> torch.Tensor:
    return torch.tensor([LABELS.index(label) for label in labels], dtype=torch.long)


def class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Like class_weight="balanced": a label seen half as often counts twice as much. 0 for labels never seen."""
    counts = torch.bincount(labels.cpu(), minlength=len(LABELS)).float()
    present = (counts > 0).sum()
    weights = torch.where(counts > 0, len(labels) / (present * counts.clamp(min=1)), torch.zeros_like(counts))
    return weights.to(labels.device)


def batches(
    token_ids: torch.Tensor, labels: torch.Tensor | None = None, batch_size: int = 16, shuffle: bool = False,
    seed: int = 0,
) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
    """Yield (token ids, labels) in groups of batch_size. Labels are None when none were given.

    With shuffle=True the order changes every time (pass a different seed each epoch), so the model does not learn
    the order of the examples. Padding columns that no text in the batch needs are cut off.
    """
    order = torch.randperm(len(token_ids), generator=torch.Generator().manual_seed(seed)) if shuffle else None
    for start in range(0, len(token_ids), batch_size):
        index = slice(start, start + batch_size) if order is None else order[start : start + batch_size]
        ids = token_ids[index]
        used = int((ids != PAD_INDEX).sum(dim=1).max())
        yield ids[:, :used], None if labels is None else labels[index]
