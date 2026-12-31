import pytest

torch = pytest.importorskip("torch")
from text_data import PAD_INDEX, UNKNOWN_INDEX, Vocabulary, batches, class_weights, encode_labels, encode_texts, tokenize


def test_tokenize_lowercases_and_hides_numbers():
    assert tokenize("We derived 73.20% of Revenue, in FY2026.") == ["we", "derived", "<num>", "of", "revenue", "in", "fy", "<num>"]


def test_vocabulary_keeps_words_seen_twice():
    vocabulary = Vocabulary(["loans are high", "loans are rising", "fraud"])
    assert vocabulary.tokens == ["<pad>", "<unk>", "are", "loans"]
    assert vocabulary.encode("fraud loans") == [UNKNOWN_INDEX, 3]
    assert vocabulary.encode("") == [UNKNOWN_INDEX]


def test_texts_are_padded_to_the_longest():
    vocabulary = Vocabulary(["a b c", "a b c"])
    ids = encode_texts(vocabulary, ["a b c", "a"])
    assert ids.tolist() == [[2, 3, 4], [2, PAD_INDEX, PAD_INDEX]]


def test_rare_labels_weigh_more():
    weights = class_weights(encode_labels(["financial", "financial", "financial", "customer"]))
    financial, customer, operational = weights[:3].tolist()
    assert customer == pytest.approx(3 * financial)
    assert operational == 0


def test_batches_cover_everything_once_and_trim_padding():
    ids = torch.tensor([[5, 0, 0], [5, 6, 0], [7, 0, 0]])
    labels = torch.tensor([0, 1, 2])
    seen = []
    for batch, batch_labels in batches(ids, labels, batch_size=2, shuffle=True, seed=3):
        assert batch.shape[1] == int((batch != PAD_INDEX).sum(dim=1).max())
        seen += batch_labels.tolist()
    assert sorted(seen) == [0, 1, 2]
    assert [b.shape for b, _ in batches(ids, batch_size=2)] == [(2, 2), (1, 1)]
