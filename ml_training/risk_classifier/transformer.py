"""Risk classifier that fine-tunes a small pretrained transformer (DistilBERT by default). Written by Claude at the
owner's request (2026-12-31).

Run from the repo root (downloads the model into ml_training/models/, git-ignored, the first time):
    backend/.venv/Scripts/python ml_training/risk_classifier/transformer.py
    backend/.venv/Scripts/python ml_training/risk_classifier/transformer.py --model=ProsusAI/finbert --watch
Train the model the backend uses, on all risks, and save it in ml_training/models/risk_classifier/:
    backend/.venv/Scripts/python ml_training/risk_classifier/transformer.py --save
A stopped run resumes at the next company (finished rounds are saved in ml_training/models/results/). --fresh
starts over.

Why a transformer can beat TF-IDF with only ~850 examples, where the BiLSTM could not:
the BiLSTM had to learn from our examples how words combine into meaning. A pretrained transformer has already
learned that from millions of documents. Fine-tuning only adds a small layer on top (one score per label) and
adjusts the whole network a little, at a low learning rate, so it does not forget what it knows.

Same test as the baseline and the BiLSTM: leave one company out, with one more training company held out for
early stopping, and macro F1 over all predictions.
"""
import json
import sys
from datetime import date
from pathlib import Path

import torch
from baseline import macro_f1
from neural import validation_company
from risk_data import LABELS, LABELS_WITH_GENERAL, Example, leave_one_company_out, load_examples
from text_data import class_weights, encode_labels
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 0
MODEL_NAME = "distilbert-base-uncased"
CACHE_DIR = Path(__file__).resolve().parents[1] / "models" / "huggingface"
# Each finished round is saved here, so a run that stops (sleep, battery, Ctrl+C) resumes at the next company.
# Git-ignored with the models. Rounds saved with other settings are not reused. --fresh starts over.
RESULTS_DIR = Path(__file__).resolve().parents[1] / "models" / "results"
# The model the backend uses (--save). Git-ignored; the backend reads it from RISK_MODEL_DIR in .env.
FINAL_DIR = Path(__file__).resolve().parents[1] / "models" / "risk_classifier"
FINAL_EPOCHS = 5  # the best epoch in most leave-one-company-out rounds was 4 or 5 of 6
# Usual fine-tuning settings: a learning rate about 30x lower than the BiLSTM's, a few epochs, warm-up.
# max_length 256 word pieces covers the heading and first paragraph of nearly every risk.
TRAINING = {
    "epochs": 6, "learning_rate": 3e-5, "batch_size": 16, "max_length": 256, "weight_decay": 0.01,
    "warmup_share": 0.1, "patience": 2,
}


def load_pretrained(model_name: str = MODEL_NAME, labels: list[str] = LABELS):
    """The tokenizer and the pretrained network with a new, untrained last layer for our labels."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()  # hides the expected notice that the new last layer is untrained
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=CACHE_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), cache_dir=CACHE_DIR,
        id2label=dict(enumerate(labels)), label2id={label: i for i, label in enumerate(labels)},
        ignore_mismatched_sizes=True,  # FinBERT already has a 3-label head (sentiment): replace it with ours
    )
    return tokenizer, model


def text_batches(texts: list[str], labels: list[int] | None = None, batch_size: int = 16, shuffle: bool = False,
                 seed: int = 0):
    """Yield (texts, labels) in groups of batch_size; labels is None when none were given."""
    order = list(range(len(texts)))
    if shuffle:
        order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(seed)).tolist()
    for start in range(0, len(texts), batch_size):
        index = order[start : start + batch_size]
        yield [texts[i] for i in index], None if labels is None else [labels[i] for i in index]


def _scores(model, tokenizer, texts: list[str], max_length: int) -> torch.Tensor:
    """Raw scores [len(texts), num_labels]. Each batch is padded only to its own longest text."""
    device = next(model.parameters()).device
    inputs = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    # bfloat16 on the GPU: about twice as fast and half the memory, and unlike float16 it needs no loss scaling.
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(**inputs).logits.float()


def predict_probabilities(model, tokenizer, texts: list[str], batch_size: int = 32, max_length: int = 256) -> torch.Tensor:
    """[len(texts), num_labels]: the model's probability for each label (softmax of the raw scores)."""
    model.eval()
    parts = []
    with torch.no_grad():
        for batch, _ in text_batches(texts, batch_size=batch_size):
            parts.append(_scores(model, tokenizer, batch, max_length).softmax(dim=1).cpu())
    return torch.cat(parts) if parts else torch.empty(0, model.config.num_labels)


def predict(model, tokenizer, texts: list[str], batch_size: int = 32, max_length: int = 256) -> list[int]:
    return predict_probabilities(model, tokenizer, texts, batch_size, max_length).argmax(dim=1).tolist()


def train_model(
    model, tokenizer, texts: list[str], labels: list[int], weights: torch.Tensor | None = None,
    epochs: int = 6, learning_rate: float = 3e-5, batch_size: int = 16, max_length: int = 256,
    weight_decay: float = 0.01, warmup_share: float = 0.1, patience: int | None = 2,
    validation: tuple[list[str], list[int]] | None = None, verbose: bool = False,
) -> list[float]:
    """Fine-tune in place. Return the average loss of each epoch.

    The learning rate rises from 0 over the first warmup_share of the steps, then falls linearly to 0. The new last
    layer starts random, and big early steps through it would damage the pretrained weights below.
    With validation, the weights of the best epoch (validation macro F1) are kept, as in neural.train_model, and
    the best epoch is stored in model.best_epoch.
    """
    from transformers import get_linear_schedule_with_warmup
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    steps = epochs * -(-len(texts) // batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, int(warmup_share * steps), steps)
    target_device = next(model.parameters()).device
    history = []
    best_score, best_state, model.best_epoch = -1.0, None, epochs
    for epoch in range(epochs):
        model.train()
        total, count = 0.0, 0
        for batch, batch_labels in text_batches(texts, labels, batch_size, shuffle=True, seed=epoch):
            optimizer.zero_grad()
            targets = torch.tensor(batch_labels, device=target_device)
            loss = loss_function(_scores(model, tokenizer, batch, max_length), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # guards against a rare huge step
            optimizer.step()
            schedule.step()
            total += loss.item() * len(batch)
            count += len(batch)
        history.append(total / count)
        if validation is None:
            continue
        score = macro_f1(validation[1], predict(model, tokenizer, validation[0], max_length=max_length))
        if verbose:
            print(f"  epoch {epoch + 1}/{epochs} | train loss {history[-1]:.3f} | validation macro F1 {score:.2f}",
                  flush=True)
        if score > best_score:
            best_score, model.best_epoch = score, epoch + 1
            # Kept on the CPU: a second copy of the weights on a 6 GB GPU would leave less room for training.
            best_state = {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}
        elif patience is not None and epoch + 1 - model.best_epoch >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def _saved_rounds(path: Path, settings: dict) -> dict[str, dict]:
    """Rounds already finished with exactly these settings and the same test risks, by test company."""
    if not path.exists():
        return {}
    rounds = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    return {r["company"]: r for r in rounds if r["settings"] == settings}


def predict_held_out(
    examples: list[Example], model_name: str = MODEL_NAME, watch: bool = False, resume: bool = True,
) -> tuple[list[str], list[str]]:
    """Train on all companies but two, stop early on one of them, predict the last. A fresh model every round.

    resume: reuse rounds saved in RESULTS_DIR by an earlier run with the same model, settings and seed.
    """
    companies = sorted({e.company for e in examples})
    settings = {"model": model_name, "seed": SEED, **TRAINING}
    results_file = RESULTS_DIR / (model_name.replace("/", "__") + ".jsonl")
    saved = _saved_rounds(results_file, settings) if resume else {}
    if not resume and results_file.exists():
        results_file.unlink()
    true, predicted = [], []
    for company, train, test in leave_one_company_out(examples):
        ids = [e.id for e in test]
        if company in saved and saved[company]["ids"] == ids:
            true += saved[company]["true"]
            predicted += saved[company]["predicted"]
            print(f"{company}: reused the saved round (best epoch {saved[company]['best_epoch']})", flush=True)
            continue
        held = validation_company(companies, company)
        validation = [e for e in train if e.company == held]
        train = [e for e in train if e.company != held]
        torch.manual_seed(SEED)  # the same new last layer and the same batch order every run
        tokenizer, model = load_pretrained(model_name)
        model.to(DEVICE)
        train_labels = encode_labels([e.label for e in train])
        if watch:
            print(f"{company} (validating on {held}):", flush=True)
        losses = train_model(
            model, tokenizer, [e.text for e in train], train_labels.tolist(), class_weights(train_labels).to(DEVICE),
            **TRAINING, validation=([e.text for e in validation], [LABELS.index(e.label) for e in validation]),
            verbose=watch,
        )
        probabilities = predict_probabilities(model, tokenizer, [e.text for e in test], max_length=TRAINING["max_length"])
        round_true, round_predicted = [e.label for e in test], [LABELS[i] for i in probabilities.argmax(dim=1).tolist()]
        true += round_true
        predicted += round_predicted
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with results_file.open("a", encoding="utf8") as f:
            f.write(json.dumps({"company": company, "settings": settings, "ids": ids, "true": round_true,
                                "predicted": round_predicted, "best_epoch": model.best_epoch,
                                # in LABELS order; ensemble.py averages them with the baseline's
                                "probabilities": [[round(p, 5) for p in row] for row in probabilities.tolist()]})
                    + "\n")
        print(f"{company}: loss {losses[0]:.2f} -> {losses[-1]:.2f}, best epoch {model.best_epoch} of {len(losses)} "
              f"on {held}", flush=True)
        del model
        torch.cuda.empty_cache()
    return true, predicted


def train_final(model_name: str = MODEL_NAME, output: Path = FINAL_DIR) -> Path:
    """Train on every risk, including the rows about the shares and the offer (label "general"), and save it.

    There is no held-out company here, so this model has no score of its own: its expected quality is the
    leave-one-company-out score of the same setup. Saved with its labels and a note of how it was made.
    """
    examples = load_examples(include_general=True)
    labels = encode_labels([e.label for e in examples], LABELS_WITH_GENERAL)
    torch.manual_seed(SEED)
    tokenizer, model = load_pretrained(model_name, LABELS_WITH_GENERAL)
    model.to(DEVICE)
    settings = {**TRAINING, "epochs": FINAL_EPOCHS, "patience": None}
    losses = train_model(model, tokenizer, [e.text for e in examples], labels.tolist(),
                         class_weights(labels, len(LABELS_WITH_GENERAL)).to(DEVICE), **settings)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    counts = {label: sum(e.label == label for e in examples) for label in LABELS_WITH_GENERAL}
    (output / "training.json").write_text(json.dumps({
        "base_model": model_name, "labels": LABELS_WITH_GENERAL, "trained_on": str(date.today()),
        "risks": len(examples), "companies": len({e.company for e in examples}), "label_counts": counts,
        "settings": settings, "losses": [round(x, 4) for x in losses],
        "expected_macro_f1": "0.84 on the nine business labels, leaving one company out (dataset README)",
        "labels_made_by": "Claude; accepted by the owner without a row-by-row review",
    }, indent=2), encoding="utf8")
    print(f"Saved to {output} (loss {losses[0]:.2f} -> {losses[-1]:.2f})")
    return output


def main() -> None:
    model_name = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), MODEL_NAME)
    if "--save" in sys.argv:
        train_final(model_name)
        return
    watch = "--watch" in sys.argv
    print(f"Fine-tuning {model_name} on {DEVICE}", flush=True)
    true, predicted = predict_held_out(load_examples(), model_name=model_name, watch=watch,
                                       resume="--fresh" not in sys.argv)
    from sklearn.metrics import classification_report
    print(classification_report(true, predicted, digits=2, zero_division=0))
    print(f"{len(true)} risks, macro F1 {macro_f1(true, predicted):.2f} (baseline: 0.83, BiLSTM with GloVe: 0.72)")


if __name__ == "__main__":
    main()
