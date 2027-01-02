"""Label one company's risks yourself, to make a test set checked by a person. The labels must be yours.

Every label in risk_factors.csv so far was written by Claude, so every score so far measures how well a model copies
Claude. Your labels for one company turn that into a real test.

    backend/.venv/Scripts/python ml_training/scripts/label_test_set.py                  list the companies
    backend/.venv/Scripts/python ml_training/scripts/label_test_set.py "Oswal Cables"   label (stop and resume any time)
    backend/.venv/Scripts/python ml_training/scripts/label_test_set.py "Oswal Cables" --compare
    backend/.venv/Scripts/python ml_training/scripts/label_test_set.py "Oswal Cables" --apply

Labelling: the risks come in a shuffled order and Claude's label is NOT shown, so it cannot sway you. Press the number
of the category, 0 when the risk is about the shares, the offer or a disclaimer (no category), u to mark your last
answer unsure, b to go back one, q to stop. Each answer is saved at once in ml_training/datasets/human_labels.csv.

--compare: how often you agree with Claude, where you differ, and how the models score against your labels.
--apply:   copy your labels into risk_factors.csv with label_source "human" (a backup is written first). Do this only
           once you have decided every disagreement, because a training run then treats them as checked.
"""
import csv
import random
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ML = Path(__file__).resolve().parents[1]
DATASET = ML / "datasets" / "risk_factors.csv"
HUMAN = ML / "datasets" / "human_labels.csv"
RESULTS = ML / "models" / "results"
HUMAN_FIELDS = ["id", "company", "label", "unsure", "labelled_at"]
SEED = 7

CATEGORIES = [  # key, label, when to use it (the rules in datasets/README.md)
    ("1", "operational", "the company's own running: plants, staff, growth plans, one main product or region"),
    ("2", "financial", "debt, cash flow, losses, customers who do not pay, auditor remarks, dividends"),
    ("3", "legal_regulatory", "laws, approvals and licences, litigation, compliance"),
    ("4", "industry", "demand in the whole market or the economy"),
    ("5", "promoter_related", "promoters, directors, related-party deals, promoter loans and pledges"),
    ("6", "supply_chain", "suppliers, raw materials, logistics, distributors and marketplaces used to sell"),
    ("7", "customer", "customers leaving, ordering less or pushing terms; relying on a few; order book"),
    ("8", "technology", "IT systems, cyber security, keeping up with technology"),
    ("9", "competition", "rivals only"),
    ("0", "", "none: about the shares, the offer, how the IPO money is used, or a disclaimer"),
]
KEYS = {key: label for key, label, _ in CATEGORIES}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)  # a crash mid-write never leaves half a file


def company_rows(dataset: list[dict], company: str) -> list[dict]:
    rows = [r for r in dataset if r["company"] == company]
    random.Random(SEED).shuffle(rows)  # not in RHP order, which groups similar risks together
    return rows


def labelled(human_path: Path, company: str) -> dict[str, dict]:
    return {r["id"]: r for r in read_rows(human_path) if r["company"] == company}


def save_answer(human_path: Path, company: str, row_id: str, label: str, unsure: bool = False) -> None:
    rows = [r for r in read_rows(human_path) if r["id"] != row_id]
    rows.append({"id": row_id, "company": company, "label": label, "unsure": "yes" if unsure else "",
                 "labelled_at": datetime.now().isoformat(timespec="seconds")})
    write_rows(human_path, HUMAN_FIELDS, rows)


def agreement(pairs: list[tuple[str, str]]) -> tuple[float, float]:
    """(share of rows with the same label, Cohen's kappa). Kappa discounts the agreement expected by chance:
    1 is perfect, 0 is no better than two people guessing with the same label frequencies."""
    if not pairs:
        return 0.0, 0.0
    observed = sum(a == b for a, b in pairs) / len(pairs)
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[k] * second[k] for k in first) / len(pairs) ** 2
    return observed, (observed - expected) / (1 - expected) if expected < 1 else 1.0


def show(label: str) -> str:
    return label or "(none)"


# ---------- labelling ----------


def label_company(company: str, dataset: list[dict], human_path: Path = HUMAN) -> None:
    rows = company_rows(dataset, company)
    if not rows:
        sys.exit(f"No risks for {company!r}. Run without arguments to list the companies.")
    legend = "\n".join(f"  {key}  {label or '(none)':17} {rule}" for key, label, rule in CATEGORIES)
    done = labelled(human_path, company)
    i = next((n for n, r in enumerate(rows) if r["id"] not in done), len(rows))
    while i < len(rows):
        row = rows[i]
        print(f"\n{'-' * 100}\n{company}: risk {i + 1} of {len(rows)}   (page {row['page']}, {row['id']})\n")
        print(row["text"])
        print(f"\n{legend}\n  u  mark the last answer unsure   b  back   q  stop")
        answer = input("> ").strip().lower()
        if answer == "q":
            break
        if answer == "b":
            i = max(0, i - 1)
            continue
        if answer == "u" and i > 0:
            previous = rows[i - 1]["id"]
            save_answer(human_path, company, previous, labelled(human_path, company)[previous]["label"], unsure=True)
            print("Marked unsure.")
            continue
        if answer not in KEYS:
            print("Type a number from 0 to 9, u, b or q.")
            continue
        save_answer(human_path, company, row["id"], KEYS[answer])
        i += 1
    done = labelled(human_path, company)
    print(f"\n{len(done)} of {len(rows)} labelled, saved in {human_path}.")
    if len(done) == len(rows):
        print(f'All done. Next: label_test_set.py "{company}" --compare')


# ---------- comparing ----------


def saved_predictions(model_file: Path) -> dict[str, str]:
    """Held-out predictions that transformer.py saved, by risk id (each from a model that never saw the company)."""
    import json

    if not model_file.exists():
        return {}
    predictions = {}
    for line in model_file.read_text(encoding="utf8").splitlines():
        if line.strip():
            saved = json.loads(line)
            predictions.update(zip(saved["ids"], saved["predicted"]))
    return predictions


def baseline_predictions(dataset: list[dict], company: str, ids: set[str]) -> dict[str, str]:
    """The owner's TF-IDF baseline, trained on every other company's labelled risks."""
    sys.path.insert(0, str(ML / "risk_classifier"))
    from baseline import build_model

    train = [r for r in dataset if r["company"] != company and r["label"]]
    model = build_model().fit([r["text"] for r in train], [r["label"] for r in train])
    test = [r for r in dataset if r["id"] in ids]
    return dict(zip((r["id"] for r in test), model.predict([r["text"] for r in test])))


def compare(company: str, dataset: list[dict], human_path: Path = HUMAN) -> None:
    yours = labelled(human_path, company)
    rows = {r["id"]: r for r in dataset if r["company"] == company}
    if not yours:
        sys.exit(f'Nothing labelled for {company} yet. Run: label_test_set.py "{company}"')
    ids = [i for i in rows if i in yours]
    observed, kappa = agreement([(yours[i]["label"], rows[i]["label"]) for i in ids])
    print(f"{company}: you labelled {len(ids)} of {len(rows)} risks.")
    print(f"You and Claude agree on {observed:.0%} (Cohen's kappa {kappa:.2f}).\n")
    differ = [i for i in ids if yours[i]["label"] != rows[i]["label"]]
    if differ:
        print("Where you differ (decide each one; your label is what --apply keeps):")
        for i in differ:
            flag = "  (you marked it unsure)" if yours[i]["unsure"] else ""
            print(f"  {i}: you {show(yours[i]['label'])}, Claude {show(rows[i]['label'])}{flag}")
            print(f"      {rows[i]['heading'] or rows[i]['text'][:160]}")
    scored = [i for i in ids if yours[i]["label"]]  # rows with no category are left out of training and scoring
    if not scored:
        return
    sys.path.insert(0, str(ML / "risk_classifier"))
    from baseline import macro_f1

    print(f"\nScores against YOUR labels ({len(scored)} risks with a category), each model trained without {company}:")
    truth = [yours[i]["label"] for i in scored]
    claude = [rows[i]["label"] for i in scored]
    print(f"  {'Claude’s labels':26} macro F1 {macro_f1(truth, claude):.2f}   (how close the training labels are)")
    models = {"TF-IDF baseline": baseline_predictions(dataset, company, set(scored))}
    for name, file in [("DistilBERT", "distilbert-base-uncased.jsonl"), ("FinBERT", "ProsusAI__finbert.jsonl")]:
        predictions = saved_predictions(RESULTS / file)
        if all(i in predictions for i in scored):
            models[name] = predictions
    for name, predictions in models.items():
        guess = [predictions[i] for i in scored]
        right = sum(g == t for g, t in zip(guess, truth))
        print(f"  {name:26} macro F1 {macro_f1(truth, guess):.2f}   ({right} of {len(scored)} right)")
    print("\nOne company is a small test: quote these with the number of risks, and expect rare labels to swing.")


# ---------- applying ----------


def apply(company: str, dataset_path: Path = DATASET, human_path: Path = HUMAN) -> None:
    yours = labelled(human_path, company)
    dataset = read_rows(dataset_path)
    fields = list(dataset[0].keys())
    backup = dataset_path.with_name(f"{dataset_path.stem}.before-human-{datetime.now():%Y%m%d-%H%M%S}.csv")
    shutil.copy2(dataset_path, backup)
    changed = 0
    for row in dataset:
        if row["id"] in yours:
            changed += row["label"] != yours[row["id"]]["label"]
            row["label"], row["label_source"] = yours[row["id"]]["label"], "human"
            if yours[row["id"]]["unsure"] and not row["labeler_notes"].startswith("unsure"):
                row["labeler_notes"] = ("unsure (owner) " + row["labeler_notes"]).strip()
    write_rows(dataset_path, fields, dataset)
    print(f"{len(yours)} rows of {company} now have label_source human ({changed} labels changed). Backup: {backup}")


def list_companies(dataset: list[dict], human_path: Path = HUMAN) -> None:
    done = Counter(r["company"] for r in read_rows(human_path))
    print("Pick one company and label all of its risks (about an hour for 80). A company you label becomes the test")
    print("set, so pick one with many categories. Risks per company, and how many you have labelled:\n")
    for company, n in sorted(Counter(r["company"] for r in dataset).items()):
        labels = Counter(r["label"] for r in dataset if r["company"] == company and r["label"])
        print(f"  {company:28} {n:4} risks, {len(labels)} categories   labelled by you: {done[company]}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dataset = read_rows(DATASET)
    if not args:
        list_companies(dataset)
    elif "--compare" in sys.argv:
        compare(args[0], dataset)
    elif "--apply" in sys.argv:
        apply(args[0])
    else:
        label_company(args[0], dataset)


if __name__ == "__main__":
    main()
