# Datasets

Dataset files are git-ignored. Only this README is committed, so record here what each dataset is and how it was
built.

## risk_factors.csv: labelled risk statements (for the risk classifier, spec §8.1)

One row per risk statement, taken from the "Risk Factors" section of public RHPs/DRHPs.

**How it is built.** `ml_training/scripts/extract_risk_factors.py` adds the risks of one RHP without labels (usage is at
the top of the script). Claude then labels them, and the owner reviews the uncertain ones and the whole test set.

**Report this honestly.** A score measured on Claude's labels only shows how well the model copies Claude. Report
results on a test set where every row has `label_source` = `human`, and say how the training labels were made.

| column | description |
|---|---|
| `id` | company and risk number, e.g. `bls-polymers-14`; stable when a document is extracted again |
| `company` | company name, used to split the data by company (see below) |
| `document` | file name or SEBI URL of the source RHP |
| `page` | page number printed on the page |
| `heading` | the bold risk-factor heading, if there is one |
| `text` | the risk statement: the heading plus its first paragraph is a good unit |
| `label` | one of the categories below, or empty if none fits |
| `label_source` | `claude`, or `human` once a person has checked the row, whether or not the label changed |
| `labeler_notes` | optional: starts with "unsure" if a person should check it, or "none fits" |

### Categories

`financial`, `customer`, `operational`, `legal_regulatory`, `promoter_related`, `industry`,
`competition`, `technology`, `supply_chain`

`customer` replaces `customer_concentration` from spec §8.1. Several risks came from customers without being about
relying on a few of them (pricing pressure, no firm contracts), so the type was widened. Where the lines are drawn:

- `customer`: customers leaving, ordering less or pushing for better terms, including reliance on a few of them.
- `competition`: rivals only.
- `financial`: customers who have bought but do not pay.
- `industry`: demand in the whole market or economy.
- `operational` also covers relying on one main product, service or subsidiary: that is the company's own weakness.
- `financial` also covers remarks by the auditors.

### Labelling guidelines (write your own rules down as you go)

- Use **one label per row**, the risk's *main* concern. If a statement really covers two concerns, note it in
  `labeler_notes`. Ambiguous cases tell you where the category definitions need tightening.
- Label what the statement *is about*, not how serious it sounds.
- Label the cause, not the result. Nearly every risk ends by harming "our financial condition"; that alone does not
  make it `financial`.
- Leave the label empty for risks about buying or holding the shares (listing delays, bids, investor taxes, share price),
  how the IPO money will be used, and general disclaimers. Leave these rows out of training.
- Aim for at least **30–50 examples per category** before training anything.

### What is in it

1276 risks from 15 RHPs, 973 of them labelled.

- **First five** (2026-12-17): BLS Polymers, Carlsberg India, Jio Platforms, Lenskart, Oravel (OYO). 426 risks.
  The owner has checked 20 rows (2026-12-28): the 21 marked unsure, except bls-polymers-10, where both were
  unsure. 16 of the 20 have a label.
- **Ten more** (2026-12-31), RHPs downloaded from sebi.gov.in and saved in `documents/raw/sebi/`: Atomberg
  Technologies, Oswal Cables, Shriram Food Industry, Sagar Defence Engineering, APPL Containers, Gujarat Victory
  Forgings, Social Worth Technologies (a lender), Supreet Chemicals, UJIN Pharma, Krishna Buildspace. 850 risks,
  all labelled by Claude with the rules above, **none checked by a person**. 78 rows note "unsure" with the
  other label they could have. They are the ones to review first. On 2026-12-31 the owner said the labels are
  fine and kept them as they are, without going through the rows one by one. So `label_source` stays `claude`.

Patterns that repeat across the ten new RHPs, labelled the same way each time:

- Directors with no listed-company experience → `promoter_related`, as in bls-polymers-40.
- "Becoming a listed company strains our resources" → `operational`, noted unsure.
- Order book may not become revenue → `customer`, noted unsure.
- Revenue concentrated in a few states or one region → `operational`.
- Behind listed peers on key measures → `competition`, noted unsure.
- Loans from promoters that are repayable on demand → `promoter_related`, noted unsure (could be `financial`).
- Foreign borrowing limited by Indian law → `legal_regulatory`. Foreign investors limited by law → empty
  (about the shares).
- Distribution networks, third-party logistics and e-commerce marketplaces used to sell → `supply_chain`.
- Social Worth is a lender, so loan defaults, provisioning and asset-liability mismatch are `financial`.
  Those are its main business risks, so about a quarter of its labels are `financial`.

### Your own test set (the labelling tool)

Every label so far is Claude's, so every score measures how well a model copies Claude. To get a real test, label one
company yourself with `ml_training/scripts/label_test_set.py` (run it without arguments for the steps). It shows the
risks in a shuffled order without Claude's label, saves each answer in `human_labels.csv` at once (stop and resume any
time), and `--compare` then reports how often you agree with Claude (with Cohen's kappa) and how the baseline,
DistilBERT and FinBERT score against your labels. `--apply` copies your labels into this file as `human`, after a
backup. Pick a company with all nine categories; about an hour for 80 risks.

### Test set: Jio Platforms (50 labelled risks)

The owner asked Claude to finish the check (2026-12-28), so the test set is **not checked by a person**. Claude
labelled all 65 Jio rows a second time without looking at the first labels. The two passes agreed on 59 of 65
(91%). In the 6 others the first label was kept, because it matches how the same kind of risk is labelled for the
other four companies; each row's notes give the reason. `label_source` stays `claude`.

So the test score shows how well the model copies Claude's labels. Report it that way. Jio has only one
`customer` and one `competition` risk, so it cannot measure the rare categories.

Conventions to revisit (consistent across all five RHPs today, but debatable): dividends, insurance and Ind AS
differences are `financial` (dividends and Ind AS could be "about the shares", left empty); power and fuel supply
is `operational` (could be `supply_chain`).

| label | first five RHPs | ten new RHPs | total |
|---|---|---|---|
| operational | 88 | 175 | 263 |
| financial | 62 | 131 | 193 |
| legal_regulatory | 73 | 104 | 177 |
| industry | 34 | 63 | 97 |
| promoter_related | 28 | 59 | 87 |
| supply_chain | 15 | 32 | 47 |
| customer | 14 | 32 | 46 |
| technology | 19 | 24 | 43 |
| competition | 6 | 14 | 20 |
| *(empty)* | 87 | 216 | 303 |
| **rows** | 426 | 850 | 1276 |

Only `competition` is still below 30. Companies print only one or two competition risks each, so more RHPs alone
fill it slowly.

The baseline was rerun on 2026-12-31 (leave one company out, 973 labelled risks). Macro F1 went from 0.80 to
**0.83**. On the first five companies alone it gets about 288 of 339 right, up from 278. The weakest category is
still `customer` (F1 0.60). The new labels all come from one labeller, which makes them consistent and easier to
copy, so part of the gain may come from that. A human-checked test set is still needed.

### Results so far (2026-12-31, leave one company out, 973 labelled risks, labels by Claude)

| model | macro F1 |
|---|---|
| TF-IDF + logistic regression (owner's baseline) | **0.83** |
| BiLSTM, word vectors learned from our data only | 0.64 |
| same + dropout 0.4, weight decay, early stopping on a validation company | 0.64 |
| same, word vectors start from GloVe (100 dimensions) and keep learning | **0.72** |
| same, GloVe vectors frozen | 0.65 |
| same as 0.72, plus every word GloVe knows in the vocabulary | 0.72 |
| DistilBERT (pretrained transformer, 66M parameters), fine-tuned, early stopping | **0.84** |
| FinBERT (BERT further trained on financial text, 110M parameters; non-commercial licence), same setup | **0.84** |
| average of the baseline's and DistilBERT's probabilities, half each (`ensemble.py`) | **0.84** (0.844) |

Each line is one run with one random seed, so differences of 0.01–0.02 mean nothing. Dropout and weight decay
stopped the memorising (final training loss about 0.1–0.4, before about 0.02) but did not raise the score. GloVe
helped most: about 97% of our words have a GloVe vector. Frozen GloVe keeps the everyday meaning of words like
"promoter" and "offer", so it did worse than letting the vectors adapt to RHP language. The BiLSTM trains on 13
companies per round, because one is held out for early stopping; the baseline trains on 14. DistilBERT ties
the baseline (0.84 against 0.83 is within the noise) while training on one company fewer: it already knows how
English sentences work, so it needs few examples. Its best epoch was 4 or 5 of 6 in most rounds.

F1 by category (2027-01-02):

| label | baseline | FinBERT | DistilBERT | average of baseline and DistilBERT |
|---|---|---|---|---|
| customer | 0.60 | **0.80** | 0.74 | 0.73 |
| competition | 0.83 | 0.81 | 0.78 | 0.78 |
| financial | 0.92 | 0.92 | 0.95 | 0.94 |
| industry | 0.83 | 0.81 | 0.80 | 0.81 |
| legal_regulatory | 0.89 | 0.89 | 0.92 | 0.93 |
| operational | 0.82 | 0.81 | 0.81 | 0.83 |
| promoter_related | 0.93 | 0.92 | 0.93 | 0.93 |
| supply_chain | 0.83 | 0.75 | 0.76 | 0.81 |
| technology | 0.80 | 0.85 | 0.83 | 0.84 |

The overall scores are equal, but the errors differ. FinBERT handles `customer`, the baseline's weakest category,
far better: customer risks are phrased in many ways, and matching words is not enough. It is weaker on
`supply_chain`, which it confuses with `operational`.

Averaging the baseline's and DistilBERT's probabilities (`ensemble.py`, 2027-01-02) gives macro F1 0.844 against
0.836 for DistilBERT alone and 0.828 for the baseline, and accuracy 0.87 against 0.86. It keeps most of DistilBERT's
gain on `customer` and most of the baseline's lead on `supply_chain`. The two models agree on 87% of the risks. The
gain is within the noise of one run. The weight was fixed at one half in advance; 0.2 would have scored 0.855, but
choosing it after seeing the test scores would tune on the test companies. The dashboard uses DistilBERT alone.

### Splitting (important)

Split **by company, not by row**. RHPs reuse near-identical boilerplate, so a random row split leaks almost the
same sentences into both train and test, and the scores come out too high. Keep all rows from one company in a
single split.
