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

### Labelling guidelines (write your own rules down as you go)

- Use **one label per row**, the risk's *main* concern. If a statement really covers two concerns, note it in
  `labeler_notes`. Ambiguous cases tell you where the category definitions need tightening.
- Label what the statement *is about*, not how serious it sounds.
- Label the cause, not the result. Nearly every risk ends by harming "our financial condition"; that alone does not
  make it `financial`.
- Leave the label empty for risks about buying or holding the shares (listing delays, bids, investor taxes, share price)
  and for general disclaimers. Leave these rows out of training.
- Aim for at least **30–50 examples per category** before training anything. Expect `technology`,
  `competition` and `supply_chain` to be rare (1, 1 and 3 in the first RHP). Note the class counts, because they decide how you handle class imbalance later.

### Splitting (important)

Split **by company, not by row**. RHPs reuse near-identical boilerplate, so a random row split leaks almost the
same sentences into both train and test, and the scores come out too high. Keep all rows from one company in a
single split.
