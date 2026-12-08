# Datasets

Dataset files are git-ignored. Only this README is committed, so record here what each dataset is and how it was
built.

## risk_factors.csv: labelled risk statements (for the risk classifier, spec §8.1)

One row per risk statement, taken from the "Risk Factors" section of public RHPs/DRHPs.

| column | description |
|---|---|
| `id` | running integer |
| `company` | company name, used to split the data by company (see below) |
| `document` | file name or SEBI URL of the source RHP |
| `page` | page number printed on the page |
| `heading` | the bold risk-factor heading, if there is one |
| `text` | the risk statement: the heading plus its first paragraph is a good unit |
| `label` | one of the categories below |
| `labeler_notes` | optional: why you chose the label, or "ambiguous" |

### Categories

`financial`, `customer_concentration`, `operational`, `legal_regulatory`, `promoter_related`, `industry`,
`competition`, `technology`, `supply_chain`

### Labelling guidelines (write your own rules down as you go)

- Use **one label per row**, the risk's *main* concern. If a statement really covers two concerns, note it in
  `labeler_notes`. Ambiguous cases tell you where the category definitions need tightening.
- Label what the statement *is about*, not how serious it sounds.
- Aim for at least **30–50 examples per category** before training anything. Expect `customer_concentration` and
  `promoter_related` to be rare. Note the class counts, because they decide how you handle class imbalance later.

### Splitting (important)

Split **by company, not by row**. RHPs reuse near-identical boilerplate, so a random row split leaks almost the
same sentences into both train and test, and the scores come out too high. Keep all rows from one company in a
single split.
