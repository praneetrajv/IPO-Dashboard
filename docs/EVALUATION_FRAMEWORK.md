# IPO evaluation checklist

Based on the owner's "IPO Evaluation Master Framework" (PDF, kept outside the repo). The dashboard applies it in the "IPO
checklist" section. Code: `backend/app/evaluation/`. Thresholds are constants at the top of `checklist.py`.

The thresholds are rules of thumb, not laws. The dashboard gives no overall score and no advice to apply or not.

## Worked out automatically

| check | benchmark |
|---|---|
| Fresh issue or offer for sale | offer for sale up to 40% is the benchmark, above 70% is a red flag |
| What the company will spend it on | expansion, loan repayment, technology, acquisitions are good uses; working capital only beside expansion |
| Money without a specific use | general purposes above 25% of the fresh issue |
| Sudden revenue jump before the IPO | growth of 50% or more after a slow year |
| Three-year growth | revenue, EBITDA and profit rise every year |
| Cash flow against profit | operating cash flow positive and not falling while there is a profit |
| Valuation | P/E, P/S and EV/EBITDA are calculated from the price; the comparison with peers is left to the reader |

## Left to the reader, with the page to open

Customer concentration, price paid by recent investors, related-party deals, lawsuits and contingent liabilities, top risk
factors, lock-in dates, promoters' stake. Anchor investors and QIB bidding are not in the RHP at all: the stock
exchanges publish them.

## Where this differs from the PDF

- **General purposes above 25%** cannot happen on its own: SEBI caps it at 25% of the fresh issue, or 35% together with
  unnamed acquisitions (see the Lenskart RHP, printed p. 207). The check therefore shows how near the limit it is. It
  is measured against the fresh issue, not the whole offer, because the company never receives the rest. Until the
  price is fixed it includes issue costs.
- **Contingent liabilities plus tax disputes** can count the same dispute twice. Add only what is not already included.
- **Lock-in:** the PDF leaves out the promoters' minimum contribution (20%), locked for 18 months, or 3 years in some
  issues (BLS and Jio).
- **Promoters keep 20%** is normally a legal minimum, so meeting it says little.
- **"Flat for 3 years, then a spike"** needs four years of revenue. RHPs print three, so the check compares the last two
  growth rates.
- **Top 3 to 5 customers:** RHPs usually state the top 10.
- Section numbers in the PDF ("Section V") vary between RHPs, so pages are found by title.
- Our own additions: the 15% line for "slow" growth, the half of itemised money for good uses, and the 50% line for cash
  against profit.
