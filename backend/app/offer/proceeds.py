"""Work out where the money raised in an IPO goes. Pure functions on the sizes and uses read from the RHP.

Definitions:
- Fresh issue: new shares. The company receives the money and spends it on its planned uses.
- Offer for sale: shares that existing shareholders sell. They receive the money and the company gets nothing.
- "General purposes and issue costs" is what is left of the fresh issue after the uses with a stated amount. RHPs do not
  state issue costs before the price is fixed, so the two cannot be separated.

An RHP is filed before the price is fixed, so a share count often has no amount. The caller can pass an issue price;
anything that depends on it is marked as calculated. Without it the value is None with a reason, never an estimate.
"""
import re
from dataclasses import dataclass, field
from decimal import Decimal

RUPEES_PER_CRORE = Decimal(10_000_000)

EXISTING_SHAREHOLDERS = "existing_shareholders"
GENERAL = "general"

# First match wins. Order matters: a loan repaid through "investment in our subsidiary" is debt, and general purposes
# stay general even when the same line mentions acquisitions, because the split between them is not stated.
_CATEGORY_RULES = [
    (GENERAL, r"general corporate"),
    ("debt_repayment", r"repay|prepay|redemption|borrowings"),
    ("acquisitions", r"acquisition|inorganic"),
    ("working_capital", r"working capital"),
    ("running_costs", r"\blease|\brent|marketing|promotion|advertis|salar"),
    ("technology", r"technology|cloud|software|research"),
    ("expansion", r"capital expenditure|capacity|expansion|set(ting)?[- ]up|construct|machinery|equipment|new (store|plant|unit)"),
]
OTHER = "other"


def categorise(description: str) -> str:
    text = description.lower()
    return next((name for name, pattern in _CATEGORY_RULES if re.search(pattern, text)), OTHER)


class PriceTooLow(ValueError):
    """The price would raise less than the uses the RHP has already committed to, so it cannot be the issue price."""


@dataclass(frozen=True)
class Part:
    shares: int | None
    crore: Decimal | None


@dataclass(frozen=True)
class Use:
    description: str
    category: str
    crore: Decimal | None
    page_index: int


@dataclass(frozen=True)
class Slice:
    category: str
    description: str
    crore: Decimal | None
    percent: Decimal | None  # of the whole offer
    source: str  # printed | calculated | not_stated
    page_index: int


@dataclass(frozen=True)
class Split:
    fresh: Decimal | None
    for_sale: Decimal | None
    total: Decimal | None
    reason: str | None  # why the total and the percentages are missing
    slices: list[Slice] = field(default_factory=list)


def _size(part: Part | None, price: Decimal | None) -> Decimal | None:
    if part is None:
        return Decimal(0)
    if part.crore is not None:
        return part.crore
    if part.shares is None or price is None:
        return None
    return part.shares * price / RUPEES_PER_CRORE


def split_proceeds(
    fresh: Part | None, for_sale: Part | None, uses: list[Use], size_page_index: int, price: Decimal | None = None
) -> Split:
    fresh_size, sale_size = _size(fresh, price), _size(for_sale, price)
    total = None if fresh_size is None or sale_size is None else fresh_size + sale_size
    reason = None
    if total is None:
        missing = [n for n, v in (("fresh issue", fresh_size), ("offer for sale", sale_size)) if v is None]
        reason = f"The RHP does not state the {' or '.join(missing)} amount, because the share price was not fixed yet"

    def percent(value: Decimal | None) -> Decimal | None:
        return None if value is None or not total else value / total * 100

    slices = [
        Slice(use.category, use.description, use.crore, percent(use.crore), "printed", use.page_index)
        for use in uses
        if use.crore is not None
    ]
    if fresh is not None:
        left = None
        if fresh_size is not None:
            left = fresh_size - sum((s.crore for s in slices), Decimal(0))
            if left < 0:
                raise PriceTooLow(
                    f"The fresh issue would raise {fresh_size:,.2f} crore, less than the "
                    f"{fresh_size - left:,.2f} crore already planned in the RHP"
                )
        open_uses = [use for use in uses if use.crore is None]
        # One open line keeps its printed wording. Issue costs come out of the same money, so they are named too.
        wording = "; ".join(use.description for use in open_uses) or "Not itemised in the RHP"
        slices.append(
            Slice(
                GENERAL,
                f"{wording}, and issue costs",
                left,
                percent(left),
                "not_stated" if left is None else "calculated",
                open_uses[0].page_index if open_uses else size_page_index,
            )
        )
    if for_sale is not None:
        only_sale = fresh is None
        source = "not_stated" if sale_size is None else "printed" if for_sale.crore is not None else "calculated"
        slices.append(
            Slice(
                EXISTING_SHAREHOLDERS,
                "Paid to existing shareholders who sell their shares",
                sale_size,
                Decimal(100) if only_sale else percent(sale_size),  # true at any price
                source,
                size_page_index,
            )
        )
    return Split(fresh_size, sale_size, total, reason, slices)
