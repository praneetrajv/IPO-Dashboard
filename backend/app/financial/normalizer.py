"""Parsing printed amounts and converting units. Uses Decimal throughout: money must not pick up float error."""
import re
from decimal import Decimal

NORMALIZED_UNIT = "INR_CRORE"
PER_SHARE_UNIT = "INR_PER_SHARE"

# Multiply an amount in this unit by the factor to get INR crore (1 crore = 10 million = 100 lakh).
TO_CRORE = {
    "INR_THOUSAND": Decimal("0.0001"),
    "INR_LAKH": Decimal("0.01"),
    "INR_MILLION": Decimal("0.1"),
    "INR_CRORE": Decimal("1"),
}

_UNIT_RE = re.compile(
    r"(?:₹|`|\brs\b\.?|\binr\b|\brupees\b|\bamounts?\b)[^\n]{0,30}?\b(thousand|lakh|lac|million|crore)s?\b", re.IGNORECASE
)
_UNIT_NAMES = {
    "thousand": "INR_THOUSAND",
    "lakh": "INR_LAKH",
    "lac": "INR_LAKH",
    "million": "INR_MILLION",
    "crore": "INR_CRORE",
}

NIL_TOKENS = {"-", "–", "—"}
_AMOUNT_RE = re.compile(r"^(\()?(-)?(\d[\d,]*(?:\.\d+)?)(\))?$")


def detect_unit(text: str) -> str | None:
    """Find the declared unit, e.g. '(All Amounts in INR Lacs ...)' or '(₹ in lakhs)'. None if not stated."""
    match = _UNIT_RE.search(text)
    return _UNIT_NAMES[match.group(1).lower()] if match else None


def parse_amount(token: str) -> Decimal | None:
    """'(1,234.50)' -> -1234.50, '-' -> 0 (a printed dash means nil). None if the token is not an amount."""
    token = token.rstrip("*#^$@")  # footnote marks, e.g. "8.69*" for "not annualised"
    if token in NIL_TOKENS:
        return Decimal(0)
    match = _AMOUNT_RE.match(token)
    if not match:
        return None
    value = Decimal(match.group(3).replace(",", ""))
    # "( 27.80)" is sometimes split into two words, so a closing bracket alone also means negative.
    negative = bool(match.group(1) or match.group(2) or match.group(4))
    return -value if negative else value


def to_crore(value: Decimal, unit: str | None) -> Decimal | None:
    return value * TO_CRORE[unit] if unit in TO_CRORE else None
