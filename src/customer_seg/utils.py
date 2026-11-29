from __future__ import annotations
import math
from numbers import Real


def format_currency(value: float, currency_symbol: str = "$") -> str:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Currency amount must be a finite number")
    try:
        if not math.isfinite(value):
            raise ValueError("Currency amount must be a finite number")
    except OverflowError as exc:
        raise ValueError("Currency amount must be a finite number") from exc
    return f"{currency_symbol}{value:,.2f}"
