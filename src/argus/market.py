"""The two facts about a ticker that every sum needs."""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Market:
    days: int       # trading days in a year: 365 if it trades every weekend, else 252
    cost: float     # one way, in basis points of the amount traded. A guess


def days_in_year(index: pd.DatetimeIndex) -> int:
    """365 if it trades every weekend, like Bitcoin. A few special Sundays, or a Sunday to Thursday week, don't count."""
    weekends = min((index.day_of_week == day).sum() for day in (5, 6))
    return 365 if weekends > 0.1 * len(index) else 252
