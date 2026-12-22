"""The two facts about a ticker that every sum needs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Market:
    days: int       # trading days in a year: 365 if it trades at weekends, else 252
    cost: float     # one way, in basis points of the amount traded. A guess
