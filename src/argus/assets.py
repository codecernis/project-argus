"""The assets Argus tests on. Costs are guesses: one way, in basis points of the amount traded."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    ticker: str
    name: str
    days: int      # trading days in a year
    cost: float    # basis points, one way

    @property
    def always_open(self) -> bool:
        return self.days == 365


ASSETS = {a.ticker: a for a in [
    Asset("SPY", "US large companies", 252, 2),
    Asset("QQQ", "US tech-heavy", 252, 2),
    Asset("IWM", "US small companies", 252, 3),
    Asset("EFA", "Developed markets abroad", 252, 3),
    Asset("EEM", "Emerging markets", 252, 4),
    Asset("TLT", "Long US government bonds", 252, 3),
    Asset("GLD", "Gold", 252, 3),
    Asset("SLV", "Silver", 252, 6),
    Asset("USO", "Oil", 252, 6),
    Asset("DBC", "Commodity mix", 252, 8),
    Asset("BTC-USD", "Bitcoin", 365, 15),
]}
