"""What a strategy is, and how files in strategies/ are found."""
import hashlib
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from argus.walk import measures, simulate

FOLDER = Path(__file__).resolve().parents[2] / "strategies"


def days_in_year(prices: pd.DataFrame) -> int:
    """365 for something that trades at weekends, 252 for a fund."""
    return 365 if (prices.index.day_of_week >= 5).any() else 252


class Strategy:
    """One entry in the pokedex. Set the facts, then write position(), holding() and cash()."""
    id = number = name = kind = description = ""
    settings: list = [None]
    code = ""           # a fingerprint of its file, filled in when it loads

    def position(self, prices: pd.DataFrame, setting) -> pd.Series:
        """How much to hold at each close, 0 to 1. Row N may only use rows up to N."""
        raise NotImplementedError

    def holding(self, setting) -> str:
        """One sentence: why it's in."""
        raise NotImplementedError

    def cash(self, setting) -> str:
        """One sentence: why it's out."""
        raise NotImplementedError

    def fit(self, past: pd.DataFrame, rows: int, asset):
        """Choose the setting with the best return for risk over the last `rows` days. Learners replace this."""
        if len(self.settings) == 1:
            return self.settings[0]
        def score(setting):
            return measures(simulate(past, self.position(past, setting).iloc[-rows:], asset.cost).returns, asset.days)["risk"]
        return max(self.settings, key=score)

    def decide(self, prices: pd.DataFrame, model) -> pd.DataFrame:
        position = self.position(prices, model)
        return pd.DataFrame({
            "position": position,
            "reason": np.where(position > 0, self.holding(model), self.cash(model)),
            "setting": "" if model is None else str(model),
        }, index=prices.index)


def find(folder: Path = FOLDER) -> tuple[list[Strategy], dict[str, str]]:
    """Every strategy that loads, by number, and what's wrong with every file that doesn't."""
    found, errors = [], {}
    for path in sorted(folder.glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            strategy = load(path)
            for fact in ("id", "number"):
                if any(getattr(strategy, fact) == getattr(s, fact) for s in found):
                    raise ValueError(f"its {fact}, {getattr(strategy, fact)}, is already used by another strategy")
            found.append(strategy)
        except (Exception, SystemExit) as error:
            errors[path.name] = f"{type(error).__name__}: {error}" if not isinstance(error, ValueError) else str(error)
    return sorted(found, key=lambda s: s.number), errors


def load(path: Path) -> Strategy:
    name = f"argus_strategy_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [c for _, c in inspect.getmembers(module, inspect.isclass) if issubclass(c, Strategy) and c.__module__ == name]
    if len(classes) != 1:
        raise ValueError(f"needs exactly one Strategy class, found {len(classes)}")
    strategy = classes[0]()
    for fact in ("id", "number", "name", "kind", "description"):
        if not getattr(strategy, fact):
            raise ValueError(f"has no {fact}")
        if not isinstance(getattr(strategy, fact), str):
            raise ValueError(f"its {fact} needs quotes around it")
    if not strategy.settings:
        raise ValueError("has no settings; use [None] if there is nothing to choose")
    strategy.code = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return strategy
