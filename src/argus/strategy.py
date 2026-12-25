"""What a strategy is, and how files in strategies/ are found."""
import hashlib
import importlib.util
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from argus.score import measures
from argus.walk import simulate

FOLDER = Path(__file__).resolve().parents[2] / "strategies"


@dataclass(frozen=True)
class Fitted:
    """What was learned: the thing decide() uses, the choice in words, and the score it had while learning."""
    model: object
    setting: str = ""
    promised: float | None = None


@dataclass(frozen=True)
class Slider:
    """A number in a setting that can be dragged. `starts` is where it stands for weeks, months, 1 to 5 years and longer."""
    name: str
    low: int
    high: int
    step: int
    starts: tuple[int, int, int, int]
    unit: str = "days"      # or "%", "month" for a month's name, or "" for a plain number


class Strategy:
    """One strategy. Set name and description, then write position(), holding() and cash()."""
    name = description = ""
    settings: list = [None]
    sliders: list = []  # none means there's nothing to drag
    order = ""          # with two: "rising" keeps the first below the second, "falling" never lets the second pass the first
    id = code = ""      # the file's name and a fingerprint of it, filled in when it loads

    def position(self, prices: pd.DataFrame, setting) -> pd.Series:
        """How much to hold at each close, 0 to 1. Row N may only use rows up to N."""
        raise NotImplementedError

    def holding(self, setting) -> str:
        """One sentence: why it's in."""
        raise NotImplementedError

    def cash(self, setting) -> str:
        """One sentence: why it's out."""
        raise NotImplementedError

    def label(self, setting) -> str:
        """The setting in a few plain words."""
        return "" if setting is None else str(setting)

    def chosen(self, values: list):
        """The setting the sliders stand at."""
        return values[0] if len(values) == 1 else tuple(values)

    def fit(self, past: pd.DataFrame, rows: int, market) -> Fitted:
        """Choose the setting with the best return for risk over the last `rows` days. Learners replace this."""
        def score(setting):
            sim = simulate(past, self.position(past, setting).iloc[-rows:], market.cost)
            return measures(sim.returns, market.days)["risk"]
        scores = [score(setting) for setting in self.settings]
        best = scores.index(max(scores))
        return Fitted(self.settings[best], self.label(self.settings[best]), scores[best])

    def decide(self, prices: pd.DataFrame, model) -> pd.DataFrame:
        position = self.position(prices, model)
        return pd.DataFrame({
            "position": position,
            "reason": np.where(position > 0, self.holding(model), self.cash(model)),
        }, index=prices.index)


class Broken(Exception):
    """Its text says what's wrong with a file."""


def find(folder: Path = FOLDER) -> tuple[list[Strategy], dict[str, str]]:
    """Every strategy that loads, by name, and what's wrong with every file that doesn't."""
    found, errors = [], {}
    for path in sorted(Path(folder).glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            found.append(load(path))
        except Broken as error:
            errors[path.name] = str(error)
        except SyntaxError as error:
            errors[path.name] = f"has a typing mistake on line {error.lineno}: {error.msg}"
        except (Exception, SystemExit) as error:
            said = " ".join(str(error).split())
            errors[path.name] = f"stopped while loading ({type(error).__name__}{': ' + said if said else ''})"
    return sorted(found, key=lambda s: s.name), errors


def load(path: Path) -> Strategy:
    name = f"argus_strategy_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module      # dataclasses look themselves up here
    spec.loader.exec_module(module)
    classes = [c for _, c in inspect.getmembers(module, inspect.isclass) if issubclass(c, Strategy) and c.__module__ == name]
    if len(classes) != 1:
        raise Broken(f"needs exactly one Strategy class, found {len(classes)}")
    strategy = classes[0]()
    for fact in ("name", "description"):
        if not getattr(strategy, fact):
            raise Broken(f"has no {fact}")
        if not isinstance(getattr(strategy, fact), str):
            raise Broken(f"its {fact} needs quotes around it")
    if not strategy.settings:
        raise Broken("has no settings; use [None] if there is nothing to choose")
    for s in strategy.sliders:
        if not isinstance(s, Slider) or len(s.starts) != 4 or s.step <= 0 or not all(s.low <= at <= s.high for at in s.starts):
            raise Broken("has a slider that doesn't add up")
    strategy.id = path.stem
    strategy.code = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return strategy
