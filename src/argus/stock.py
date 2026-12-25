"""What the price has done, over any stretch. Takes prices with dividends worked in, unless it says otherwise."""
import pandas as pd


def iso(when) -> str:
    return str(when.date())


def ride(close: pd.Series, days: int, jump=None) -> dict:
    """The deepest fall from a high, how long until it got back there, and the yearly swing. `jump` is a day whose price may be a mistake, named if the fall includes it."""
    falls, moves = close / close.cummax() - 1, close.pct_change().dropna()
    out = {"drop": float(falls.min()), "top": None, "bottom": None, "back": None, "jump": None,
           "swing": float(moves.std() * days ** 0.5) if len(moves) >= 20 else None}
    if out["drop"] < 0:
        bottom = falls.idxmin()
        top = close[:bottom].idxmax()
        after = close[bottom:]
        back = after.index[after >= close[top]]
        out |= {"top": iso(top), "bottom": iso(bottom), "back": iso(back[0]) if len(back) else None,
                "jump": iso(jump) if jump is not None and top <= jump <= bottom else None}
    return out


def ranges(prices: pd.DataFrame, days: int, jump=None) -> list[dict]:
    """Each date range the app offers, from the row its chart starts on."""
    close, dates = prices.Close, prices.index
    last = dates[-1]
    starts = {
        "YTD": dates.searchsorted(pd.Timestamp(last.year, 1, 1)) - 1,       # the last close of the year before
        "1Y": dates.searchsorted(last - pd.DateOffset(years=1)),
        "5Y": dates.searchsorted(last - pd.DateOffset(years=5)),
        "Max": 0,
    }
    return [{"id": name, "from": max(0, int(at)), "change": float(close.iloc[-1] / close.iloc[max(0, at)] - 1), "ride": ride(close.iloc[max(0, at):], days, jump)}
            for name, at in starts.items()]


def lately(prices: pd.DataFrame, days: int, real: pd.Series | None = None) -> dict:
    """`real` is the closes people saw, for the levels they'd look up. Moves still count dividends."""
    close, volume = prices.Close, prices.Volume
    real = close if real is None else real
    moves, year, usual = close.pct_change().abs(), real.iloc[-days:], volume.iloc[-65:-5].mean()
    months = close.pct_change(days // 12).iloc[-5 * days:]
    return {
        "close": float(close.iloc[-1]), "month": float(close.iloc[-1] / close.iloc[-1 - days // 12] - 1),
        "average_50": float(real.iloc[-50:].mean()), "average_200": float(real.iloc[-200:].mean()),
        "bad_month": float(months.quantile(0.1)),       # one month in ten was worse, over 5 years
        "move_20": float(moves.iloc[-20:].mean()), "move_year": float(moves.iloc[-days:].mean()),
        "volume": float(volume.iloc[-5:].mean() / usual) if usual > 0 else None,
        "low": float(year.min()), "high": float(year.max()),
    }
